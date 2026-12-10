from concurrent.futures import ThreadPoolExecutor
from secrets import token_urlsafe
import json
import pytest
from fastapi.testclient import TestClient
from atlasdesk.local_state import LocalState, PersistentEscalations, StateCapacity
from atlasdesk.escalation import HandoffNotFound
from atlasdesk.security import Principal, TokenAuthenticator, token_digest
from atlasdesk.api import create_app
from test_chat import setup_chat


@pytest.fixture
def state(tmp_path):
    tokens=[token_urlsafe(32) for _ in range(3)]
    auth=TokenAuthenticator({token_digest(t):p for t,p in zip(tokens,[Principal('alice','a'),Principal('bob','a'),Principal('alice','b')])})
    return LocalState(tmp_path/'state.db'),auth, ['Bearer '+t for t in tokens]


def test_restart_and_isolation(state):
    db,auth,(a,b,c)=state
    s=PersistentEscalations(auth,db)
    draft=s.propose(a,'Question',reason='insufficient_evidence',source_ids=['a'*64],failure_reason='model_abstained')
    s=PersistentEscalations(auth,LocalState(db.path))
    for other in (b,c):
        with pytest.raises(HandoffNotFound): s.confirm(other,draft.confirmation_id,confirmed=True)
    with pytest.raises(ValueError): s.confirm(a,draft.confirmation_id,confirmed=1)
    ticket=s.confirm(a,draft.confirmation_id,confirmed=True)
    s=PersistentEscalations(auth,LocalState(db.path))
    assert s.confirm(a,draft.confirmation_id,confirmed=True)==ticket
    assert s.list_tickets(a)==(ticket,) and not s.list_tickets(b) and not s.list_tickets(c)
    with db.transaction() as conn:
        packet=json.loads(conn.execute('SELECT packet FROM handoffs').fetchone()[0])
    assert packet=={'source_ids':['a'*64],'failure_reason':'model_abstained'}


def test_concurrent_confirm(state):
    db,auth,(a,*_)=state
    draft=PersistentEscalations(auth,db).propose(a,'Question',reason='user_requested')
    def run(_): return PersistentEscalations(auth,db).confirm(a,draft.confirmation_id,confirmed=True)
    with ThreadPoolExecutor(max_workers=4) as pool: tickets=list(pool.map(run,range(8)))
    assert len(set(tickets))==1


def test_expiry_replacement_capacity(state):
    db,auth,(a,b,_)=state
    now=[0.]
    s=PersistentEscalations(auth,db,clock=lambda:now[0],capacity=1)
    draft=s.propose(a,'Old',reason='user_requested')
    new=s.propose(a,'New',reason='user_requested')
    with pytest.raises(HandoffNotFound): s.confirm(a,draft.confirmation_id,confirmed=True)
    with pytest.raises(StateCapacity): s.propose(b,'Full',reason='user_requested')
    now[0]=300
    with pytest.raises(HandoffNotFound): s.confirm(a,new.confirmation_id,confirmed=True)
    s.confirm(b,s.propose(b,'New',reason='user_requested').confirmation_id,confirmed=True)
    with pytest.raises(StateCapacity): s.propose(a,'Full',reason='user_requested')


def test_private_file(tmp_path):
    p=tmp_path/'public.db'; p.touch(mode=0o644)
    with pytest.raises(ValueError): LocalState(p)


def test_http_audit_redacted(tmp_path,setup_chat):
    chat,a,b,c,knowledge,gen,verify,selector,esc=setup_chat
    state=LocalState(tmp_path/'audit.db')
    app=create_app(chat._auth,chat,knowledge,chat._orders,esc,mode='offline-scripted',audit=state.audit)
    with TestClient(app) as client:
        r=client.post('/v1/sessions',headers={'Authorization':a}); assert r.status_code==201
        session=r.json()['session_id']
        r=client.get('/v1/sessions/'+session+'/history?private=SECRET',headers={'Authorization':b}); assert r.status_code==404
        ident=r.headers['x-request-id']
        r=client.post('/v1/chat',content=b'x'*17000); assert r.status_code==413
        client.get('/secret-private-path')
    with state.transaction() as conn:
        rows=conn.execute('SELECT request_id,method,route,status FROM audit ORDER BY seq').fetchall()
    assert len(rows)==4 and rows[1]==(ident,'GET','/v1/sessions/{id}',404)
    assert rows[2][3]==413 and rows[3][2]=='other'
    assert all(x not in str(rows) for x in (a,b,session,'SECRET','secret-private-path'))


def test_chat_packet(tmp_path,setup_chat):
    chat,a,b,c,knowledge,gen,verify,selector,esc=setup_chat
    db=LocalState(tmp_path/'state.db')
    chat._escalations=PersistentEscalations(chat._auth,db)
    gen.generate.return_value='{"status":"abstained","claims":[]}'
    result=chat.ask(a,chat.start(a),'Unknown question')
    assert result.handoff
    chat._escalations.confirm(a,result.handoff.confirmation_id,confirmed=True)
    with db.transaction() as conn: packet=json.loads(conn.execute('SELECT packet FROM handoffs').fetchone()[0])
    assert packet['source_ids']==['a'*64] and packet['failure_reason']=='model_abstained'


def test_confirmed_ticket_survives_session_close_and_reconnect(tmp_path, setup_chat):
    chat,a,b,c,knowledge,gen,verify,selector,_=setup_chat
    esc = PersistentEscalations(chat._auth, LocalState(tmp_path/'state.db'))
    chat._escalations = esc
    app = create_app(chat._auth,chat,knowledge,chat._orders,esc,mode='offline-scripted')
    with TestClient(app) as client:
        headers = {'Authorization':a}
        sid = client.post('/v1/sessions',headers=headers).json()['session_id']
        r = client.post('/v1/chat',headers=headers,json={'session_id':sid,'question':'Create a support ticket'})
        assert r.status_code == 200
        r = client.post('/v1/escalations',headers=headers,json={'confirmation_id':r.json()['handoff']['confirmation_id'],'confirmed':True})
        assert r.status_code == 200
        ticket = r.json()
        assert client.delete('/v1/sessions/'+sid,headers=headers).status_code == 200
        r = client.post('/v1/sessions',headers=headers)
        assert r.status_code == 201 and r.json()['session_id'] != sid
        assert client.get('/v1/escalations',headers=headers).json() == {'tickets':[ticket]}
        assert client.get('/v1/escalations',headers={'Authorization':b}).json() == {'tickets':[]}
