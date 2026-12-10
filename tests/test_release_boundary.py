"""Positive regressions for the L11.2 audit findings."""
from dataclasses import replace
from datetime import date
import json
from threading import Event, Thread
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from atlasdesk.api import create_app
from atlasdesk.chat import SessionNotFound, SessionBusy, SessionCapacityError
from atlasdesk.http_boundary import MAX_BODY_BYTES
from atlasdesk.security import SourceNotFound, AuthorizedKnowledge
from atlasdesk.readiness import database_ready, ollama_ready
from test_chat import setup_chat
from test_api import api, session, ask
from test_postgres import store, FakeEmbedder, revision, put
from test_ui_client import client as ui_client


def test_close_is_scoped_and_releases_capacity(api):
    c,(a,b,d),_=api
    s=session(c,a)
    for _ in range(3): session(c,a)
    path='/v1/sessions/'+s
    for foreign in (b,d):
        assert c.delete(path,headers=foreign).status_code==404
    assert c.delete(path).status_code==401
    assert c.post('/v1/sessions',headers=a).status_code==503
    assert c.delete(path,headers=a).json()=={'status':'closed'}
    assert c.get(path+'/history',headers=a).status_code==404
    assert ask(c,a,s,'hello').status_code==404
    assert c.delete(path,headers=a).status_code==404
    session(c,a)


def test_idle_expiry_refresh_and_reclaim(setup_chat):
    chat,a,*_=setup_chat
    now=[0.0]; chat._clock=lambda:now[0]; chat._idle_ttl=10
    ids=[chat.start(a) for _ in range(4)]
    now[0]=9; assert chat.history(a,ids[0])==()
    now[0]=10
    for ident in ids[1:]:
        with pytest.raises(SessionNotFound): chat.history(a,ident)
    assert chat.history(a,ids[0])==()
    for _ in range(3): chat.start(a)
    with pytest.raises(SessionCapacityError): chat.start(a)


def test_active_session_not_expired_and_concurrent_work_bounded(setup_chat):
    chat,a,*_=setup_chat
    now=[0.0]; chat._clock=lambda:now[0]; chat._idle_ttl=10
    s=chat.start(a); entered=Event(); release=Event(); outcome=[]
    original=chat._dispatch
    def dispatch(*args):
        entered.set()
        assert release.wait(5)
        return original(*args)
    chat._dispatch=dispatch
    def run():
        try: outcome.append(chat.ask(a,s,'Where is my order 1042?'))
        except Exception as exc: outcome.append(exc)
    thread=Thread(target=run)
    thread.start()
    try:
        assert entered.wait(5)
        now[0]=11
        other=chat.start(a)
        for op in (lambda:chat.close(a,s), lambda:chat.history(a,s), lambda:chat.ask(a,other,'hello')):
            with pytest.raises(SessionBusy): op()
    finally:
        release.set(); thread.join(5)
    assert not thread.is_alive() and outcome[0].status=='answered'
    assert chat.history(a,s)[0].order_id=='1042'
    assert chat.ask(a,other,'Where is my order 1042?').status=='answered'


@pytest.mark.parametrize('kind',['missing','wrong_tenant','changed_version','changed_span','changed_text'])
def test_source_revalidation_before_return(api,kind):
    c,(a,_,_),data=api; knowledge=data[4]; chunk=knowledge.search.return_value[0].chunk
    knowledge.source.side_effect=None
    if kind=='missing': knowledge.source.side_effect=SourceNotFound()
    if kind=='wrong_tenant': knowledge.source.return_value=replace(chunk,source=replace(chunk.source,tenant_id='b'))
    if kind=='changed_version': knowledge.source.return_value=replace(chunk,source=replace(chunk.source,version=3))
    if kind=='changed_span': knowledge.source.return_value=replace(chunk,end=chunk.end-1)
    if kind=='changed_text': knowledge.source.return_value=replace(chunk,source=replace(chunk.source,text='x'*len(chunk.text)))
    s=session(c,a); result=ask(c,a,s,'Is liquid damage covered?').json()
    assert result['status']=='abstained' and result['reason']=='source_changed'
    assert result['answer'] is None and result['handoff'] is None
    assert 'excluded' not in result['text']
    assert c.get('/v1/sessions/'+s+'/history',headers=a).json()['turns'][0]['status']=='abstained'


@pytest.mark.parametrize('payload',['"confirmed":false,"confirmed":true','"confirmed":true,"confirmed":true','"confirmed":NaN','"confirmed":true,"nested":{"a":1,"a":2}'])
def test_duplicate_or_invalid_json_never_writes(api,payload):
    c,(a,_,_),data=api; s=session(c,a)
    draft=ask(c,a,s,'Talk to a human').json()['handoff']
    raw='{"confirmation_id":'+json.dumps(draft['confirmation_id'])+','+payload+'}'
    r=c.post('/v1/escalations',headers={**a,'Content-Type':'application/json'},content=raw)
    assert r.status_code==422
    assert not data[8].list_tickets(a['Authorization'])
    assert c.post('/v1/escalations',headers=a,json={'confirmation_id':draft['confirmation_id'],'confirmed':True}).status_code==200


@pytest.mark.parametrize('streamed',[False,True])
def test_actual_body_size_bound(api,streamed):
    c,(a,_,_),data=api; s=session(c,a)
    raw=json.dumps({'session_id':s,'question':'hello'}).encode()+b' '*MAX_BODY_BYTES
    content=(raw[i:i+1000] for i in range(0,len(raw),1000)) if streamed else raw
    r=c.post('/v1/chat',headers={**a,'Content-Type':'application/json'},content=content)
    assert r.status_code==413 and r.headers['cache-control']=='no-store'
    assert not data[4].mock_calls
    assert ask(c,a,s,'hello').status_code==200


def test_maximum_valid_unicode_question(api):
    c,(a,_,_),_=api; s=session(c,a)
    raw=json.dumps({'session_id':s,'question':'😀'*1000}).encode()
    assert len(raw)<MAX_BODY_BYTES
    assert c.post('/v1/chat',headers={**a,'Content-Type':'application/json'},content=raw).status_code==200


@pytest.mark.parametrize('state',[True,False,None,'exception'])
def test_readiness_independent_of_liveness(setup_chat,state):
    chat,_,_,_,knowledge,_,_,_,esc=setup_chat
    def ready():
        if state=='exception': raise RuntimeError('private connection details')
        return state
    app=create_app(chat._auth,chat,knowledge,chat._orders,esc,mode='offline-scripted',readiness=ready)
    with TestClient(app) as c:
        assert c.get('/health').status_code==200
        r=c.get('/ready'); assert r.status_code==(200 if state is True else 503)
        assert r.json()=={'status':'ready' if state is True else 'not_ready'}


def test_request_ids_server_owned(api):
    c,(a,_,_),_=api; s=session(c,a)
    r=ask(c,{**a,'X-Request-ID':'untrusted'},s,'hello')
    ident=r.headers['x-request-id']
    assert len(ident)==32 and ident!='untrusted' and r.json()['request_id']==ident
    assert c.get('/health').headers['x-request-id']!=ident
    assert c.post('/v1/sessions').headers['x-request-id']!=ident


def test_ui_close():
    calls=[]
    assert ui_client(data={'status':'closed'},calls=calls).close('s'*32)=={'status':'closed'}
    assert calls[0].method=='DELETE' and calls[0].url.path=='/v1/sessions/'+'s'*32


def test_real_db_source_retired_during_generation(store,setup_chat):
    chat,a,*_=setup_chat; model=FakeEmbedder()
    put(store,revision(text='water excluded'),model)
    chat._knowledge=AuthorizedKnowledge(store,chat._auth,model,clock=lambda:date(2026,12,1))
    def generate(_messages):
        put(store,revision(version=2,text='water covered',checksum='sha2'),model,date(2026,6,1))
        return json.dumps({'status':'answered','claims':[{'text':'water excluded','citations':[{'chunk_id':'S1'}]}]})
    setup_chat[5].generate.side_effect=generate
    result=chat.ask(a,chat.start(a),'water')
    assert result.reason=='source_changed' and result.answer is None


def test_real_database_readiness(store):
    model=FakeEmbedder()
    assert not database_ready(store.dsn,model.spec,('a','b'))
    put(store,revision(),model); put(store,revision('b'),model)
    assert database_ready(store.dsn,model.spec,('a','b'))
    assert not database_ready(store.dsn,replace(model.spec,revision='wrong'),('a','b'))


@pytest.mark.parametrize('digest,expected',[('359d7dd4bcda'+'0'*52,True),('0'*64,False)])
def test_ollama_readiness_identity(digest,expected):
    from io import BytesIO
    class Opener:
        def open(self,request,timeout):
            assert request.full_url=='http://127.0.0.1:11434/api/tags' and timeout==3
            return BytesIO(json.dumps({'models':[{'name':'qwen3:4b','digest':digest}]}).encode())
    with patch('atlasdesk.readiness.build_opener',return_value=Opener()):
        assert ollama_ready() is expected
