import pytest
from fastapi.testclient import TestClient
from atlasdesk.api import create_app
from atlasdesk.security import SourceNotFound
from test_chat import setup_chat


@pytest.fixture
def api(setup_chat):
    chat,a,b,c,knowledge,gen,verify,selector,esc = setup_chat
    chunk = knowledge.search.return_value[0].chunk
    def source(token, ident):
        principal = chat._auth.authenticate(token)
        if principal.tenant_id != chunk.source.tenant_id or ident != chunk.chunk_id:
            raise SourceNotFound()
        return chunk
    knowledge.source.side_effect = source
    app = create_app(chat._auth,chat,knowledge,chat._orders,esc,mode='offline-scripted')
    with TestClient(app, raise_server_exceptions=False) as client:
        headers = [{'Authorization':t} for t in (a,b,c)]
        yield client, headers, setup_chat


def session(c,a):
    r=c.post('/v1/sessions',headers=a); assert r.status_code==201
    return r.json()['session_id']


def ask(c,a,s,q):
    return c.post('/v1/chat',headers=a,json={'session_id':s,'question':q})


def test_liveness(api):
    c,_,_=api; assert c.get('/health').json()=={'status':'alive','mode':'offline-scripted'}


@pytest.mark.parametrize('method,path,body',[('POST','/v1/sessions',None),('POST','/v1/chat',{'session_id':'x'*32,'question':'hello'}),('GET','/v1/sources/'+'a'*64,None),('GET','/v1/orders/1042',None),('GET','/v1/escalations',None),('POST','/v1/escalations',{'confirmation_id':'x'*32,'confirmed':True}),('GET','/v1/sessions/'+'x'*32+'/history',None)])
def test_auth(api,method,path,body):
    c,_,data=api
    r=c.request(method,path,json=body); assert r.status_code==401 and r.headers['www-authenticate']=='Bearer'
    assert r.headers['cache-control']=='no-store' and not data[4].mock_calls


def test_bad_and_duplicate_auth(api):
    c,h,_=api
    assert c.post('/v1/sessions',headers={'Authorization':'Bearer invalid'}).status_code==401
    assert c.post('/v1/sessions',headers=[('Authorization',h[0]['Authorization']),('Authorization',h[1]['Authorization'])]).status_code==401


@pytest.mark.parametrize('bad',[{'tenant_id':'b'},{'question':123},{'question':' '},{'question':'x'*1001},{'session_id':'bad'},{'customer_id':'bob'}])
def test_body_strict(api,bad):
    c,(a,b,d),data=api; s=session(c,a)
    r=c.post('/v1/chat',headers=a,json={'session_id':s,'question':'hello',**bad})
    assert r.status_code==422 and r.json()=={'detail':'Invalid request'} and not data[4].mock_calls


def test_chat_source_and_history(api):
    c,(a,b,d),data=api; s=session(c,a)
    r=ask(c,a,s,'Is accidental liquid damage covered?'); assert r.status_code==200
    result=r.json(); assert result['status']=='answered'
    cite=result['answer']['claims'][0]['citations'][0]; path='/v1/sources/'+cite['chunk_id']
    source=c.get(path,headers=a).json(); assert source['text']==cite['quote'] and source['version']==cite['version']
    assert c.get(path,headers=d).json()==c.get('/v1/sources/'+'z'*64,headers=a).json()=={'detail':'Not found'}
    assert c.get(path,headers=d).status_code==404
    assert len(c.get('/v1/sessions/'+s+'/history',headers=a).json()['turns'])==1
    for other in (b,d):
        assert ask(c,other,s,'hello').status_code==404
        assert c.get('/v1/sessions/'+s+'/history',headers=other).status_code==404
    assert data[4].search.call_count==1


def test_order_lookup_and_route(api):
    c,(a,b,d),_=api; s=session(c,a)
    assert c.get('/v1/orders/1042',headers=a).json()['order_status']=='shipped'
    for who in (b,d):
        assert c.get('/v1/orders/1042',headers=who).status_code==404
    assert c.get('/v1/orders/9999',headers=a).status_code==404
    assert ask(c,a,s,'Where is my order 1042?').json()['text']=='Order #1042 is shipped.'
    assert ask(c,a,s,'What is its status?').json()['text']=='Order #1042 is shipped.'


def test_confirmation(api):
    c,(a,b,d),data=api; s=session(c,a)
    data[4].search.return_value=[]
    draft=ask(c,a,s,'How do I repair a circuit?').json()['handoff']
    body={'confirmation_id':draft['confirmation_id'],'confirmed':True}
    for invalid in [False,1,'true',None]:
        assert c.post('/v1/escalations',headers=a,json={**body,'confirmed':invalid}).status_code==422
    assert ask(c,a,s,'yes').status_code==200
    assert c.get('/v1/escalations',headers=a).json()=={'tickets':[]}
    for other in (b,d):
        assert c.post('/v1/escalations',headers=other,json=body).status_code==404
    r=c.post('/v1/escalations',headers=a,json=body); assert r.status_code==200
    assert c.post('/v1/escalations',headers=a,json=body).json()==r.json()
    assert len(c.get('/v1/escalations',headers=a).json()['tickets'])==1
    assert c.get('/v1/escalations',headers=b).json()=={'tickets':[]}


def test_session_capacity(api):
    c,(a,b,d),_=api
    for _ in range(4): session(c,a)
    assert c.post('/v1/sessions',headers=a).status_code==503


def test_unexpected_error_is_generic(api):
    c,(a,b,d),data=api
    data[4].source.side_effect=RuntimeError('secret db credentials')
    r=c.get('/v1/sources/'+'a'*64,headers=a)
    assert r.status_code==500 and r.json()=={'detail':'Service unavailable'}


def test_loopback_http(api):
    import socket
    import threading
    import time
    import httpx
    import uvicorn
    client, (a,b,d), _ = api
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
        server=uvicorn.Server(uvicorn.Config(client.app, access_log=False, log_level='warning', ws='none'))
        thread=threading.Thread(target=server.run,kwargs={'sockets':[sock]},daemon=True)
        thread.start()
        try:
            deadline=time.monotonic()+10
            while not server.started and thread.is_alive() and time.monotonic()<deadline:
                time.sleep(.05)
            assert server.started
            with httpx.Client(base_url=f'http://127.0.0.1:{port}',trust_env=False,timeout=10) as c:
                assert c.get('/health').status_code==200
                assert c.post('/v1/sessions').status_code==401
                s=session(c,a)
                assert ask(c,a,s,'Where is my order 1042?').json()['text']=='Order #1042 is shipped.'
                assert ask(c,b,s,'Where is my order 1042?').status_code==404
        finally:
            server.should_exit=True
            thread.join(timeout=10)
        assert not thread.is_alive()
