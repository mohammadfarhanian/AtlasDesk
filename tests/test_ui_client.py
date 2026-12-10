import httpx
import pytest
from atlasdesk.ui_client import LocalAPI, UIError


def client(status=200, data=None, calls=None):
    def handle(req):
        if calls is not None:
            calls.append(req)
        return httpx.Response(status, json=data if data is not None else {})
    return LocalAPI('fictional-token', transport=httpx.MockTransport(handle))


def test_start():
    calls=[]
    assert client(201, {'session_id':'s'*32}, calls).start() == 's'*32
    r=calls[0]
    assert r.method=='POST' and str(r.url)=='http://127.0.0.1:8765/v1/sessions'
    assert r.headers['authorization']=='Bearer fictional-token'


def test_ask():
    import json
    calls=[]
    assert client(data={'status':'abstained'}, calls=calls).ask('s'*32,'question')['status']=='abstained'
    assert json.loads(calls[0].content)=={'session_id':'s'*32,'question':'question'}


def test_source():
    calls=[]
    assert client(data={'text':'evidence'}, calls=calls).source('abc')['text']=='evidence'
    assert calls[0].url.path=='/v1/sources/abc' and calls[0].method=='GET'


@pytest.mark.parametrize('bad',['../orders/1042','https://evil.example','a?x=b','',None])
def test_bad_source(bad):
    calls=[]
    with pytest.raises(UIError): client(calls=calls).source(bad)
    assert not calls


def test_confirm():
    import json
    calls=[]
    assert client(data={'ticket_id':'T-1'},calls=calls).confirm('a'*32)['ticket_id']=='T-1'
    assert calls[0].url.path=='/v1/escalations'
    assert json.loads(calls[0].content)=={'confirmation_id':'a'*32,'confirmed':True}


def test_tickets():
    calls=[]
    assert client(data={'tickets':[]},calls=calls).tickets()==[]
    assert calls[0].method=='GET' and calls[0].url.path=='/v1/escalations'


@pytest.mark.parametrize('status',[301,401,404,422,500,503])
def test_http_errors(status):
    calls=[]
    with pytest.raises(UIError) as err: client(status, {'detail':'secret'},calls).start()
    assert 'secret' not in str(err.value) and len(calls)==1


def test_bad_token():
    with pytest.raises(UIError): LocalAPI('token\r\n')


def test_connection_error():
    def handle(req): raise httpx.ConnectError('private detail')
    with pytest.raises(UIError, match='Local API unavailable'):
        LocalAPI('token',transport=httpx.MockTransport(handle)).start()
