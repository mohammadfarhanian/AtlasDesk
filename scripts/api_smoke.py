"""Live local HTTP smoke; ephemeral credentials and port, no token logging."""
import socket
import threading
import time
import httpx
import uvicorn
from atlasdesk.api_demo import build_demo


def check(app, tokens):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, access_log=False, log_level='warning', ws='none'))
        thread = threading.Thread(target=server.run, kwargs={'sockets':[sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 10
            while not server.started and thread.is_alive() and time.monotonic() < deadline:
                time.sleep(.05)
            if not server.started:
                raise RuntimeError('Local HTTP server did not start')
            with httpx.Client(base_url=f'http://127.0.0.1:{port}', timeout=600, trust_env=False) as client:
                a,b,c = ({'Authorization':'Bearer '+tokens[n]} for n in ('alice','bob','carol'))
                def request(method, path, status, headers=None, **kw):
                    response = client.request(method, path, headers=headers, **kw)
                    print(f'{method} {path.split("/")[2] if path.startswith("/v1/") else path} -> {response.status_code}', flush=True)
                    assert response.status_code == status, (path, response.status_code, status)
                    return response.json()
                request('GET','/health',200)
                request('GET','/ready',200)
                request('POST','/v1/sessions',401)
                session = request('POST','/v1/sessions',201,a)['session_id']
                def ask(q):
                    return request('POST','/v1/chat',200,a,json={'session_id':session,'question':q})
                result = ask('Is accidental liquid damage covered?')
                assert result['status']=='answered' and 'excluded' in result['text'].lower(), result['reason']
                cite = result['answer']['claims'][0]['citations'][0]
                path = '/v1/sources/'+cite['chunk_id']
                source = request('GET',path,200,a)
                assert cite['quote'] in source['text'] and cite['version']==source['version']
                request('GET',path,404,c)
                request('GET','/v1/sessions/'+session+'/history',404,b)
                request('GET','/v1/orders/1042',200,a)
                request('GET','/v1/orders/1043',404,a)
                assert ask('Where is my order 1042?')['text']=='Order #1042 is shipped.'
                assert ask('What is its status?')['text']=='Order #1042 is shipped.'
                result = ask('How do I solder a damaged charging circuit?')
                assert result['status']=='abstained' and result['handoff'], result['reason']
                body = {'confirmation_id':result['handoff']['confirmation_id'],'confirmed':True}
                assert not request('GET','/v1/escalations',200,a)['tickets']
                request('POST','/v1/escalations',404,b,json=body)
                t = request('POST','/v1/escalations',200,a,json=body)
                assert request('POST','/v1/escalations',200,a,json=body)==t
                assert len(request('GET','/v1/escalations',200,a)['tickets'])==1
                assert not request('GET','/v1/escalations',200,b)['tickets']
                request('DELETE','/v1/sessions/'+session,404,b)
                request('DELETE','/v1/sessions/'+session,200,a)
                request('GET','/v1/sessions/'+session+'/history',404,a)
                print('Live HTTP smoke checks passed.')
        finally:
            server.should_exit = True
            thread.join(timeout=10)


if __name__=='__main__':
    check(*build_demo())
