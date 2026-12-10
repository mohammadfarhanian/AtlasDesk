"""Reproduce known L11.2 gaps on synthetic, offline fixtures. Not acceptance tests.
No database, model, external network, or real credentials. Exit nonzero if probe behavior changes.
"""
import json
from secrets import token_urlsafe
from fastapi.testclient import TestClient
from atlasdesk.api import create_app
from atlasdesk.chat import ChatService
from atlasdesk.escalation import AuthorizedEscalations
from atlasdesk.security import Principal, TokenAuthenticator, token_digest, SourceNotFound
from atlasdesk.support import AuthorizedOrders, OrderStore
from chat_demo import DemoKnowledge, DemoGenerator, DemoVerifier, DemoSelector


def main():
    token = token_urlsafe(32)
    auth = TokenAuthenticator({token_digest(token): Principal('audit-user', 'audit-tenant')})
    headers = {'Authorization': 'Bearer ' + token}
    orders = AuthorizedOrders(OrderStore([]), auth)
    esc = AuthorizedEscalations(auth)

    class RetiredSource(DemoKnowledge):
        def source(self, authorization, ident):
            self.auth.authenticate(authorization)
            raise SourceNotFound('Source not found')

    knowledge = RetiredSource(auth)
    chat = ChatService(auth, knowledge, orders, esc, selector_factory=DemoSelector,
                       generator_factory=DemoGenerator, verifier_factory=DemoVerifier,
                       max_sessions=4)
    app = create_app(auth, chat, knowledge, orders, esc, mode='offline-scripted')
    with TestClient(app, raise_server_exceptions=False) as client:
        def start():
            response = client.post('/v1/sessions', headers=headers)
            assert response.status_code == 201
            return response.json()['session_id']

        s = start()
        path = '/v1/sessions/' + s
        question = {'session_id': s, 'question': 'Is accidental liquid damage covered?'}
        result = client.post('/v1/chat', headers=headers, json=question)
        assert result.status_code == 200 and result.json()['status'] == 'answered'
        cite = result.json()['answer']['claims'][0]['citations'][0]['chunk_id']
        status = client.get('/v1/sources/' + cite, headers=headers).status_code
        assert status == 404
        print('REPRODUCED: simulated source retirement: answered chat, source HTTP 404')

        raw = json.dumps(question).encode() + b' ' * 65536
        response = client.post('/v1/chat', headers={**headers, 'Content-Type': 'application/json'}, content=raw)
        assert response.status_code == 200
        print(f'REPRODUCED: {len(raw)}-byte request accepted despite short question limit')

        draft = client.post('/v1/chat', headers=headers, json={'session_id': s, 'question': 'Talk to a human'}).json()['handoff']
        raw = ('{"confirmation_id":' + json.dumps(draft['confirmation_id']) + ',"confirmed":false,"confirmed":true}').encode()
        response = client.post('/v1/escalations', headers={**headers, 'Content-Type':'application/json'}, content=raw)
        assert response.status_code == 200 and len(esc.list_tickets(headers['Authorization'])) == 1
        print('REPRODUCED: duplicate contradictory consent keys accepted (synthetic ticket)')

        assert client.delete(path, headers=headers).status_code == 404
        for _ in range(3):
            start()
        assert client.post('/v1/sessions', headers=headers).status_code == 503
        assert client.get(path + '/history', headers=headers).status_code == 200
        print('REPRODUCED: session slots exhausted; no close endpoint; old session still active')
        assert client.get('/health').json()['status'] == 'alive'
        assert client.get('/ready').status_code == 404
        print('REPRODUCED: liveness available; readiness endpoint absent')
    print('Five baseline gaps reproduced. This is diagnostic evidence, not a release pass.')


if __name__ == '__main__':
    main()
