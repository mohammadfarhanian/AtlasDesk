"""Offline real SQLite + API smoke; never uses the operator's persistent state."""
from pathlib import Path
from tempfile import TemporaryDirectory
from secrets import token_urlsafe
from fastapi.testclient import TestClient
from atlasdesk.api import create_app
from atlasdesk.security import Principal,TokenAuthenticator,token_digest
from atlasdesk.local_state import LocalState,PersistentEscalations
from atlasdesk.chat import ChatService
from atlasdesk.support import AuthorizedOrders,OrderStore


def main():
    with TemporaryDirectory() as folder:
        path=Path(folder)/'state.sqlite3'
        def make():
            tokens=[token_urlsafe(32) for _ in range(2)]
            auth=TokenAuthenticator({token_digest(t):p for t,p in zip(tokens,[Principal('alice','a'),Principal('bob','a')])})
            state=LocalState(path); esc=PersistentEscalations(auth,state)
            orders=AuthorizedOrders(OrderStore([]),auth)
            chat=ChatService(auth,None,orders,esc,selector_factory=None,generator_factory=None,verifier_factory=None)
            app=create_app(auth,chat,None,orders,esc,mode='offline-state-smoke',audit=state.audit)
            return TestClient(app),[{'Authorization':'Bearer '+t} for t in tokens],state
        client,(a,b),_=make()
        with client:
            r=client.post('/v1/sessions',headers=a); assert r.status_code==201
            r=client.post('/v1/chat',headers=a,json={'session_id':r.json()['session_id'],'question':'Create a support ticket'}); assert r.status_code==200
            body={'confirmation_id':r.json()['handoff']['confirmation_id'],'confirmed':True}
            assert client.post('/v1/escalations',headers=b,json=body).status_code==404
            r=client.post('/v1/escalations',headers=a,json=body); assert r.status_code==200
            ticket=r.json()
        client,(a,b),state=make()
        with client:
            assert client.get('/v1/escalations',headers=a).json()=={'tickets':[ticket]}
            assert client.get('/v1/escalations',headers=b).json()=={'tickets':[]}
            assert client.post('/v1/escalations',headers=a,json=body).json()==ticket
        with state.transaction() as conn:
            assert conn.execute('SELECT COUNT(*) FROM handoffs WHERE ticket_id IS NOT NULL').fetchone()[0]==1
            assert conn.execute('SELECT COUNT(*) FROM audit').fetchone()[0]==7
        print('SQLite restart, rotating credentials, tenant/customer access, consent retry, and audit smoke passed.')

if __name__=='__main__': main()
