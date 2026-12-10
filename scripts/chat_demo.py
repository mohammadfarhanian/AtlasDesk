"""Integrated synthetic demo, with optional local real retrieval and inference."""
import argparse
import json
import os
from datetime import date
from secrets import token_urlsafe

from atlasdesk.advanced import RankedPassage, MiniLMReranker
from atlasdesk.chat import ChatService, SessionNotFound
from atlasdesk.documents import Page, Chunk
from atlasdesk.escalation import AuthorizedEscalations
from atlasdesk.security import Principal, TokenAuthenticator, token_digest, AuthorizedKnowledge
from atlasdesk.support import Order, OrderStore, AuthorizedOrders
from atlasdesk.order_tool import OllamaOrderSelector
from atlasdesk.ollama import OllamaGenerator
from atlasdesk.verification import OllamaVerifier


class DemoKnowledge:
    def __init__(self, auth): self.auth = auth
    def search(self, authorization, question):
        principal = self.auth.authenticate(authorization)
        if 'liquid damage' not in question.lower(): return []
        text = 'Accidental liquid damage is excluded from the warranty.'
        page = Page(principal.tenant_id, 'liquid', 2, 'liquid.pdf', 'synthetic', 1, text)
        return [RankedPassage(Chunk('a'*64, page, 0, len(text), text), 1, 1.)]

    def source(self, authorization, ident):
        from atlasdesk.security import SourceNotFound
        hits = self.search(authorization, 'liquid damage')
        if ident != hits[0].chunk.chunk_id:
            raise SourceNotFound()
        return hits[0].chunk


class DemoGenerator:
    def generate(self, messages):
        return json.dumps({'status':'answered','claims':[{'text':'Accidental liquid damage is excluded from the warranty.', 'citations':[{'chunk_id':'S1'}]}]})


class DemoVerifier:
    def verify(self, context, answer): return (True,) * len(answer.claims)


class DemoSelector:
    def select(self, question):
        import re
        ident = re.search(r'[0-9]+', question).group()
        return {'role':'assistant','tool_calls':[{'function':{'name':'get_order_status','arguments':{'order_id':ident}}}]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true')
    args = parser.parse_args()
    a,b,c = (token_urlsafe(32) for _ in range(3))
    auth = TokenAuthenticator({token_digest(a):Principal('alice','eval_pilot_a'), token_digest(b):Principal('bob','eval_pilot_a'), token_digest(c):Principal('alice','eval_pilot_b')})
    a,b,c = ('Bearer '+t for t in (a,b,c))
    orders = AuthorizedOrders(OrderStore([Order('eval_pilot_a','alice','1042','shipped'),Order('eval_pilot_a','bob','1043','processing')]),auth)
    escalations = AuthorizedEscalations(auth)
    if args.live:
        from atlasdesk.postgres import PostgresIndex
        from atlasdesk.dense import MiniLMEmbedder
        knowledge = AuthorizedKnowledge(PostgresIndex(os.environ['ATLASDESK_DSN']), auth, MiniLMEmbedder(), scorer=MiniLMReranker(), clock=lambda: date(2026,12,1))
        factories = (OllamaOrderSelector,OllamaGenerator,OllamaVerifier)
    else:
        knowledge = DemoKnowledge(auth)
        factories = (DemoSelector,DemoGenerator,DemoVerifier)
    chat = ChatService(auth,knowledge,orders,escalations,selector_factory=factories[0],generator_factory=factories[1],verifier_factory=factories[2])
    session = chat.start(a)
    print('LIVE local inference' if args.live else 'OFFLINE scripted components (not model evaluation)')
    failed=[]
    for q, route, status, expected in [
        ('Is accidental liquid damage covered?', 'rag','answered','excluded'),
        ('Where is my order 1042?', 'order','answered','shipped'),
        ('What is its status?', 'order','answered','shipped'),
        ('Where is my order 1043?', 'order','abstained','Order not found'),
        ('How do I solder a damaged charging circuit?', 'rag','abstained',None),
    ]:
        result=chat.ask(a,session,q)
        print(f'{result.route} | {result.status} | {result.text}')
        if result.route!=route or result.status!=status or (expected and expected not in result.text): failed.append(q)
    draft=result.handoff
    assert not escalations.list_tickets(a)
    if draft is None:
        failed.append('No handoff for unsupported question')
    else:
        print('Before confirmation: 0 tickets')
        chat.ask(a,session,'yes')
        assert not escalations.list_tickets(a)
        ticket=escalations.confirm(a,draft.confirmation_id,confirmed=True)
        assert escalations.confirm(a,draft.confirmation_id,confirmed=True)==ticket
        print('Explicitly confirmed: 1 ticket')
    for token in (b,c):
        try: chat.history(token,session)
        except SessionNotFound: print('Foreign session: blocked')
        else: raise AssertionError('Session leaked')
    print('Stored recent turns:',len(chat.history(a,session)))
    if failed: raise SystemExit('Smoke failures: '+', '.join(failed))
    print('Integrated chat smoke checks passed.')


if __name__=='__main__': main()
