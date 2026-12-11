"""Synthetic local demo composition. No real accounts or public deployment."""
import os
from secrets import token_urlsafe

from atlasdesk.api import create_app
from atlasdesk.advanced import MiniLMReranker
from atlasdesk.chat import ChatService
from atlasdesk.escalation import AuthorizedEscalations
from atlasdesk.security import AuthorizedKnowledge, Principal, TokenAuthenticator, token_digest
from atlasdesk.support import AuthorizedOrders, Order, OrderStore
from atlasdesk.order_tool import OllamaOrderSelector
from atlasdesk.ollama import OllamaGenerator
from atlasdesk.verification import OllamaVerifier
from atlasdesk.readiness import demo_ready


def build_demo():
    from atlasdesk.postgres import PostgresIndex
    from atlasdesk.dense import MiniLMEmbedder
    principals = [Principal('alice','eval_pilot_a'), Principal('bob','eval_pilot_a'),
                  Principal('carol','eval_pilot_b')]
    tokens = {p.subject: token_urlsafe(32) for p in principals}
    auth = TokenAuthenticator({token_digest(tokens[p.subject]): p for p in principals})
    orders = AuthorizedOrders(OrderStore([Order('eval_pilot_a','alice','1042','shipped'),
                Order('eval_pilot_a','bob','1043','processing'),
                Order('eval_pilot_b','carol','1044','delivered')]), auth)
    state = None
    if os.getenv('ATLASDESK_STATE_DB'):
        from atlasdesk.local_state import LocalState, PersistentEscalations
        state = LocalState(os.environ['ATLASDESK_STATE_DB'])
    escalations = PersistentEscalations(auth, state) if state else AuthorizedEscalations(auth)
    dsn = os.environ['ATLASDESK_DSN']
    embedder = MiniLMEmbedder()
    knowledge = AuthorizedKnowledge(PostgresIndex(dsn), auth, embedder, scorer=MiniLMReranker())
    chat = ChatService(auth, knowledge, orders, escalations, selector_factory=OllamaOrderSelector,
                       generator_factory=OllamaGenerator, verifier_factory=OllamaVerifier)
    ingestion = operator_auth = None
    root = os.getenv('ATLASDESK_INGEST_ROOT')
    jobs = os.getenv('ATLASDESK_INGEST_JOBS')
    if bool(root) != bool(jobs):
        raise ValueError('Both ingestion environment variables are required')
    if root:
        from atlasdesk.ingestion import IngestionService
        operators = [Principal('operator_a','eval_pilot_a'), Principal('operator_b','eval_pilot_b')]
        tokens.update({p.subject: token_urlsafe(32) for p in operators})
        operator_auth = TokenAuthenticator({token_digest(tokens[p.subject]): p for p in operators})
        ingestion = IngestionService(root, jobs, PostgresIndex(dsn), MiniLMEmbedder)
    app = create_app(
        auth, chat, knowledge, orders, escalations,
        mode='live-local',
        readiness=lambda: demo_ready(dsn, embedder.spec, ('eval_pilot_a', 'eval_pilot_b')),
        ingestion=ingestion, operator_auth=operator_auth,
        audit=state.audit if state else None,
    )
    return app, tokens
