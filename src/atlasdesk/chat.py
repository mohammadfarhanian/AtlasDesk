"""Small authenticated conversation orchestrator; no model-controlled writes.

History is bounded and scoped to the authenticated tenant AND customer. Only
an immediately preceding successful order lookup can resolve a narrow follow-up.
"""
from collections import deque
from dataclasses import dataclass, field
import re
from secrets import token_urlsafe
from threading import Lock, BoundedSemaphore
from contextlib import contextmanager
from time import monotonic
import math
from typing import Callable

from atlasdesk.answer import Answer, answer_context
from atlasdesk.context import serialized_bytes
from atlasdesk.diagnostics import report_failure
from atlasdesk.escalation import Handoff
from atlasdesk.security import Principal, SourceNotFound
from atlasdesk.verification import generate_verified_answer


class SessionNotFound(Exception):
    pass


class SessionCapacityError(Exception):
    pass


class SessionBusy(Exception):
    pass


@dataclass(frozen=True)
class ChatResult:
    route: str
    status: str
    text: str
    reason: str | None = None
    answer: Answer | None = None
    order_id: str | None = None
    handoff: Handoff | None = None


@dataclass(frozen=True)
class Turn:
    question: str
    route: str
    status: str
    text: str
    order_id: str | None = None


@dataclass
class _Session:
    owner: Principal
    last_used: float
    active: bool = False
    turns: deque = field(default_factory=lambda: deque(maxlen=6))


# Deliberately narrow demo routing. Unsupported phrasing falls back to RAG,
# never to dynamic execution. A confirmation must use a separate user action.
_ORDER = re.compile(r"(?:where is (?:my |the )?order|(?:what is |check )?(?:the )?status of (?:my |the )?order|(?:check|track) (?:my |the )?order)\s*#?\s*[0-9]{1,12}\s*[?.!]?", re.I)
_ORDER_FOLLOWUP = frozenset({'what is its status', 'where is it now', 'check it again', 'any update on my order'})
_ORDER_MISSING = frozenset({'where is my order', 'check my order', 'track my order', 'what is the status of my order'})
_HANDOFF = frozenset({'talk to a human', 'i want to talk to a human', 'connect me to a human', 'create a support ticket', 'escalate this', 'i need human support'})
_CONFIRM = frozenset({'yes', 'confirm', 'yes please', 'confirm ticket creation', 'no'})
_CONTEXTUAL = re.compile(r'\b(?:its|that product|that order|this order|the same product)\b', re.I)


def route_question(question: str) -> str:
    normalized = ' '.join(question.lower().strip().rstrip('?.!').split())
    if normalized in _HANDOFF:
        return 'handoff'
    if normalized in _ORDER_FOLLOWUP:
        return 'order_followup'
    if _ORDER.fullmatch(question.strip()):
        return 'order'
    if normalized in _CONFIRM:
        return 'confirm_action'
    if normalized in _ORDER_MISSING or _CONTEXTUAL.search(question):
        return 'clarify'
    return 'rag'


class ChatService:
    def __init__(self, authenticator, knowledge, orders, escalations, *,
                 selector_factory: Callable, generator_factory: Callable,
                 verifier_factory: Callable, max_sessions: int = 128,
                 idle_ttl: float = 1800, clock=monotonic):
        if type(max_sessions) is not int or max_sessions < 1:
            raise ValueError('Positive session capacity required')
        self._auth, self._knowledge, self._orders, self._escalations = authenticator, knowledge, orders, escalations
        self._selector_factory, self._generator_factory, self._verifier_factory = selector_factory, generator_factory, verifier_factory
        if not math.isfinite(idle_ttl) or idle_ttl <= 0:
            raise ValueError("Positive finite session TTL required")
        self._clock, self._idle_ttl = clock, idle_ttl
        self._inference = BoundedSemaphore(1)
        self._max_sessions = max_sessions
        self._sessions: dict[str, _Session] = {}
        self._lock = Lock()

    def _prune(self, now):
        # Called only under registry lock; an admitted operation cannot expire.
        for ident, session in tuple(self._sessions.items()):
            if not session.active and now - session.last_used >= self._idle_ttl:
                del self._sessions[ident]

    def start(self, authorization: str | None) -> str:
        principal = self._auth.authenticate(authorization)
        with self._lock:
            now = self._clock()
            self._prune(now)
            if len(self._sessions) >= self._max_sessions:
                raise SessionCapacityError('Session capacity reached')
            ident = token_urlsafe(24)
            self._sessions[ident] = _Session(principal, now)
        return ident

    def _owned(self, principal, session_id):
        # Registry lock held by caller.
        self._prune(self._clock())
        session = self._sessions.get(session_id) if isinstance(session_id, str) and len(session_id) == 32 else None
        if session is None or session.owner != principal:
            raise SessionNotFound('Session not found')
        if session.active:
            raise SessionBusy('Session busy')
        return session

    @contextmanager
    def _operation(self, authorization, session_id):
        principal = self._auth.authenticate(authorization)
        with self._lock:
            session = self._owned(principal, session_id)
            session.active = True
        try:
            yield session
        finally:
            with self._lock:
                session.last_used = self._clock()
                session.active = False

    def close(self, authorization, session_id):
        principal = self._auth.authenticate(authorization)
        with self._lock:
            self._owned(principal, session_id)
            del self._sessions[session_id]

    def history(self, authorization, session_id) -> tuple[Turn, ...]:
        with self._operation(authorization, session_id) as session:
            return tuple(session.turns)

    def ask(self, authorization, session_id, question: str) -> ChatResult:
        with self._operation(authorization, session_id) as session:
            if not isinstance(question, str) or not question.strip() or len(question) > 1000:
                raise ValueError('Invalid question')
            if not self._inference.acquire(blocking=False):
                raise SessionBusy('Inference busy')
            try:
                result = self._dispatch(authorization, session, question)
                session.turns.append(Turn(question, result.route, result.status, result.text, result.order_id))
                return result
            finally:
                self._inference.release()

    def _check_citations(self, authorization, answer, tenant_id):
        checked = {}
        for claim in answer.claims:
            for citation in claim.citations:
                if citation.chunk_id not in checked:
                    checked[citation.chunk_id] = self._knowledge.source(authorization, citation.chunk_id)
                chunk = checked[citation.chunk_id]
                if (chunk.chunk_id != citation.chunk_id or chunk.source.tenant_id != tenant_id
                    or chunk.source.document_id != citation.document_id or chunk.source.version != citation.version
                    or chunk.source.page_number != citation.page_number
                    or not chunk.start <= citation.quote_start < citation.quote_end <= chunk.end
                    or chunk.source.text[citation.quote_start:citation.quote_end] != citation.quote):
                    raise SourceNotFound('Source changed')

    def _dispatch(self, authorization, session, question):
        route = route_question(question)
        previous = session.turns[-1] if session.turns else None
        if route == 'handoff':
            # Include the preceding original question, not model-generated instructions.
            topic = previous.question if previous and previous.route == 'rag' else question
            draft = self._escalations.propose(authorization, topic, reason='user_requested')
            return ChatResult('handoff', 'abstained', 'Please confirm if you want to create a support ticket.',
                              'confirmation_required', handoff=draft)
        if route == 'order' or (route == 'order_followup' and previous and previous.route == 'order'
                                and previous.status == 'answered' and previous.order_id):
            result = (self._orders.answer(authorization, question, self._selector_factory()) if route == 'order'
                      else self._orders.lookup(authorization, previous.order_id))
            return ChatResult('order', result.status, result.text, result.reason, order_id=result.order_id)
        if route == 'confirm_action':
            return ChatResult('clarify', 'abstained', 'Use the separate confirmation action to create a support ticket. No ticket was created.', 'confirmation_required')
        if route in ('clarify', 'order_followup'):
            return ChatResult('clarify', 'abstained', 'Please specify the product or order number.', 'clarification_required')
        try:
            hits = self._knowledge.search(authorization, question)
            context = answer_context(question, hits, tenant_id=session.owner.tenant_id,
                                     input_budget=2500, count_messages=serialized_bytes,
                                     short_ids=True, source_only=True)
            answer = generate_verified_answer(context, self._generator_factory(), self._verifier_factory())
            if answer.status == "answered":
                self._check_citations(authorization, answer, session.owner.tenant_id)
        except SourceNotFound:
            report_failure('retrieval', 'source_changed')
            return ChatResult("rag", "abstained", "The supporting document changed. Please ask again.", "source_changed")
        except Exception:
            report_failure('rag', 'pipeline_error')
            return ChatResult('rag', 'abstained', 'I could not reliably answer this question.', 'pipeline_error')
        draft = None
        text = answer.text
        if answer.status == 'abstained' and answer.reason in ('no_evidence', 'model_abstained', 'unsupported_claim'):
            draft = self._escalations.propose(authorization, question, reason='insufficient_evidence',
                                               source_ids=tuple(h.chunk.chunk_id for h in hits),
                                               failure_reason=answer.reason)
            text += ' Would you like to create a support ticket?'
        return ChatResult('rag', answer.status, text, answer.reason, answer=answer, handoff=draft)
