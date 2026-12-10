"""Confirmed fictional support handoff; no model-controlled writes."""
from dataclasses import dataclass
from secrets import token_urlsafe
from threading import Lock
from time import monotonic

from atlasdesk.security import Principal, TokenAuthenticator


class HandoffNotFound(Exception):
    pass


@dataclass(frozen=True)
class Handoff:
    confirmation_id: str
    question: str
    reason: str


@dataclass(frozen=True)
class Ticket:
    ticket_id: str
    question: str
    reason: str
    status: str = 'open'


class AuthorizedEscalations:
    """In-memory demo. Explicit confirmation endpoint is a trusted caller boundary."""
    def __init__(self, authenticator: TokenAuthenticator, *, clock=monotonic):
        self._auth = authenticator
        self._clock = clock
        self._lock = Lock()
        self._pending: dict[str, tuple[Principal, Handoff, float]] = {}
        self._created: dict[str, tuple[Principal, Ticket]] = {}

    def propose(self, authorization: str | None, question: str, *, reason: str, source_ids=(), failure_reason=None) -> Handoff:
        principal = self._auth.authenticate(authorization)
        if not isinstance(question, str) or not question.strip() or len(question) > 1000:
            raise ValueError('Invalid question')
        if reason not in ('user_requested', 'insufficient_evidence'):
            raise ValueError('Invalid handoff reason')
        with self._lock:
            now = self._clock()
            self._pending = {k:v for k,v in self._pending.items() if v[2] > now}
            # At most one unconfirmed draft per authenticated customer.
            self._pending = {k:v for k,v in self._pending.items() if v[0] != principal}
            ident = token_urlsafe(24)
            draft = Handoff(ident, question, reason)
            self._pending[ident] = (principal, draft, now + 300)
            return draft

    def confirm(self, authorization: str | None, confirmation_id: str, *, confirmed: bool) -> Ticket:
        principal = self._auth.authenticate(authorization)
        if confirmed is not True:
            raise ValueError('Explicit confirmation required')
        if not isinstance(confirmation_id, str) or len(confirmation_id) != 32:
            raise HandoffNotFound('Handoff not found')
        with self._lock:
            existing = self._created.get(confirmation_id)
            if existing is not None:
                if existing[0] != principal:
                    raise HandoffNotFound('Handoff not found')
                return existing[1]
            entry = self._pending.get(confirmation_id)
            if entry is None or entry[0] != principal or entry[2] <= self._clock():
                raise HandoffNotFound('Handoff not found')
            draft = entry[1]
            ticket = Ticket('T-' + token_urlsafe(18), draft.question, draft.reason)
            self._created[confirmation_id] = (principal, ticket)
            del self._pending[confirmation_id]
            return ticket

    def list_tickets(self, authorization: str | None) -> tuple[Ticket, ...]:
        principal = self._auth.authenticate(authorization)
        with self._lock:
            return tuple(ticket for owner, ticket in self._created.values() if owner == principal)
