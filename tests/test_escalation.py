from concurrent.futures import ThreadPoolExecutor
from secrets import token_urlsafe
import pytest
from atlasdesk.security import AuthenticationError, Principal, TokenAuthenticator, token_digest
from atlasdesk.escalation import AuthorizedEscalations, HandoffNotFound


@pytest.fixture
def setup():
    tokens = [token_urlsafe(32) for _ in range(3)]
    auth = TokenAuthenticator(dict(zip(map(token_digest, tokens), [Principal('alice','a'), Principal('bob','a'), Principal('alice','b')])))
    now = [0.0]
    return AuthorizedEscalations(auth, clock=lambda: now[0]), ['Bearer '+t for t in tokens], now


def propose(service, token):
    return service.propose(token, 'How do I repair my device?', reason='insufficient_evidence')


def test_propose_then_confirm(setup):
    service, (a,b,c), _ = setup
    draft = propose(service,a)
    assert service.list_tickets(a) == ()
    ticket = service.confirm(a,draft.confirmation_id,confirmed=True)
    assert ticket.question == draft.question and ticket.reason == draft.reason and ticket.status == 'open'
    assert service.list_tickets(a) == (ticket,)
    assert service.list_tickets(b) == service.list_tickets(c) == ()


@pytest.mark.parametrize('confirmed', [False, None, 1, 'true'])
def test_requires_explicit_boolean(setup, confirmed):
    service,(a,_,_),_ = setup
    draft = propose(service,a)
    with pytest.raises(ValueError,match='Explicit confirmation'):
        service.confirm(a,draft.confirmation_id,confirmed=confirmed)
    assert not service.list_tickets(a)


@pytest.mark.parametrize('which',[1,2])
def test_foreign_pending_and_created(setup, which):
    service,tokens,_ = setup
    a,foreign = tokens[0],tokens[which]
    draft = propose(service,a)
    with pytest.raises(HandoffNotFound):
        service.confirm(foreign,draft.confirmation_id,confirmed=True)
    service.confirm(a,draft.confirmation_id,confirmed=True)
    with pytest.raises(HandoffNotFound):
        service.confirm(foreign,draft.confirmation_id,confirmed=True)
    assert not service.list_tickets(foreign)


def test_duplicate_concurrent_confirm(setup):
    service,(a,_,_),_ = setup
    draft = propose(service,a)
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(lambda _:service.confirm(a,draft.confirmation_id,confirmed=True),range(8)))
    assert all(t == results[0] for t in results)
    assert service.list_tickets(a) == (results[0],)


def test_expired_confirmation(setup):
    service,(a,_,_),now = setup
    draft = propose(service,a)
    now[0] = 300
    with pytest.raises(HandoffNotFound):
        service.confirm(a,draft.confirmation_id,confirmed=True)
    assert not service.list_tickets(a)


def test_replaced_draft(setup):
    service,(a,_,_),_ = setup
    old = propose(service,a)
    new = service.propose(a,'Another question',reason='user_requested')
    with pytest.raises(HandoffNotFound):
        service.confirm(a,old.confirmation_id,confirmed=True)
    assert service.confirm(a,new.confirmation_id,confirmed=True).question == 'Another question'


def test_unauthenticated(setup):
    service,(a,_,_),_ = setup
    draft = propose(service,a)
    for action in (lambda:propose(service,None),lambda:service.confirm(None,draft.confirmation_id,confirmed=True),lambda:service.list_tickets(None)):
        with pytest.raises(AuthenticationError): action()
    assert not service.list_tickets(a)


@pytest.mark.parametrize('question,reason',[('', 'user_requested'),('x'*1001,'user_requested'),('Help','arbitrary')])
def test_invalid_draft(setup,question,reason):
    service,(a,_,_),_ = setup
    with pytest.raises(ValueError):
        service.propose(a,question,reason=reason)
    assert not service.list_tickets(a)


def test_unknown_confirmation(setup):
    service,(a,_,_),_ = setup
    with pytest.raises(HandoffNotFound,match='Handoff not found'):
        service.confirm(a,token_urlsafe(24),confirmed=True)
