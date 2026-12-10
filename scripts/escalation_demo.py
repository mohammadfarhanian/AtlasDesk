"""Local synthetic handoff demo. No real tickets, external messages or LLM calls."""
from secrets import token_urlsafe
from atlasdesk.security import Principal, TokenAuthenticator, token_digest
from atlasdesk.escalation import AuthorizedEscalations, HandoffNotFound


def main():
    a,b,c = (token_urlsafe(32) for _ in range(3))
    auth = TokenAuthenticator({token_digest(a):Principal('alice','a'),token_digest(b):Principal('bob','a'),token_digest(c):Principal('alice','b')})
    service = AuthorizedEscalations(auth)
    a,b,c = ('Bearer '+t for t in (a,b,c))
    draft = service.propose(a,'How can I repair a damaged charging circuit?',reason='insufficient_evidence')
    print('Handoff proposed:', draft.question)
    assert not service.list_tickets(a)
    print('Before confirmation: 0 tickets')
    for name,token in [('Same tenant, other customer',b),('Other tenant',c)]:
        try: service.confirm(token,draft.confirmation_id,confirmed=True)
        except HandoffNotFound: print(name+': Handoff not found')
        else: raise AssertionError('Unauthorized confirmation')
    try: service.confirm(a,draft.confirmation_id,confirmed=False)
    except ValueError: print('Unconfirmed: blocked')
    else: raise AssertionError('Missing confirmation accepted')
    ticket = service.confirm(a,draft.confirmation_id,confirmed=True)
    print('Confirmed:',ticket.ticket_id,ticket.status)
    assert service.confirm(a,draft.confirmation_id,confirmed=True) == ticket
    assert service.list_tickets(a) == (ticket,)
    assert not service.list_tickets(b) and not service.list_tickets(c)
    print('Duplicate confirmation: same ticket; total 1')
    print('Synthetic escalation checks passed.')


if __name__ == '__main__': main()
