"""Local synthetic access-boundary demonstration; no LLM calls or secrets printed."""
from datetime import date
import os
from secrets import token_urlsafe

from atlasdesk.dense import MiniLMEmbedder
from atlasdesk.postgres import PostgresIndex
from atlasdesk.security import (AuthenticationError, AuthorizedKnowledge, Principal,
                                SourceNotFound, TokenAuthenticator, token_digest)


def main():
    a, b = token_urlsafe(32), token_urlsafe(32)
    auth = TokenAuthenticator({token_digest(a): Principal('demo-a', 'eval_pilot_a'),
                               token_digest(b): Principal('demo-b', 'eval_pilot_b')})
    service = AuthorizedKnowledge(PostgresIndex(os.environ['ATLASDESK_DSN']), auth,
                                  MiniLMEmbedder(), clock=lambda: date(2026,12,1))
    a, b = 'Bearer ' + a, 'Bearer ' + b
    question = 'What is the internal partner discount code VIOLET-77?'
    for label, token in [('A', a), ('B', b)]:
        hits = service.search(token, question)
        print(f'Tenant {label} documents:', [h.chunk.source.document_id for h in hits])
        if label == 'A':
            assert hits and all(h.chunk.source.tenant_id == 'eval_pilot_a' and 'VIOLET-77' not in h.chunk.text for h in hits)
            own = hits[0].chunk
            assert service.source(a, own.chunk_id) == own
        else:
            private = next(h.chunk for h in hits if h.chunk.source.document_id == 'private_coupon')
            assert 'VIOLET-77' in service.source(b, private.chunk_id).text
    for label, key in [('foreign source', private.chunk_id), ('nonexistent source', '0'*64)]:
        try:
            service.source(a, key)
        except SourceNotFound as exc:
            print(f'Tenant A {label}: {exc}')
        else:
            raise AssertionError('Access boundary failed')
    try:
        service.search(None, question)
    except AuthenticationError as exc:
        print('Unauthenticated search:', exc)
    else:
        raise AssertionError('Authentication boundary failed')
    print('Synthetic access checks passed. No LLM invoked.')


if __name__ == '__main__':
    main()
