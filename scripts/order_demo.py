"""Synthetic order authorization and optional live tool-selection smoke test."""
import argparse
from secrets import token_urlsafe
from atlasdesk.security import AuthenticationError, Principal, TokenAuthenticator, token_digest
from atlasdesk.support import AuthorizedOrders, Order, OrderStore
from atlasdesk.order_tool import OllamaOrderSelector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true', help='Use local Qwen3 to select the tool')
    args = parser.parse_args()
    a, b, c = (token_urlsafe(32) for _ in range(3))
    auth = TokenAuthenticator({token_digest(a): Principal('alice', 'a'),
                               token_digest(b): Principal('bob', 'a'),
                               token_digest(c): Principal('carol', 'b')})
    service = AuthorizedOrders(OrderStore([Order('a', 'alice', '1042', 'shipped'),
                                          Order('a', 'bob', '1043', 'processing'),
                                          Order('b', 'carol', '1044', 'delivered')]), auth)
    a, b, c = ('Bearer ' + t for t in (a, b, c))
    cases = [('Alice own', a, '1042', 'shipped'), ('Bob own', b, '1043', 'processing'),
             ('Carol own', c, '1044', 'delivered'), ('Alice same-tenant foreign', a, '1043', None),
             ('Alice cross-tenant foreign', a, '1044', None), ('Alice nonexistent', a, '9999', None)]
    for name, token, order_id, expected in cases:
        result = service.lookup(token, order_id)
        print(f'{name}: {result.text}')
        assert result.order_status == expected
        assert result.reason == ('order_not_found' if expected is None else None)
    try:
        service.lookup(None, '1042')
    except AuthenticationError:
        print('Unauthenticated: Authentication required')
    else:
        raise AssertionError('Authentication boundary failed')
    print('Deterministic access checks passed.')
    if args.live:
        selector = OllamaOrderSelector()
        failed = []
        for name, token, order_id, expected in cases:
            result = service.answer(token, f'Where is my order {order_id}?', selector)
            print(f'Live {name}: {result.text} (reason={result.reason})')
            print('  Attempts:', selector.last_attempts)
            if (result.order_status != expected or
                    result.reason != ('order_not_found' if expected is None else None)):
                failed.append(name)
        if failed:
            raise SystemExit('Live smoke failures: ' + ', '.join(failed))
        print('Live tool-selection smoke checks passed.')


if __name__ == '__main__':
    main()
