"""Run the fictional AtlasDesk API; publish credentials only after live verification."""
import asyncio
import hashlib
import http.client
import os
import socket
import sys

import uvicorn
from atlasdesk.api_demo import build_demo

HOST = '127.0.0.1'
PORT = 8765


def reserve_listener(port=PORT):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((HOST, port))
        return sock
    except BaseException:
        sock.close()
        raise


def check_credentials(port, tokens):
    """Verify the actual listener using read-only synthetic order lookups."""
    def status(path, token=None):
        conn = http.client.HTTPConnection(HOST, port, timeout=5)
        try:
            headers = {} if token is None else {'Authorization': 'Bearer ' + token}
            conn.request('GET', path, headers=headers)
            response = conn.getresponse()
            response.read()
            return response.status
        finally:
            conn.close()

    if status('/v1/orders/1042') != 401:
        raise RuntimeError('Anonymous order access check failed')
    for name, order_id in (('alice', '1042'), ('bob', '1043'), ('carol', '1044')):
        if status('/v1/orders/' + order_id, tokens[name]) != 200:
            raise RuntimeError(f'{name} credential self-check failed')
    if status('/v1/orders/1043', tokens['alice']) != 404:
        raise RuntimeError('Order isolation check failed')


def fingerprint(token):
    return hashlib.sha256(token.encode('ascii')).hexdigest()[:16]


class VerifiedServer(uvicorn.Server):
    def __init__(self, config, tokens, port):
        super().__init__(config)
        self.tokens = tokens
        self.port = port
        self.verified = False

    async def startup(self, sockets=None):
        await super().startup(sockets=sockets)
        if not self.started or self.should_exit:
            return
        try:
            await asyncio.to_thread(check_credentials, self.port, self.tokens)
        except Exception:
            print('Credential self-check failed; no tokens published. Server stopping.', file=sys.stderr, flush=True)
            self.should_exit = True
            return
        self.verified = True
        print(f'AtlasDesk PID {os.getpid()} — HTTP credential self-check passed.', flush=True)
        print('Local fictional demo credentials (valid until restart; do not share):', flush=True)
        for name, token in self.tokens.items():
            print(f'{name}: {token}', flush=True)
            print(f'{name} fingerprint: {fingerprint(token)}', flush=True)


def main():
    try:
        sock = reserve_listener(PORT)
    except OSError:
        print(f'Cannot reserve {HOST}:{PORT}. Stop the existing listener first. No tokens generated.', file=sys.stderr)
        return 1
    with sock:
        os.environ.setdefault('ATLASDESK_STATE_DB', '.local/atlasdesk.sqlite3')
        app, tokens = build_demo()
        server = VerifiedServer(uvicorn.Config(app, host=HOST, port=PORT, access_log=False, ws='none'), tokens, PORT)
        server.run(sockets=[sock])
        return 0 if server.verified else 1


if __name__ == '__main__':
    raise SystemExit(main())
