"""Exercise the actual launcher over a real loopback socket without LLM/DB."""
import importlib.util
from pathlib import Path
from secrets import token_urlsafe
import socket
import threading
import time
from unittest.mock import Mock

import pytest
import uvicorn
from atlasdesk.api import create_app
from atlasdesk.security import Principal, TokenAuthenticator, token_digest
from atlasdesk.support import AuthorizedOrders, Order, OrderStore

spec = importlib.util.spec_from_file_location('serve_api', Path(__file__).resolve().parents[1] / 'scripts/serve_api.py')
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


def test_occupied_port_does_not_build_or_print(monkeypatch, capsys):
    with launcher.reserve_listener(0) as listener:
        listener.listen()
        monkeypatch.setattr(launcher, 'PORT', listener.getsockname()[1])
        build = Mock()
        monkeypatch.setattr(launcher, 'build_demo', build)
        assert launcher.main() == 1
        build.assert_not_called()
        out = capsys.readouterr()
        assert 'No tokens generated' in out.err and not out.out


@pytest.mark.parametrize('bad_token', [False, True])
def test_startup_checks_live_credentials_before_printing(bad_token, capsys):
    principals = [Principal('alice','a'), Principal('bob','a'), Principal('carol','b')]
    tokens = {p.subject: token_urlsafe(32) for p in principals}
    auth = TokenAuthenticator({token_digest(tokens[p.subject]): p for p in principals})
    orders = AuthorizedOrders(OrderStore([
        Order('a','alice','1042','shipped'), Order('a','bob','1043','processing'),
        Order('b','carol','1044','delivered')]), auth)
    app = create_app(auth, Mock(), Mock(), orders, Mock(), mode='offline-scripted')
    if bad_token:
        tokens['alice'] = token_urlsafe(32)
    with launcher.reserve_listener(0) as sock:
        port = sock.getsockname()[1]
        server = launcher.VerifiedServer(uvicorn.Config(app, access_log=False, log_level='warning', ws='none'), tokens, port)
        thread = threading.Thread(target=server.run, kwargs={'sockets':[sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 10
            while not server.verified and thread.is_alive() and time.monotonic() < deadline:
                time.sleep(.02)
            assert server.verified is not bad_token
            if bad_token:
                thread.join(5)
                assert not thread.is_alive()
        finally:
            server.should_exit = True
            thread.join(5)
        assert not thread.is_alive()
    out = capsys.readouterr()
    if bad_token:
        assert 'no tokens published' in out.err
        assert all(t not in out.out for t in tokens.values())
    else:
        assert 'HTTP credential self-check passed' in out.out
        assert all(t in out.out and launcher.fingerprint(t) in out.out for t in tokens.values())
