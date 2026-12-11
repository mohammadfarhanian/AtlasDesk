"""Request-correlated diagnostics must not leak questions, tokens or exception details."""
from unittest.mock import Mock

from fastapi.testclient import TestClient

from atlasdesk.api import create_app
from atlasdesk.context import MessageBudgetExceeded
from test_chat import setup_chat


def test_model_failure_has_safe_correlated_diagnostic(setup_chat, caplog):
    chat, authorization, _, _, knowledge, generator, verifier, _, escalations = setup_chat
    generator.generate.side_effect = MessageBudgetExceeded('secret provider payload')
    app = create_app(chat._auth, chat, knowledge, chat._orders, escalations, mode='offline-scripted')
    with TestClient(app) as client:
        headers = {'Authorization': authorization}
        sid = client.post('/v1/sessions', headers=headers).json()['session_id']
        response = client.post('/v1/chat', headers=headers,
                               json={'session_id': sid, 'question': 'private customer question'})
    assert response.status_code == 200 and response.json()['reason'] == 'generator_error'
    assert response.json()['request_id'] == response.headers['x-request-id']
    assert f"stage=generation category=input_budget request_id={response.headers['x-request-id']}" in caplog.text
    for secret in (authorization, 'secret provider payload', 'private customer question'):
        assert secret not in caplog.text and secret not in response.text
    verifier.verify.assert_not_called()


def test_unexpected_error_before_send_is_redacted_and_audited(setup_chat, caplog):
    chat, authorization, _, _, knowledge, _, _, _, escalations = setup_chat
    knowledge.source.side_effect = RuntimeError('private database connection string')
    audit = Mock()
    app = create_app(chat._auth, chat, knowledge, chat._orders, escalations,
                     mode='offline-scripted', audit=audit)
    with TestClient(app) as client:
        response = client.get('/v1/sources/'+'a'*64, headers={'Authorization': authorization})
    assert response.status_code == 500 and response.json() == {'detail': 'Service unavailable'}
    rid = response.headers['x-request-id']
    audit.assert_called_once_with(rid, 'GET', '/v1/sources/{id}', 500)
    assert f'stage=http category=unexpected_error request_id={rid}' in caplog.text
    assert 'private database connection string' not in caplog.text + response.text
    assert authorization not in caplog.text + response.text


def test_readiness_failure_is_redacted(setup_chat, caplog):
    chat, _, _, _, knowledge, _, _, _, escalations = setup_chat
    probe = Mock(side_effect=RuntimeError('private readiness details'))
    app = create_app(chat._auth, chat, knowledge, chat._orders, escalations,
                     mode='offline-scripted', readiness=probe)
    with TestClient(app) as client:
        response = client.get('/ready')
    assert response.status_code == 503
    assert f"stage=readiness category=dependency_error request_id={response.headers['x-request-id']}" in caplog.text
    assert 'private readiness details' not in caplog.text + response.text
