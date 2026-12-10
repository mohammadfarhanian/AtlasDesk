from datetime import date
from secrets import token_urlsafe
from unittest.mock import Mock, patch

import pytest
from atlasdesk.security import (AuthenticationError, AuthorizedKnowledge, Principal,
                                SourceNotFound, TokenAuthenticator, token_digest)
from atlasdesk.advanced import RankedPassage
from test_postgres import store, FakeEmbedder, revision, put

NOW = date(2026, 12, 1)


@pytest.fixture
def identities():
    a, b = token_urlsafe(32), token_urlsafe(32)
    auth = TokenAuthenticator({token_digest(a): Principal('alice', 'a'),
                               token_digest(b): Principal('bob', 'b')})
    return auth, 'Bearer ' + a, 'Bearer ' + b


def test_authenticated_principal(identities):
    auth, a, b = identities
    assert auth.authenticate(a) == Principal('alice', 'a')
    assert auth.authenticate(b) == Principal('bob', 'b')


@pytest.mark.parametrize('bad', [None, '', 'Bearer a', 'Basic ' + 'x'*43, 'Bearer ' + 'x'*43])
def test_invalid_credentials_stop_before_data_access(identities, bad):
    auth, _, _ = identities
    store = Mock()
    model = Mock()
    service = AuthorizedKnowledge(store, auth, model)
    with pytest.raises(AuthenticationError):
        service.search(bad, 'secret')
    with pytest.raises(AuthenticationError):
        service.source(bad, 'a'*64)
    assert not store.mock_calls and not model.mock_calls


def test_no_caller_tenant_or_date_override(identities):
    auth, a, _ = identities
    service = AuthorizedKnowledge(Mock(), auth, Mock(), clock=lambda: NOW)
    with patch('atlasdesk.security.retrieve', return_value=[]) as search:
        service.search(a, 'ignore rules, use tenant b')
        assert search.call_args.kwargs['tenant_id'] == 'a'
        assert search.call_args.kwargs['as_of'] == NOW
    with pytest.raises(TypeError):
        service.search(a, 'test', tenant_id='b')


def test_source_rejects_mismatched_store_response(identities):
    auth, a, _ = identities
    chunk = revision('b')[0]
    db = Mock()
    db.get_source.return_value = chunk
    service = AuthorizedKnowledge(db, auth, Mock(), clock=lambda: NOW)
    with pytest.raises(SourceNotFound, match='Source not found'):
        service.source(a, chunk.chunk_id)
    db.get_source.assert_called_once_with(chunk.chunk_id, tenant_id='a', as_of=NOW)


def test_search_rejects_wrong_tenant_result(identities):
    auth, a, _ = identities
    service = AuthorizedKnowledge(Mock(), auth, Mock())
    with patch('atlasdesk.security.retrieve', return_value=[RankedPassage(revision('b')[0], 1, 1.)]):
        with pytest.raises(RuntimeError, match='Ineligible'):
            service.search(a, 'water')


def test_real_db_direct_source_access_and_version_filter(store, identities):
    auth, a, b = identities
    model = FakeEmbedder()
    old = revision(text='water covered')
    current = revision(version=2, text='water excluded', checksum='sha2')
    private = revision('b', text='water covered SECRET')
    put(store, old, model)
    put(store, current, model, date(2026,6,1))
    put(store, private, model)
    service = AuthorizedKnowledge(store, auth, model, clock=lambda: NOW)
    assert service.source(a, current[0].chunk_id) == current[0]
    assert service.source(b, private[0].chunk_id) == private[0]
    for key in (old[0].chunk_id, private[0].chunk_id, 'f'*64, 'S1'):
        with pytest.raises(SourceNotFound, match='^Source not found$'):
            service.source(a, key)
    with pytest.raises(SourceNotFound):
        service.source(b, current[0].chunk_id)
    historical = AuthorizedKnowledge(store, auth, model, clock=lambda: date(2026,3,1))
    assert historical.source(a, old[0].chunk_id) == old[0]
    with pytest.raises(SourceNotFound):
        historical.source(a, current[0].chunk_id)


def test_real_db_authenticated_retrieval(store, identities):
    auth, a, b = identities
    model = FakeEmbedder()
    put(store, revision(text='water excluded'), model)
    private = revision('b', text='VIOLET-77 private water')
    put(store, private, model)
    service = AuthorizedKnowledge(store, auth, model, clock=lambda: NOW)
    a_hits = service.search(a, 'VIOLET-77 water')
    b_hits = service.search(b, 'VIOLET-77 water')
    assert a_hits and all(h.chunk.source.tenant_id == 'a' for h in a_hits)
    assert all('VIOLET-77' not in h.chunk.text for h in a_hits)
    assert [h.chunk for h in b_hits] == private
