from dataclasses import replace
from datetime import date
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest

from atlasdesk.dense import ModelSpec
from atlasdesk.documents import Page, chunk_pages
from atlasdesk.postgres import PostgresIndex


class FakeEmbedder:
    spec = ModelSpec('fixture', '1', 384)

    def __init__(self):
        self.calls = []

    def encode(self, texts):
        self.calls.append(list(texts))
        vectors = np.zeros((len(texts), 384), dtype='float32')
        for i, t in enumerate(texts):
            vectors[i, 0 if 'water' in t else 1] = 1
        return vectors


def revision(tenant='a', version=1, text='water excluded', checksum='sha1', doc='warranty'):
    return chunk_pages([Page(tenant, doc, version, 'fixture.pdf', checksum, 1, text)])


@pytest.mark.parametrize('bad', ['mixed', 'duplicate', 'span', 'empty'])
def test_invalid_revision_before_connection(bad):
    chunks = revision()
    if bad == 'mixed':
        chunks += revision('b')
    elif bad == 'duplicate':
        chunks += chunks
    elif bad == 'span':
        chunks = [replace(chunks[0], text='wrong')]
    else:
        chunks = []
    model = FakeEmbedder()
    with pytest.raises(ValueError):
        PostgresIndex('unused').index_revision(chunks, tenant_id='a', effective_from=date(2026,1,1), embedder=model)
    assert not model.calls


def test_invalid_vector_before_connection():
    model = FakeEmbedder()
    model.encode = lambda texts: np.zeros((len(texts),384))
    with pytest.raises(ValueError, match='norm'):
        PostgresIndex('unused').index_revision(revision(), tenant_id='a', effective_from=date(2026,1,1), embedder=model)


@pytest.fixture
def store():
    dsn = os.getenv('ATLASDESK_TEST_DSN')
    if not dsn:
        pytest.skip('Set ATLASDESK_TEST_DSN for real database tests')
    import psycopg
    from psycopg import sql
    from psycopg.conninfo import make_conninfo
    schema = 'ad_test_' + uuid4().hex
    with psycopg.connect(dsn) as conn:
        conn.execute('CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public')
        conn.execute(sql.SQL('CREATE SCHEMA {}').format(sql.Identifier(schema)))
    try:
        index = PostgresIndex(make_conninfo(dsn, options=f'-c search_path={schema},public'))
        index.initialize(Path(__file__).resolve().parents[1] / 'sql/001_dense_store.sql')
        yield index
    finally:
        with psycopg.connect(dsn) as conn:
            conn.execute(sql.SQL('DROP SCHEMA {} CASCADE').format(sql.Identifier(schema)))


def put(store, chunks, model, effective=date(2026,1,1)):
    return store.index_revision(chunks, tenant_id=chunks[0].source.tenant_id, effective_from=effective, embedder=model)


def search(store, model, tenant='a', as_of=date(2026,11,30), k=5):
    return store.search('water', tenant_id=tenant, as_of=as_of, embedder=model, k=k)


def test_real_db_rank_tenant_spans_and_reopen(store):
    model = FakeEmbedder()
    put(store, revision(), model)
    put(store, revision('b', text='water covered SECRET'), model)
    put(store, revision(doc='battery', text='battery charging'), model)
    model.calls.clear()
    hits = search(PostgresIndex(store.dsn), model)
    assert [h.chunk.text for h in hits] == ['water excluded','battery charging']
    assert hits[0].score == pytest.approx(1)
    assert hits[0].chunk == revision()[0]
    assert model.calls == [['water']]
    assert search(store, model, tenant='b')[0].chunk.text == 'water covered SECRET'
    assert search(store, model, tenant='missing') == []
    assert len(search(store, model, k=1)) == 1


def test_real_db_dates_and_idempotent_reindex(store):
    model = FakeEmbedder()
    old = revision(text='water covered')
    new = revision(version=2, text='water excluded', checksum='sha2')
    put(store, old, model)
    put(store, new, model, date(2026,6,1))
    put(store, new, model, date(2026,6,1))
    assert [h.chunk.text for h in search(store, model)] == ['water excluded']
    assert [h.chunk.text for h in search(store, model, as_of=date(2026,5,31))] == ['water covered']
    assert search(store, model, as_of=date(2025,12,31)) == []
    with pytest.raises(ValueError, match='new version'):
        put(store, revision(version=2, text='water changed', checksum='sha3'), model, date(2026,6,1))
    assert search(store, model)[0].chunk.text == 'water excluded'


def test_real_db_model_mismatch_and_rebuild(store):
    model = FakeEmbedder()
    put(store, revision(), model)
    second = FakeEmbedder()
    second.spec = replace(model.spec, revision='2')
    with pytest.raises(ValueError, match='model'):
        search(store, second)
    assert not second.calls
    put(store, revision(), second)
    assert search(store, second)[0].chunk.text == 'water excluded'
    with pytest.raises(ValueError, match='model'):
        search(store, model)


def test_real_db_failed_write_rolls_back(store):
    import psycopg
    model = FakeEmbedder()
    a = revision()
    b = revision('b')
    put(store, a, model)
    put(store, b, model)
    # Deliberately corrupt a candidate's ID to trigger the database PK constraint.
    with pytest.raises(psycopg.errors.UniqueViolation):
        put(store, [replace(a[0], chunk_id=b[0].chunk_id)], model)
    assert search(store, model)[0].chunk == a[0]
