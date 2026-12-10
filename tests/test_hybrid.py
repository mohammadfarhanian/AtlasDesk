from datetime import date

import pytest

from atlasdesk.dense import SearchHit
from atlasdesk.hybrid import tokenize, lexical_search, fuse_rankings
from test_postgres import FakeEmbedder, revision, put, store


def hit(chunk, score=1.0):
    return SearchHit(chunk, score)


def test_tokenizer_preserves_identifiers():
    assert tokenize('Model ZX-4050, error E104.') == ['model', 'zx-4050', 'error', 'e104']


def test_rrf_agreement_and_trace():
    a, b, c = [revision(doc=x)[0] for x in ('a', 'b', 'c')]
    result = fuse_rankings([hit(a, 100), hit(b, 5)], [hit(c, .9), hit(b, .1)], k=3)
    assert result[0].chunk == b
    assert result[0].score == pytest.approx(2/62)
    assert (result[0].lexical_rank, result[0].dense_rank) == (2, 2)
    assert result[0].lexical_score == 5
    assert result[0].dense_score == .1
    assert len(result) == 3


def test_rrf_missing_branch_and_ties():
    a, b = [revision(doc=x)[0] for x in ('a', 'b')]
    assert fuse_rankings([], []) == []
    only = fuse_rankings([], [hit(a, -.2)])[0]
    assert only.lexical_rank is None and only.lexical_score is None
    assert only.dense_rank == 1 and only.score == pytest.approx(1/61)
    assert [h.chunk.chunk_id for h in fuse_rankings([hit(a)], [hit(b)])] == sorted([a.chunk_id, b.chunk_id])


def test_rrf_rejects_duplicate_and_invalid_config():
    a = hit(revision()[0])
    with pytest.raises(ValueError, match='Duplicate'):
        fuse_rankings([a,a], [])
    for config in ({'k': 0}, {'rrf_constant': -1}, {'rrf_constant': True}):
        with pytest.raises(ValueError):
            fuse_rankings([a], [], **config)


def test_empty_lexical():
    assert lexical_search('E104', []) == []
    assert lexical_search('!!!', revision()) == []


def test_lexical_exact_code_and_no_match():
    pytest.importorskip('rank_bm25')
    a = revision(doc='a', text='Error E104 sensor failure')[0]
    b = revision(doc='b', text='Error E105 power failure')[0]
    assert [h.chunk for h in lexical_search('E104', [a,b])] == [a]
    assert lexical_search('unknown', [a,b]) == []
    assert len(lexical_search('error', [a,b])) == 2
    assert [h.chunk for h in lexical_search('ZX-4050', revision(text='ZX-4050 charging'))] == revision(text='ZX-4050 charging')


def test_lexical_deterministic_tie_and_repeat_query():
    pytest.importorskip('rank_bm25')
    a,b = [revision(doc=x, text='water excluded')[0] for x in ('a','b')]
    hits = lexical_search('water water', [a,b], k=1)
    assert hits == lexical_search('water', [b,a], k=1)
    assert hits[0].chunk.chunk_id == min(a.chunk_id, b.chunk_id)
    assert hits[0].score > 0


def test_real_db_hybrid_independent_candidates_and_filters(store):
    model = FakeEmbedder()
    # Fake embedder favors 'water' for the query. Exact E104 match is a different vector.
    a = revision(doc='code', text='E104 sensor failure')
    b = revision(doc='topic', text='water damage may require contacting an authorized service center immediately')
    put(store, a, model)
    put(store, b, model)
    put(store, revision('b', text='E104 water SECRET'), model)
    put(store, revision(doc='policy', text='E104 water old'), model)
    put(store, revision(doc='policy', version=2, checksum='sha2', text='new policy'), model, date(2026,6,1))
    put(store, revision(doc='future', text='E104 water future'), model, date(2027,1,1))
    model.calls.clear()
    result = store.search_hybrid('E104 water', tenant_id='a', as_of=date(2026,11,30), embedder=model, k=2, candidate_k=2)
    assert model.calls == [['E104 water']]
    assert a[0] in [h.chunk for h in result.lexical]
    assert b[0] in [h.chunk for h in result.dense]
    assert all(h.chunk.source.tenant_id == 'a' and h.chunk.source.document_id != 'future' and 'old' not in h.chunk.text for h in (*result.lexical, *result.dense, *result.fused))
    assert len(result.fused) == 2
    # Candidate depth one: an exact code outside dense candidates is still retrieved.
    result = store.search_hybrid('E104 water', tenant_id='a', as_of=date(2026,11,30), embedder=model, k=1, candidate_k=1)
    assert result.dense[0].chunk == b[0]
    assert result.lexical[0].chunk == a[0]
    # Query both methods independently; the exact-code-only question matches just a.
    result = store.search_hybrid('E104', tenant_id='a', as_of=date(2026,11,30), embedder=model, k=1, candidate_k=3)
    assert [h.chunk for h in result.lexical] == a
    assert result.fused[0].chunk == a[0]
    unmatched = store.search_hybrid('unmatchedword', tenant_id='a', as_of=date(2026,11,30), embedder=model)
    assert not unmatched.lexical and unmatched.dense
    missing = store.search_hybrid('E104', tenant_id='missing', as_of=date(2026,11,30), embedder=model)
    assert not missing.fused and not missing.dense and not missing.lexical


def test_real_db_hybrid_same_snapshot(store):
    model = FakeEmbedder()
    old = revision(text='water old E104')
    new = revision(version=2, checksum='sha2', text='water new E105')
    put(store, old, model)
    # Simulate a concurrent policy change during query embedding, with a different connection.
    class UpdatingEmbedder(FakeEmbedder):
        def encode(self, texts):
            put(store, new, model, date(2026,6,1))
            return super().encode(texts)
    result = store.search_hybrid('water E104', tenant_id='a', as_of=date(2026,11,30), embedder=UpdatingEmbedder())
    assert [h.chunk for h in result.lexical] == old
    assert [h.chunk for h in result.dense] == old
    result = store.search_hybrid('water E105', tenant_id='a', as_of=date(2026,11,30), embedder=model)
    assert [h.chunk for h in result.lexical] == new
    assert [h.chunk for h in result.dense] == new


def test_rrf_rejects_conflicting_identity():
    from dataclasses import replace
    a = revision()[0]
    with pytest.raises(ValueError, match='Conflicting'):
        fuse_rankings([hit(a)], [hit(replace(a, text='different'))])


def test_hybrid_config_validated_before_connection():
    from atlasdesk.postgres import PostgresIndex
    for kwargs in ({'k': 3, 'candidate_k': 2}, {'rrf_constant': 0}, {'candidate_k': True}):
        with pytest.raises(ValueError):
            PostgresIndex('unused').search_hybrid('water', tenant_id='a', as_of=date(2026,12,1), embedder=FakeEmbedder(), **kwargs)
