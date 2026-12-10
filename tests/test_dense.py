from dataclasses import replace

import numpy as np
import pytest

from atlasdesk.documents import Page, chunk_pages
from atlasdesk.dense import DenseIndex, ModelSpec, MiniLMEmbedder


class FakeEmbedder:
    spec = ModelSpec('fixture', '1', 3)

    def __init__(self):
        self.calls = []

    def encode(self, texts):
        self.calls.append(list(texts))
        return np.array([[1., 0., 0.] if 'water' in text else [0., 1., 0.]
                         for text in texts])


def chunks():
    return chunk_pages([
        Page('a', 'warranty', 1, 'a.pdf', 'a', 1, 'water excluded'),
        Page('a', 'battery', 1, 'b.pdf', 'b', 1, 'battery charging'),
        Page('b', 'warranty', 1, 'c.pdf', 'c', 1, 'water covered SECRET'),
    ])


def test_rank_and_filter_before_encoding():
    model = FakeEmbedder()
    index = DenseIndex.build(chunks(), tenant_id='a', embedder=model)
    results = index.search('water?', embedder=model, k=1)
    assert [r.chunk.text for r in results] == ['water excluded']
    assert results[0].score == pytest.approx(1.)
    assert model.calls == [['water excluded', 'battery charging'], ['water?']]


def test_other_tenant_index():
    model = FakeEmbedder()
    index = DenseIndex.build(chunks(), tenant_id='b', embedder=model)
    assert [r.chunk.text for r in index.search('water', embedder=model)] == ['water covered SECRET']


def test_model_mismatch_even_same_dimensions():
    model = FakeEmbedder()
    index = DenseIndex.build(chunks(), tenant_id='a', embedder=model)
    different = FakeEmbedder()
    different.spec = replace(model.spec, revision='2')
    with pytest.raises(ValueError, match='model'):
        index.search('water', embedder=different)
    assert not different.calls


@pytest.mark.parametrize('bad', [np.ones((2, 2)), np.zeros((2, 3)), np.full((2, 3), np.nan)])
def test_bad_vectors(bad):
    model = FakeEmbedder()
    model.encode = lambda texts: bad
    with pytest.raises(ValueError):
        DenseIndex.build(chunks(), tenant_id='a', embedder=model)


def test_empty_tenant_no_model_calls():
    model = FakeEmbedder()
    index = DenseIndex.build(chunks(), tenant_id='missing', embedder=model)
    assert index.search('water', embedder=model) == []
    assert not model.calls


def test_duplicate_chunks_rejected():
    model = FakeEmbedder()
    data = chunks()
    with pytest.raises(ValueError, match='Duplicate'):
        DenseIndex.build(data + data, tenant_id='a', embedder=model)


def test_invalid_query_and_k():
    model = FakeEmbedder()
    index = DenseIndex.build(chunks(), tenant_id='a', embedder=model)
    for query, k in [(' ', 1), ('water', 0)]:
        with pytest.raises(ValueError):
            index.search(query, embedder=model, k=k)


def test_query_vectors_validated():
    model = FakeEmbedder()
    index = DenseIndex.build(chunks(), tenant_id='a', embedder=model)
    model.encode = lambda texts: np.zeros((1, 3))
    with pytest.raises(ValueError):
        index.search('water', embedder=model)


def test_top_k_and_deterministic_ties():
    model = FakeEmbedder()
    data = chunks()[:2]
    model.encode = lambda texts: np.tile([2., 0., 0.], (len(texts), 1))
    index = DenseIndex.build(data, tenant_id='a', embedder=model)
    results = index.search('water', embedder=model, k=20)
    assert [r.chunk.chunk_id for r in results] == sorted(c.chunk_id for c in data)
    assert all(r.score == pytest.approx(1.) for r in results)


def test_token_limit_guard_before_model_call():
    # Test the adapter's guard with a fake tokenizer, not live inference.
    class Tokenizer:
        def __call__(self, text, *, add_special_tokens, truncation):
            assert add_special_tokens and not truncation
            return {'input_ids': [101] + [1] * len(text.split()) + [102]}

    class Backend:
        tokenizer = Tokenizer()
        max_seq_length = 256
        def encode(self, texts, **kwargs):
            pytest.fail('oversized input reached model')

    adapter = MiniLMEmbedder.__new__(MiniLMEmbedder)
    adapter._model = Backend()
    with pytest.raises(ValueError, match='256'):
        adapter.encode(['water ' * 255])
