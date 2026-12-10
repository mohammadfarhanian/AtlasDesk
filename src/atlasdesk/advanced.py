"""Experimental adaptive retrieval and optional candidate-only reranking."""
from dataclasses import dataclass
from typing import Protocol, Sequence
import re
import numpy as np
from atlasdesk.documents import Chunk
from atlasdesk.hybrid import HybridResult

IDENTIFIER = re.compile(r'\b[A-Z]{1,5}-?\d{2,6}\b')


def adaptive_weights(query: str) -> tuple[float, float]:
    if not query.strip():
        raise ValueError('Non-empty query required')
    return (0.8, 0.2) if IDENTIFIER.search(query.upper()) else (0.0, 1.0)


class PairScorer(Protocol):
    def score(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray: ...


class MiniLMReranker:
    name = 'cross-encoder/ms-marco-MiniLM-L6-v2'
    revision = 'c5f2b386de279a97c53a702dd5189d1c407160dc'
    max_length = 512

    def __init__(self):
        from sentence_transformers import CrossEncoder
        self._model = CrossEncoder(self.name, revision=self.revision, device='cpu',
                                   max_length=self.max_length, local_files_only=True,
                                   trust_remote_code=False, model_kwargs={'use_safetensors': True})

    def score(self, pairs):
        for query, text in pairs:
            ids = self._model.tokenizer(query, text, add_special_tokens=True,
                                        truncation=False)['input_ids']
            if len(ids) > self.max_length:
                raise ValueError('Query-passage pair exceeds reranker token limit')
        return self._model.predict(list(pairs), batch_size=16, show_progress_bar=False)


@dataclass(frozen=True)
class RankedPassage:
    chunk: Chunk
    initial_rank: int
    initial_score: float
    rerank_score: float | None = None


def select_candidates(query: str, result: HybridResult, *, strategy: str, k: int = 20) -> list[RankedPassage]:
    from atlasdesk.hybrid import fuse_rankings
    if not query.strip() or type(k) is not int or k < 1:
        raise ValueError('Non-empty query and positive k required')
    if strategy == 'dense':
        hits = result.dense[:k]
    elif strategy == 'hybrid':
        hits = fuse_rankings(result.lexical, result.dense, k=k)
    elif strategy == 'adaptive':
        hits = fuse_rankings(result.lexical, result.dense, k=k, weights=adaptive_weights(query))
    else:
        raise ValueError('Unknown retrieval strategy')
    return [RankedPassage(h.chunk, i, h.score) for i, h in enumerate(hits, 1)]


def rerank(query: str, candidates: Sequence[RankedPassage], scorer: PairScorer, *, k: int = 5) -> list[RankedPassage]:
    if not query.strip() or type(k) is not int or k < 1:
        raise ValueError('Non-empty query and positive k required')
    if len({h.chunk.chunk_id for h in candidates}) != len(candidates):
        raise ValueError('Duplicate candidate')
    if not candidates:
        return []
    scores = np.asarray(scorer.score([(query, h.chunk.text) for h in candidates]), dtype=float)
    if scores.shape != (len(candidates),) or not np.isfinite(scores).all():
        raise ValueError('Invalid reranker scores')
    # Scores are logits, not calibrated evidence probabilities. No zero cutoff.
    ranked = [RankedPassage(h.chunk, h.initial_rank, h.initial_score, float(s))
              for h, s in zip(candidates, scores)]
    return sorted(ranked, key=lambda h: (-h.rerank_score, h.initial_rank, h.chunk.chunk_id))[:k]


def retrieve(store, query, *, tenant_id, as_of, embedder, strategy='hybrid',
             candidate_k=20, k=5, scorer=None):
    """Use the already tenant/version-filtered snapshot; no independent auth claim."""
    if (type(k) is not int or type(candidate_k) is not int or not 1 <= k <= candidate_k
            or strategy not in ('dense', 'hybrid', 'adaptive') or not query.strip()):
        raise ValueError('Invalid retrieval configuration')
    result = store.search_hybrid(query, tenant_id=tenant_id, as_of=as_of, embedder=embedder,
                                 k=candidate_k, candidate_k=candidate_k)
    candidates = select_candidates(query, result, strategy=strategy, k=candidate_k)
    return candidates[:k] if scorer is None else rerank(query, candidates, scorer, k=k)
