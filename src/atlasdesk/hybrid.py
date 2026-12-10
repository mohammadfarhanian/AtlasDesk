"""Small-corpus lexical ranking and reciprocal rank fusion."""
from dataclasses import dataclass
import re
import math
from typing import Sequence

from atlasdesk.dense import SearchHit
from atlasdesk.documents import Chunk


def tokenize(text: str) -> list[str]:
    """English demo tokens, preserving ASCII hyphenated product codes."""
    return re.findall(r'[a-z0-9]+(?:-[a-z0-9]+)*', text.lower())


def lexical_search(query: str, chunks: Sequence[Chunk], *, k: int = 20) -> list[SearchHit]:
    """Rank only the caller's already authorized, applicable snapshot."""
    if type(k) is not int or k < 1:
        raise ValueError('Positive integer k required')
    terms = list(dict.fromkeys(tokenize(query)))
    corpus = [tokenize(c.text) for c in chunks]
    if not terms or not any(corpus):
        return []
    from rank_bm25 import BM25Plus

    # Positive IDF even on very small corpora; delta=0 avoids a nonmatch bonus.
    model = BM25Plus(corpus, k1=1.5, b=0.75, delta=0.0)
    scores = model.get_scores(terms)
    query_terms = set(terms)
    matched = [i for i, tokens in enumerate(corpus) if query_terms.intersection(tokens)]
    ranked = sorted(matched, key=lambda i: (-scores[i], chunks[i].chunk_id))
    return [SearchHit(chunks[i], float(scores[i])) for i in ranked[:k]]


@dataclass(frozen=True)
class HybridHit:
    chunk: Chunk
    score: float
    lexical_rank: int | None
    dense_rank: int | None
    lexical_score: float | None
    dense_score: float | None


@dataclass(frozen=True)
class HybridResult:
    lexical: list[SearchHit]
    dense: list[SearchHit]
    fused: list[HybridHit]


def fuse_rankings(lexical: Sequence[SearchHit], dense: Sequence[SearchHit], *,
                  k: int = 5, rrf_constant: int = 60,
                  weights: tuple[float, float] = (1.0, 1.0)) -> list[HybridHit]:
    if type(k) is not int or k < 1 or type(rrf_constant) is not int or rrf_constant < 1:
        raise ValueError('Positive integer k and rrf_constant required')
    if (len(weights) != 2 or any(not math.isfinite(w) or w < 0 for w in weights)
            or not any(weights)):
        raise ValueError('Require two finite nonnegative weights, at least one positive')
    branches = []
    for ranking, weight in zip((lexical, dense), weights):
        mapping = {h.chunk.chunk_id: (rank, h) for rank, h in enumerate(ranking, 1)}
        if len(mapping) != len(ranking):
            raise ValueError('Duplicate chunk in ranking')
        branches.append(mapping if weight else {})
    left, right = branches
    hits = []
    for cid in left.keys() | right.keys():
        lr, lh = left.get(cid, (None, None))
        dr, dh = right.get(cid, (None, None))
        if lh is not None and dh is not None and lh.chunk != dh.chunk:
            raise ValueError('Conflicting chunk identity across rankings')
        score = sum(w / (rrf_constant + r) for w, r in zip(weights, (lr, dr)) if r is not None)
        chunk = (lh if lh is not None else dh).chunk
        hits.append(HybridHit(chunk, score, lr, dr,
                              lh.score if lh is not None else None,
                              dh.score if dh is not None else None))
    return sorted(hits, key=lambda h: (-h.score, h.chunk.chunk_id))[:k]
