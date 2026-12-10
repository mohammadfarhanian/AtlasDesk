"""Exact cosine search over one trusted tenant's in-memory chunks."""

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np

from atlasdesk.documents import Chunk


@dataclass(frozen=True)
class ModelSpec:
    name: str
    revision: str
    dimensions: int


class Embedder(Protocol):
    spec: ModelSpec

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


class MiniLMEmbedder:
    spec = ModelSpec('sentence-transformers/all-MiniLM-L6-v2',
                     '1110a243fdf4706b3f48f1d95db1a4f5529b4d41', 384)

    def __init__(self):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(
            self.spec.name, revision=self.spec.revision, device='cpu',
            local_files_only=True, trust_remote_code=False,
            model_kwargs={'use_safetensors': True},
        )
        if self._model.get_sentence_embedding_dimension() != self.spec.dimensions:
            raise ValueError('Unexpected embedding model dimension')

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        # Count special tokens too. Never silently truncate evidence.
        for text in texts:
            if not text.strip():
                raise ValueError('Empty embedding input')
            ids = self._model.tokenizer(text, add_special_tokens=True,
                                        truncation=False)['input_ids']
            if len(ids) > self._model.max_seq_length:
                raise ValueError(f'Input has {len(ids)} tokens; limit is '
                                 f'{self._model.max_seq_length}. Split before indexing.')
        return self._model.encode(list(texts), normalize_embeddings=True,
                                  convert_to_numpy=True, show_progress_bar=False)


def _unit_rows(vectors: np.ndarray, count: int, dimensions: int) -> np.ndarray:
    rows = np.asarray(vectors, dtype=np.float64)
    if rows.shape != (count, dimensions) or not np.isfinite(rows).all():
        raise ValueError('Invalid embedding shape or non-finite value')
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError('Invalid embedding norm')
    return rows / norms


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float


@dataclass(frozen=True)
class DenseIndex:
    tenant_id: str
    spec: ModelSpec
    chunks: tuple[Chunk, ...]
    _vectors: np.ndarray

    @classmethod
    def build(cls, chunks: Sequence[Chunk], *, tenant_id: str,
              embedder: Embedder) -> 'DenseIndex':
        if not tenant_id.strip() or embedder.spec.dimensions < 1:
            raise ValueError('Invalid tenant or dimensions')
        # Caller identity is trusted here. Real auth comes at the API boundary.
        permitted = tuple(c for c in chunks if c.source.tenant_id == tenant_id)
        if len({c.chunk_id for c in permitted}) != len(permitted):
            raise ValueError('Duplicate chunk IDs')
        if permitted:
            vectors = _unit_rows(embedder.encode([c.text for c in permitted]),
                                 len(permitted), embedder.spec.dimensions)
        else:
            vectors = np.empty((0, embedder.spec.dimensions))
        vectors.setflags(write=False)
        return cls(tenant_id, embedder.spec, permitted, vectors)

    def search(self, query: str, *, embedder: Embedder, k: int = 5) -> list[SearchHit]:
        if embedder.spec != self.spec:
            raise ValueError('Incompatible embedding model; rebuild index')
        if not query.strip() or type(k) is not int or k < 1:
            raise ValueError('Non-empty query and positive integer k required')
        if not self.chunks:
            return []
        query_vector = _unit_rows(embedder.encode([query]), 1, self.spec.dimensions)[0]
        scores = self._vectors @ query_vector
        # Deterministic ordering even when scores tie.
        indices = sorted(range(len(scores)), key=lambda i: (-scores[i], self.chunks[i].chunk_id))
        return [SearchHit(self.chunks[i], float(np.clip(scores[i], -1, 1))) for i in indices[:k]]
