"""Persistent exact dense retrieval for trusted local callers, not API auth."""
from datetime import date
from pathlib import Path
from typing import Sequence

from atlasdesk.dense import Embedder, SearchHit, _unit_rows
from atlasdesk.documents import Chunk, Page
from atlasdesk.hybrid import HybridResult, fuse_rankings, lexical_search

CURRENT = """
WITH current_revisions AS MATERIALIZED (
    SELECT DISTINCT ON (document_id) * FROM ad_revisions
    WHERE tenant_id = %s AND effective_from <= %s
    ORDER BY document_id, effective_from DESC
)
"""


AUTHORIZED = CURRENT + """
, authorized AS MATERIALIZED (
    SELECT c.*, r.checksum FROM ad_chunks c
    JOIN current_revisions r USING (tenant_id, document_id, version)
)
"""
SOURCE_COLUMNS = """chunk_id, tenant_id, document_id, version, filename, checksum,
                    page_number, page_text, char_start, char_end, content"""


def _row_chunk(row):
    return Chunk(row[0], Page(*row[1:8]), row[8], row[9], row[10])


def _connect(dsn):
    import psycopg
    return psycopg.connect(dsn)


def _register(conn):
    from pgvector.psycopg import register_vector
    register_vector(conn)


def _validate_revision(chunks: Sequence[Chunk], tenant_id: str):
    if not tenant_id.strip() or not chunks:
        raise ValueError('Non-empty tenant and revision chunks required')
    first = chunks[0].source
    identity = (tenant_id, first.document_id, first.version, first.checksum)
    if not first.document_id.strip() or not first.checksum or first.version < 1:
        raise ValueError('Invalid revision identity')
    seen = set()
    for c in chunks:
        p = c.source
        if (p.tenant_id, p.document_id, p.version, p.checksum) != identity:
            raise ValueError('Mixed revision or tenant')
        if c.chunk_id in seen:
            raise ValueError('Duplicate chunk ID')
        seen.add(c.chunk_id)
        if not (0 <= c.start < c.end <= len(p.text)) or c.text != p.text[c.start:c.end]:
            raise ValueError('Invalid source span')
    return first


class PostgresIndex:
    def __init__(self, dsn: str):
        self.dsn = dsn

    def initialize(self, schema: Path):
        with _connect(self.dsn) as conn:
            conn.execute(schema.read_text())

    def index_revision(self, chunks: Sequence[Chunk], *, tenant_id: str,
                       effective_from: date, embedder: Embedder) -> int:
        """Atomically replace chunks for a single immutable source revision."""
        first = _validate_revision(chunks, tenant_id)
        if type(effective_from) is not date or embedder.spec.dimensions != 384:
            raise ValueError('Date and 384-dimensional model required')
        vectors = _unit_rows(embedder.encode([c.text for c in chunks]), len(chunks), 384).astype('float32')
        key = (tenant_id, first.document_id, first.version)
        with _connect(self.dsn) as conn:
            _register(conn)
            row = conn.execute('''
                INSERT INTO ad_revisions (tenant_id, document_id, version, checksum,
                    effective_from, model_name, model_revision)
                VALUES (%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT (tenant_id, document_id, version) DO UPDATE SET
                    model_name = EXCLUDED.model_name, model_revision = EXCLUDED.model_revision
                WHERE ad_revisions.checksum = EXCLUDED.checksum
                  AND ad_revisions.effective_from = EXCLUDED.effective_from
                RETURNING version
            ''', (*key, first.checksum, effective_from, embedder.spec.name, embedder.spec.revision)).fetchone()
            if row is None:
                raise ValueError('Revision checksum or effective date changed; use a new version')
            conn.execute('DELETE FROM ad_chunks WHERE tenant_id=%s AND document_id=%s AND version=%s', key)
            with conn.cursor() as cur:
                cur.executemany('''
                    INSERT INTO ad_chunks (chunk_id, tenant_id, document_id, version,
                        filename, page_number, page_text, char_start, char_end, content, embedding)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                ''', [(c.chunk_id, *key, c.source.filename, c.source.page_number,
                       c.source.text, c.start, c.end, c.text, v) for c, v in zip(chunks, vectors, strict=True)])
        return len(chunks)

    def get_source(self, chunk_id: str, *, tenant_id: str, as_of: date) -> Chunk | None:
        """Fetch only an eligible chunk; never look up an unauthorized ID first."""
        if not isinstance(chunk_id, str) or not chunk_id.strip() or not tenant_id.strip() or type(as_of) is not date:
            raise ValueError('Non-empty source ID, tenant and date required')
        with _connect(self.dsn) as conn:
            row = conn.execute(AUTHORIZED + f'SELECT {SOURCE_COLUMNS} FROM authorized WHERE chunk_id = %s',
                               (tenant_id, as_of, chunk_id)).fetchone()
        return _row_chunk(row) if row is not None else None

    def search(self, query: str, *, tenant_id: str, as_of: date,
               embedder: Embedder, k: int = 5) -> list[SearchHit]:
        dense, _ = self._search_snapshot(query, tenant_id=tenant_id, as_of=as_of,
                                         embedder=embedder, k=k, include_lexical=False)
        return dense

    def search_hybrid(self, query: str, *, tenant_id: str, as_of: date,
                      embedder: Embedder, k: int = 5, candidate_k: int = 20,
                      rrf_constant: int = 60) -> HybridResult:
        """Both branches see the same eligible revision snapshot; local trusted caller only."""
        if (type(k) is not int or k < 1 or type(candidate_k) is not int or candidate_k < k
                or type(rrf_constant) is not int or rrf_constant < 1):
            raise ValueError('Require positive k, candidate_k >= k, positive rrf_constant')
        dense, chunks = self._search_snapshot(query, tenant_id=tenant_id, as_of=as_of,
                                              embedder=embedder, k=candidate_k, include_lexical=True)
        lexical = lexical_search(query, chunks, k=candidate_k)
        return HybridResult(lexical, dense, fuse_rankings(lexical, dense, k=k,
                                                        rrf_constant=rrf_constant))

    def _search_snapshot(self, query: str, *, tenant_id: str, as_of: date,
                         embedder: Embedder, k: int, include_lexical: bool):
        if not query.strip() or not tenant_id.strip() or type(k) is not int or k < 1:
            raise ValueError('Non-empty query and tenant, positive integer k required')
        if type(as_of) is not date or embedder.spec.dimensions != 384:
            raise ValueError('Date and 384-dimensional model required')
        with _connect(self.dsn) as conn:
            conn.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY')
            _register(conn)
            specs = conn.execute(CURRENT + 'SELECT DISTINCT model_name, model_revision FROM current_revisions', (tenant_id, as_of)).fetchall()
            if not specs:
                return [], []
            if any(s != (embedder.spec.name, embedder.spec.revision) for s in specs):
                raise ValueError('Incompatible current embedding model; rebuild index')
            vector = _unit_rows(embedder.encode([query]), 1, 384)[0].astype('float32')
            rows = conn.execute(AUTHORIZED + f'''SELECT {SOURCE_COLUMNS},
                       1 - (embedding <=> %s) AS similarity
                FROM authorized ORDER BY similarity DESC, chunk_id LIMIT %s
            ''', (tenant_id, as_of, vector, k)).fetchall()
            chunks = []
            if include_lexical:
                # No dense LIMIT here: the lexical branch can recover missed candidates.
                lexical_rows = conn.execute(AUTHORIZED + f'SELECT {SOURCE_COLUMNS} FROM authorized ORDER BY chunk_id',
                                            (tenant_id, as_of)).fetchall()
                chunks = [_row_chunk(row) for row in lexical_rows]
        return [SearchHit(_row_chunk(r), float(r[11])) for r in rows], chunks
