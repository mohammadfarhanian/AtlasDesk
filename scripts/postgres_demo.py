"""Separate index/search commands; uses the existing local development database."""
import argparse
from datetime import date
import os
from pathlib import Path

from atlasdesk.dense import MiniLMEmbedder
from atlasdesk.documents import parse_pdf, chunk_pages
from atlasdesk.postgres import PostgresIndex


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['index', 'search'])
    parser.add_argument('value', help='PDF path or question')
    args = parser.parse_args()
    store = PostgresIndex(os.environ['ATLASDESK_DSN'])
    model = MiniLMEmbedder()
    if args.action == 'index':
        store.initialize(Path(__file__).resolve().parents[1] / 'sql/001_dense_store.sql')
        for tenant in ('northstar_a', 'northstar_b'):
            pages = parse_pdf(Path(args.value), tenant_id=tenant, document_id='warranty_001', version=3)
            count = store.index_revision(chunk_pages(pages), tenant_id=tenant,
                                         effective_from=date(2026, 1, 1), embedder=model)
            print(f'{tenant}: indexed {count} chunks')
    else:
        hits = store.search(args.value, tenant_id='northstar_a', as_of=date(2026, 11, 30), embedder=model)
        for hit in hits:
            c = hit.chunk
            assert c.source.tenant_id == 'northstar_a'
            assert c.source.text[c.start:c.end] == c.text
            print(f'{hit.score:.4f} | {c.source.tenant_id} | page {c.source.page_number} | {c.text}')
        assert hits, 'No indexed evidence; run index first'


if __name__ == '__main__':
    main()
