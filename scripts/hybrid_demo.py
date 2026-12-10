"""Synthetic, versioned PDF demo; uses isolated tenant IDs in existing dev DB."""
import argparse
from datetime import date
import os
from pathlib import Path

from atlasdesk.dense import MiniLMEmbedder
from atlasdesk.documents import chunk_pages, parse_pdf
from atlasdesk.postgres import PostgresIndex

ROOT = Path(__file__).resolve().parents[1]
# Entirely fictional, controlled fixtures. No actual support/customer data.
FIXTURES = (
    ('hybrid_demo_a', 'e104', 1, '2026-01-01', 'Error E104 indicates a temperature sensor failure.'),
    ('hybrid_demo_a', 'e105', 1, '2026-01-01', 'Error E105 indicates a power supply failure.'),
    ('hybrid_demo_a', 'warranty', 1, '2026-01-01', 'Accidental liquid damage is covered.'),
    ('hybrid_demo_a', 'warranty', 2, '2026-06-01', 'Accidental liquid damage is excluded from warranty.'),
    ('hybrid_demo_a', 'zx4050', 1, '2026-01-01', 'Model ZX-4050 battery charging takes two hours.'),
    ('hybrid_demo_a', 'zx4060', 1, '2026-01-01', 'Model ZX-4060 battery charging takes four hours.'),
    ('hybrid_demo_b', 'e104', 1, '2026-01-01', 'Error E104 indicates a fictional connector failure.'),
)


def seed(store, model):
    from reportlab.pdfgen import canvas

    store.initialize(ROOT / 'sql/001_dense_store.sql')
    folder = ROOT / 'data/synthetic/hybrid_demo'
    folder.mkdir(parents=True, exist_ok=True)
    for tenant, doc, version, effective, text in FIXTURES:
        path = folder / f'{tenant}_{doc}_v{version}.pdf'
        pdf = canvas.Canvas(str(path), invariant=1)
        pdf.drawString(72, 750, text)
        pdf.save()
        pages = parse_pdf(path, tenant_id=tenant, document_id=doc, version=version)
        n = store.index_revision(chunk_pages(pages), tenant_id=tenant,
                                 effective_from=date.fromisoformat(effective), embedder=model)
        print(f'{tenant} | {doc} v{version} | {n} chunks')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['seed', 'search'])
    parser.add_argument('query', nargs='?')
    parser.add_argument('--tenant', default='hybrid_demo_a', choices=['hybrid_demo_a', 'hybrid_demo_b', 'northstar_a', 'northstar_b'])
    parser.add_argument('--as-of', type=date.fromisoformat, default=date(2026, 12, 1))
    parser.add_argument('--candidate-k', type=int, default=20)
    parser.add_argument('--top-k', type=int, default=3)
    args = parser.parse_args()
    if args.action == 'search' and not args.query:
        parser.error('search requires a question')
    store = PostgresIndex(os.environ['ATLASDESK_DSN'])
    model = MiniLMEmbedder()
    if args.action == 'seed':
        seed(store, model)
        return
    result = store.search_hybrid(args.query, tenant_id=args.tenant, as_of=args.as_of,
                                 embedder=model, k=args.top_k, candidate_k=args.candidate_k)
    print(f'Query: {args.query} | tenant: {args.tenant} | date: {args.as_of}')
    for name, hits in [('BM25 (delta=0)', result.lexical), ('Dense cosine', result.dense), ('RRF', result.fused)]:
        print(f'\n{name}:')
        if not hits:
            print('  No candidates')
        for rank, hit in enumerate(hits, 1):
            c = hit.chunk
            assert c.source.tenant_id == args.tenant
            assert c.text == c.source.text[c.start:c.end]
            trace = '' if name != 'RRF' else f' | ranks: BM25={hit.lexical_rank}, dense={hit.dense_rank}'
            print(f'  {rank}. {hit.score:.5f} | {c.source.document_id} v{c.source.version} | page {c.source.page_number} | {c.text}{trace}')


if __name__ == '__main__':
    main()
