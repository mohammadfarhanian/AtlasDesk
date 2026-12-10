"""Run real MiniLM on the PDF generated in the earlier lesson."""
import argparse
from pathlib import Path

from atlasdesk.documents import parse_pdf, chunk_pages
from atlasdesk.dense import DenseIndex, MiniLMEmbedder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('pdf', type=Path)
    args = parser.parse_args()
    pages = parse_pdf(args.pdf, tenant_id='northstar_a', document_id='warranty_001', version=3)
    # Short fictional pages; retain complete sentences here.
    chunks = chunk_pages(pages, chunk_size=400, overlap=60)
    embedder = MiniLMEmbedder()
    index = DenseIndex.build(chunks, tenant_id='northstar_a', embedder=embedder)
    print('Model:', index.spec)
    print('Indexed chunks:', len(index.chunks))
    for query in ['Is my device insured against liquid damage?', 'How long are manufacturing defects covered?']:
        print('\nQuestion:', query)
        for hit in index.search(query, embedder=embedder, k=2):
            c = hit.chunk
            print(f'{hit.score:.4f} | page {c.source.page_number} | {c.text}')
            assert c.source.text[c.start:c.end] == c.text
    try:
        embedder.encode(['water ' * 500])
    except ValueError as exc:
        print('\nOversized input rejected:', exc)
    else:
        raise AssertionError('Expected oversized input to be rejected')


if __name__ == '__main__':
    main()
