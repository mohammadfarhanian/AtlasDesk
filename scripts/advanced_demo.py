"""Run advanced retrieval on existing synthetic hybrid demo data; no writes."""
import argparse
from datetime import date
import os
from time import perf_counter
from atlasdesk.advanced import MiniLMReranker, adaptive_weights, retrieve
from atlasdesk.dense import MiniLMEmbedder
from atlasdesk.postgres import PostgresIndex


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('query')
    p.add_argument('--strategy', choices=['dense','hybrid','adaptive'],default='adaptive')
    p.add_argument('--rerank',action='store_true')
    p.add_argument('--as-of',type=date.fromisoformat,default=date(2026,12,1))
    args=p.parse_args()
    store=PostgresIndex(os.environ['ATLASDESK_DSN'])
    embedder=MiniLMEmbedder()
    scorer=MiniLMReranker() if args.rerank else None
    if scorer: scorer.score([('warmup','warmup')])
    start=perf_counter()
    hits=retrieve(store,args.query,tenant_id='hybrid_demo_a',as_of=args.as_of,
                  embedder=embedder,strategy=args.strategy,scorer=scorer,candidate_k=20,k=5)
    ms=(perf_counter()-start)*1000
    print(f'Strategy: {args.strategy} | rerank={args.rerank} | as_of={args.as_of}')
    if args.strategy=='adaptive': print('BM25 / dense weights:',adaptive_weights(args.query))
    for i,h in enumerate(hits,1):
        c=h.chunk
        assert c.source.tenant_id=='hybrid_demo_a' and c.text==c.source.text[c.start:c.end]
        score='-' if h.rerank_score is None else f'{h.rerank_score:.4f}'
        print(f'{i}. initial_rank={h.initial_rank} initial_score={h.initial_score:.5f} rerank={score} | {c.source.document_id} v{c.source.version} | {c.text}')
    if not hits: print('No candidates')
    print(f'Retrieval elapsed (models loaded): {ms:.2f} ms')

if __name__=='__main__': main()
