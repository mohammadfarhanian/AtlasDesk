"""Inspect an actual retrieved prompt using a learning-only byte budget."""
import argparse
from datetime import date
import json
import os
from atlasdesk.advanced import MiniLMReranker, retrieve
from atlasdesk.context import build_context, serialized_bytes
from atlasdesk.dense import MiniLMEmbedder
from atlasdesk.postgres import PostgresIndex


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('question')
    parser.add_argument('--budget', type=int, default=1200, help='Serialized UTF-8 bytes, not tokens')
    parser.add_argument('--rerank', action='store_true')
    args = parser.parse_args()
    tenant = 'hybrid_demo_a'
    hits = retrieve(PostgresIndex(os.environ['ATLASDESK_DSN']), args.question,
                    tenant_id=tenant, as_of=date(2026, 12, 1),
                    embedder=MiniLMEmbedder(), strategy='hybrid', candidate_k=20, k=5,
                    scorer=MiniLMReranker() if args.rerank else None)
    context = build_context(args.question, hits, tenant_id=tenant,
                            input_budget=args.budget, count_messages=serialized_bytes)
    print('OFFLINE PROMPT INSPECTION — no LLM call')
    print(f'Bytes used: {context.input_size}/{context.input_budget} (not model tokens)')
    print(f'Retrieved: {len(hits)} | Included: {len(context.included)} | Omitted: {len(context.omitted_ids)}')
    print('Included:', [c.source.document_id for c in context.included])
    print('Omitted:', [h.chunk.source.document_id for h in hits if h.chunk.chunk_id in context.omitted_ids])
    print(json.dumps(context.messages, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
