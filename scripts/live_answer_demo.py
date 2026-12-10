"""Real local RAG smoke test; synthetic demo tenant only, no external API."""
import argparse
from dataclasses import asdict
from datetime import date
import json
import os
from atlasdesk.advanced import MiniLMReranker, retrieve
from atlasdesk.answer import answer_context, generate_answer
from atlasdesk.context import serialized_bytes
from atlasdesk.dense import MiniLMEmbedder
from atlasdesk.ollama import OllamaGenerator
from atlasdesk.postgres import PostgresIndex
from atlasdesk.verification import OllamaVerifier, generate_verified_answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('question')
    parser.add_argument('--rerank', action='store_true')
    parser.add_argument('--verify', action='store_true', help='Experimental semantic gate')
    parser.add_argument('--source-only', action='store_true', help='Resolve whole-chunk quotations on server')
    args = parser.parse_args()
    tenant = 'hybrid_demo_a'
    hits = retrieve(PostgresIndex(os.environ['ATLASDESK_DSN']), args.question,
                    tenant_id=tenant, as_of=date(2026, 12, 1),
                    embedder=MiniLMEmbedder(), strategy='hybrid', candidate_k=20, k=5,
                    scorer=MiniLMReranker() if args.rerank else None)
    ctx = answer_context(args.question, hits, tenant_id=tenant,
                         input_budget=2500, count_messages=serialized_bytes, short_ids=True, source_only=args.source_only)
    generator = OllamaGenerator()
    verifier = OllamaVerifier() if args.verify else None
    answer = (generate_verified_answer(ctx, generator, verifier) if verifier is not None
              else generate_answer(ctx, generator))
    print('LIVE LOCAL GENERATION — citations checked; ' +
          ('experimental semantic gate enabled' if args.verify else 'semantic support NOT checked'))
    print('Question:', args.question)
    print('Included:', [c.source.document_id for c in ctx.included])
    print('Omitted:', len(ctx.omitted_ids), '| Input bytes:', ctx.input_size)
    print('Answer:', answer.text)
    print('Result:', json.dumps(asdict(answer), ensure_ascii=False))
    print('Usage:', json.dumps(asdict(generator.last_usage)) if generator.last_usage else 'unavailable')
    if verifier is not None:
        print('Verifier usage:', json.dumps(asdict(verifier.last_usage)) if verifier.last_usage else 'not called or unavailable')
    if answer.reason in ('generator_error', 'invalid_response', 'verifier_error'):
        raise SystemExit(2)


if __name__ == '__main__':
    main()
