"""Paired live development pilot; manual factual review, not a held-out benchmark."""
import argparse
from dataclasses import asdict
from datetime import date, datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

from atlasdesk.advanced import MiniLMReranker, retrieve
from atlasdesk.answer import answer_context, generate_answer, validate_answer, InvalidAnswer
from atlasdesk.context import serialized_bytes
from atlasdesk.dense import MiniLMEmbedder
from atlasdesk.ollama import OllamaGenerator
from atlasdesk.postgres import PostgresIndex
from atlasdesk.verification import OllamaVerifier, verify_answer
from evaluate import load_inputs, prepare, verify_inventory, EVAL


def paired(context, generator, verifier):
    start = perf_counter()
    baseline = generate_answer(context, generator)
    generation_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    gated = verify_answer(context, baseline, verifier)
    verification_ms = (perf_counter() - start) * 1000 if baseline.status == 'answered' else 0.0
    raw = getattr(generator, 'last_raw', None)
    error = None
    if raw is not None and baseline.reason == 'invalid_response':
        try:
            validate_answer(raw, context)
        except InvalidAnswer as exc:
            error = str(exc)
    return {
        'raw_generation': raw, 'generation_validation_error': error,
        'baseline': asdict(baseline), 'verified': asdict(gated),
        'generation_usage': asdict(generator.last_usage) if generator.last_usage else None,
        'verification_usage': asdict(verifier.last_usage) if verifier.last_usage else None,
        'generation_ms': generation_ms, 'verification_ms': verification_ms,
        'verifier_attempted': baseline.status == 'answered',
    }


def applicable(entries, q):
    latest = {}
    for d, c in entries:
        if d['tenant_id'] == q['tenant_id'] and d['effective_from'] <= q['as_of']:
            old = latest.get(d['document_id'])
            if old is None or old[0] < d['effective_from']:
                latest[d['document_id']] = (d['effective_from'], c)
    return {c.chunk_id: c for _, c in latest.values()}


def record_case(q, entries, hits, generator, verifier, *, short_ids=False, source_only=False):
    allowed = applicable(entries, q)
    for h in hits:
        if allowed.get(h.chunk.chunk_id) != h.chunk:
            raise RuntimeError('Ineligible passage or source mismatch')
    context = answer_context(q['question'], hits, tenant_id=q['tenant_id'],
                             input_budget=2500, count_messages=serialized_bytes, short_ids=short_ids, source_only=source_only)
    # The only data passed to inference are the question and retrieved context.
    result = paired(context, generator, verifier)
    gold_refs = {(r['document_id'], r['version'], r['page_number']) for r in q['relevant']}
    gold = [c for c in allowed.values() if (c.source.document_id, c.source.version,
                                           c.source.page_number) in gold_refs]
    if len(gold) != len(gold_refs):
        raise ValueError('Missing eligible gold evidence')
    included = {c.chunk_id for c in context.included}
    return dict(question_id=q['id'], question=q['question'], category=q['category'],
                as_of=q['as_of'], tenant_id=q['tenant_id'], answerable=q['answerable'],
                gold=[dict(chunk_id=c.chunk_id, document_id=c.source.document_id,
                           version=c.source.version, text=c.text) for c in gold],
                all_gold_in_context=all(c.chunk_id in included for c in gold) if gold else None,
                included=[dict(chunk_id=c.chunk_id, document_id=c.source.document_id,
                               version=c.source.version, text=c.text) for c in context.included],
                omitted_ids=list(context.omitted_ids), input_bytes=context.input_size,
                source_map={ref: c.chunk_id for ref, c in context.source_map.items()}, **result)


def summarize(rows):
    summary = {}
    for method in ('baseline', 'verified'):
        subset = [r for r in rows if r['answerable']]
        unknown = [r for r in rows if not r['answerable']]
        summary[method] = {
            'answerable_count': len(subset),
            'answerable_answered': sum(r[method]['status'] == 'answered' for r in subset),
            'unanswerable_count': len(unknown),
            'unanswerable_answered': sum(r[method]['status'] == 'answered' for r in unknown),
            'operational_failures': sum(r[method]['reason'] in ('generator_error', 'invalid_response', 'verifier_error') for r in rows),
        }
    called = [r['verification_ms'] for r in rows if r['verifier_attempted']]
    summary['verifier_attempts'] = len(called)
    summary['median_verification_ms_attempted'] = median(called) if called else None
    summary['answerable_all_gold_in_context'] = sum(r['all_gold_in_context'] is True for r in rows)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-only', action='store_true', help='Resolve whole-chunk quotations on server')
    args = parser.parse_args()
    docs, questions, split = load_inputs()
    entries = prepare(docs)
    dsn = os.environ['ATLASDESK_DSN']
    store = PostgresIndex(dsn)
    embedder, scorer = MiniLMEmbedder(), MiniLMReranker()
    fingerprint = verify_inventory(dsn, entries, embedder.spec)
    rows = []
    for q in questions:
        start = perf_counter()
        hits = retrieve(store, q['question'], tenant_id=q['tenant_id'],
                        as_of=date.fromisoformat(q['as_of']), embedder=embedder,
                        strategy='hybrid', candidate_k=20, k=5, scorer=scorer)
        retrieval_ms = (perf_counter() - start) * 1000
        row = record_case(q, entries, hits, OllamaGenerator(), OllamaVerifier(), short_ids=True, source_only=args.source_only)
        row['retrieval_ms'] = retrieval_ms
        rows.append(row)
        print(q['id'], '| baseline:', row['baseline']['status'], '| verified:',
              row['verified']['status'], row['verified']['reason'] or '', flush=True)
    if verify_inventory(dsn, entries, embedder.spec) != fingerprint:
        raise RuntimeError('Pilot inventory changed during evaluation')
    report = dict(protocol='paired development pilot; human factual review required',
                  created_at=datetime.now(timezone.utc).isoformat(),
                  input_hashes=split['sha256'],
                  split_sha256=sha256((EVAL/'pilot_split.json').read_bytes()).hexdigest(),
                  database_fingerprint=fingerprint, embedding_model=vars(embedder.spec),
                  reranker={'name': scorer.name, 'revision': scorer.revision},
                  generator_model_tag='qwen3:4b',
                  config=dict(strategy='hybrid', candidate_k=20, k=5, input_bytes=2500, citation_mode='source_only_enum' if args.source_only else 'short_ids_enum'),
                  summary=summarize(rows), rows=rows)
    out = EVAL / ('pilot_answer_source_only_results.json' if args.source_only else 'pilot_answer_alias_results.json')
    tmp = out.with_suffix('.tmp')
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n')
    tmp.replace(out)
    print(json.dumps(report['summary'], indent=2))
    print('Report:', out, '\nStatus counts are not factual accuracy; review the claims against gold and cited evidence.')


if __name__ == '__main__':
    main()
