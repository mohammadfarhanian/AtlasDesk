"""Live RAG component evaluation; generated labels, manual review required."""
import argparse
from collections import Counter
from datetime import date, datetime, timezone
import json
import os
from statistics import median
from time import perf_counter
from tempfile import NamedTemporaryFile

import benchmark as b
from evaluate_answers import paired, summarize
from atlasdesk.advanced import RankedPassage, MiniLMReranker, retrieve
from atlasdesk.answer import answer_context
from atlasdesk.context import serialized_bytes
from atlasdesk.dense import MiniLMEmbedder
from atlasdesk.ollama import OllamaGenerator
from atlasdesk.postgres import PostgresIndex
from atlasdesk.verification import OllamaVerifier


def record(q, docs, entries, hits, generator, verifier):
    latest = b.eligible(docs, q)
    allowed = {c.chunk_id: c for d, cs in entries if d['tenant_id'] == q['tenant_id']
               and latest.get(d['document_id']) == d for c in cs}
    if len(hits) > 5 or any(allowed.get(h.chunk.chunk_id) != h.chunk for h in hits):
        raise RuntimeError('Ineligible passage or source mismatch')
    by_ref = {(c.source.document_id,c.source.version,c.source.page_number):c for c in allowed.values()}
    gold = [by_ref[(r['document_id'],r['version'],r['page_number'])] for r in q['relevant']]
    context = answer_context(q['question'], hits, tenant_id=q['tenant_id'], input_budget=2500,
                             count_messages=serialized_bytes, short_ids=True, source_only=True)
    result = paired(context, generator, verifier)
    def source(c):
        return dict(chunk_id=c.chunk_id, tenant_id=c.source.tenant_id, document_id=c.source.document_id,
                    version=c.source.version, page_number=c.source.page_number, text=c.text)
    included = {c.chunk_id for c in context.included}
    # Gold labels only appear in the report, never in the inference request.
    return dict(question_id=q['id'], question=q['question'], category=q['category'],
                tenant_id=q['tenant_id'], as_of=q['as_of'], answerable=q['answerable'],
                expected_facts=q['expected_facts'], expected_behavior=q['expected_behavior'],
                gold=[source(c) for c in gold], retrieved=[source(h.chunk) for h in hits],
                included=[source(c) for c in context.included], omitted_ids=list(context.omitted_ids),
                all_gold_in_context=all(c.chunk_id in included for c in gold) if gold else None,
                source_map={key:c.chunk_id for key,c in context.source_map.items()},
                input_bytes=context.input_size, raw_verification=getattr(verifier,'last_raw',None),
                review_status='unreviewed', **result)


def status_summary(rows):
    summary = summarize(rows)
    for key in ('baseline','verified'):
        summary[key]['reasons'] = dict(Counter(r[key]['reason'] or 'answered' for r in rows))
        summary[key]['expected_abstention_count'] = sum(not r['answerable'] and r[key]['status']=='abstained'
            and r[key]['reason'] not in ('generator_error','invalid_response','verifier_error') for r in rows)
    summary['median_retrieval_ms'] = median(r['retrieval_ms'] for r in rows)
    summary['median_generation_ms'] = median(r['generation_ms'] for r in rows)
    summary['median_pipeline_ms'] = median(r['retrieval_ms']+r['generation_ms']+r['verification_ms'] for r in rows)
    return summary


def evaluation_plan(qs, split, strategy, eval_dir):
    """Reserved protocol is fixed to the current application's RAG configuration."""
    if split not in ('dev', 'reserved') or strategy not in ('dense', 'hybrid_rerank'):
        raise ValueError('Unknown evaluation configuration')
    if split == 'reserved' and strategy != 'hybrid_rerank':
        raise ValueError('Reserved protocol requires hybrid_rerank')
    questions = [q for q in qs if q['split'] == split]
    if len(questions) != 96 or len({q['id'] for q in questions}) != 96:
        raise ValueError('Expected exactly 96 unique questions in the selected split')
    output = eval_dir / f'{split}_answers_{strategy}.json'
    if split == 'reserved' and output.exists():
        raise FileExistsError('Reserved report already exists; preserve the first evaluation')
    return questions, output


def code_hashes():
    paths = [*(b.ROOT/'src/atlasdesk').glob('*.py'), b.ROOT/'scripts/benchmark_answers.py',
             b.ROOT/'scripts/benchmark.py', b.ROOT/'scripts/evaluate_answers.py']
    return {str(p.relative_to(b.ROOT)): b.digest(p) for p in sorted(paths)}


def publish_report(report, output, *, preserve):
    # Use a unique temporary file on the same filesystem for atomic publication.
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=output.parent,
                            prefix=output.name+'.', suffix='.tmp', delete=False) as handle:
        tmp = type(output)(handle.name)
        try:
            json.dump(report, handle, indent=2, ensure_ascii=False)
            handle.write('\n')
            handle.close()
            if preserve:
                os.link(tmp, output)  # fails if a completed report already exists
            else:
                tmp.replace(output)
        finally:
            tmp.unlink(missing_ok=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strategy', choices=['dense','hybrid_rerank'], default='dense')
    parser.add_argument('--split', choices=['dev','reserved'], default='dev')
    args=parser.parse_args()
    docs,qs,manifest=b.load()
    selected,output=evaluation_plan(qs,args.split,args.strategy,b.EVAL)
    entries=b.prepare(docs,b.ROOT/'data/synthetic/benchmark_v1')
    dsn=os.environ['ATLASDESK_DSN']; store=PostgresIndex(dsn); embedder=MiniLMEmbedder()
    scorer=MiniLMReranker() if args.strategy=='hybrid_rerank' else None
    before=b.inventory(dsn,entries,embedder.spec)
    frozen_code=code_hashes()
    rows=[]
    for q in selected:
        start=perf_counter()
        params=dict(tenant_id=q['tenant_id'],as_of=date.fromisoformat(q['as_of']),embedder=embedder,k=5)
        if scorer is None:
            hits=[RankedPassage(h.chunk,i,h.score) for i,h in enumerate(store.search(q['question'],**params),1)]
        else:
            hits=retrieve(store,q['question'],**params,strategy='hybrid',candidate_k=20,scorer=scorer)
        elapsed=(perf_counter()-start)*1000
        row=record(q,docs,entries,hits,OllamaGenerator(),OllamaVerifier())
        row['retrieval_ms']=elapsed; rows.append(row)
        print(q['id'], '| baseline:',row['baseline']['status'], '| verified:',row['verified']['status'],row['verified']['reason'] or '',flush=True)
    if b.inventory(dsn,entries,embedder.spec)!=before: raise RuntimeError('Inventory changed during evaluation')
    if code_hashes()!=frozen_code: raise RuntimeError('Code changed during evaluation')
    report=dict(protocol=f'generated-label {args.split} RAG component evaluation; factual review required',
        split=args.split,
        code_sha256=frozen_code,
        created_at=datetime.now(timezone.utc).isoformat(),manifest_sha256=b.digest(b.EVAL/'manifest.json'),
        input_hashes=manifest['sha256'],database_fingerprint=before,embedding_model=vars(embedder.spec),
        reranker=dict(name=scorer.name,revision=scorer.revision) if scorer else None,
        generator_model_tag='qwen3:4b',verifier_model_tag='qwen3:4b',
        config=dict(strategy=args.strategy,k=5,candidate_k=20 if scorer else 5,input_bytes=2500,citation_mode='source_only_enum'),
        question_count=len(rows),summary=status_summary(rows),
        by_category={cat:status_summary([r for r in rows if r['category']==cat]) for cat in sorted({r['category'] for r in rows})},rows=rows)
    publish_report(report,output,preserve=args.split=='reserved')
    print(json.dumps(report['summary'],indent=2)); print('Report:',output)
    print('Status counts are not accuracy. Review expected facts, claims, relevance, completeness and cited evidence.')

if __name__=='__main__': main()
