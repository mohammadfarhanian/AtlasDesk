"""Frozen synthetic RAG benchmark v1. Validate, seed or run retrieval development split."""
import argparse
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter
import textwrap

from atlasdesk.documents import parse_pdf, chunk_pages
from atlasdesk.evaluation import metrics, aggregate, validate_split
from atlasdesk.advanced import MiniLMReranker, select_candidates, rerank
from atlasdesk.dense import MiniLMEmbedder
from atlasdesk.postgres import PostgresIndex

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / 'evaluations/benchmark_v1'
TENANTS = ('bench_v1_a', 'bench_v1_b')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def eligible(docs, q):
    latest = {}
    for d in docs:
        if d['tenant_id'] == q['tenant_id'] and d['effective_from'] <= q['as_of']:
            old = latest.get(d['document_id'])
            if old is None or old['effective_from'] < d['effective_from']:
                latest[d['document_id']] = d
    return latest


def validate(docs, qs, manifest):
    validate_split(qs, manifest)
    keys = [(d['tenant_id'], d['document_id'], d['version']) for d in docs]
    dates = [(d['tenant_id'], d['document_id'], d['effective_from']) for d in docs]
    if len(set(keys)) != len(keys) or len(set(dates)) != len(dates):
        raise ValueError('Duplicate document revision or effective date')
    if set(d['tenant_id'] for d in docs) != set(TENANTS):
        raise ValueError('Unexpected benchmark tenant')
    for d in docs:
        date.fromisoformat(d['effective_from'])
        if not d['pages'] or any(not p.strip() or len(p) > 400 for p in d['pages']):
            raise ValueError('Expected nonempty one-chunk pages')
    if not 40 <= len(docs) <= 80 or not 160 <= len(qs) <= 250:
        raise ValueError('Benchmark size out of agreed range')
    for q in qs:
        date.fromisoformat(q['as_of'])
        part = 'dev' if q['group'] in manifest['dev_groups'] else 'reserved'
        if q['split'] != part or q['tenant_id'] not in TENANTS:
            raise ValueError('Invalid question scope')
        if q['review_status'] != 'unreviewed':
            raise ValueError('Frozen generated labels must not imply human review')
        if bool(q['expected_facts']) != q['answerable']:
            raise ValueError('Missing expected facts')
        allowed = eligible(docs, q)
        seen = set()
        for ref in q['relevant']:
            key = (ref['document_id'], ref['version'], ref['page_number'])
            d = allowed.get(ref['document_id'])
            if (key in seen or d is None or d['version'] != ref['version']
                    or not 1 <= ref['page_number'] <= len(d['pages'])):
                raise ValueError('Invalid or ineligible gold source')
            seen.add(key)
        if q['category'] == 'multi_document' and len(seen) < 2:
            raise ValueError('Multi-document evidence required')
        for fact, ref in zip(q['expected_facts'], q['relevant'], strict=True):
            if fact.casefold() not in allowed[ref['document_id']]['pages'][ref['page_number']-1].casefold():
                raise ValueError('Expected fact absent from referenced page')
    return Counter(q['category'] for q in qs)


def load():
    manifest = json.loads((EVAL/'manifest.json').read_text())
    for name in ('corpus.json','questions.json'):
        if digest(EVAL/name) != manifest['sha256'][name]:
            raise ValueError('Frozen input changed: '+name)
    docs = json.loads((EVAL/'corpus.json').read_text())
    qs = json.loads((EVAL/'questions.json').read_text())
    validate(docs, qs, manifest)
    return docs, qs, manifest


def prepare(docs, folder):
    from reportlab.pdfgen import canvas
    folder.mkdir(parents=True, exist_ok=True)
    entries = []
    for d in docs:
        path = folder / f"{d['tenant_id']}_{d['document_id']}_v{d['version']}.pdf"
        pdf = canvas.Canvas(str(path), invariant=1)
        for page in d['pages']:
            for i, line in enumerate(textwrap.wrap(page, 80)):
                pdf.drawString(72, 750-16*i, line)
            pdf.showPage()
        pdf.save()
        pages = parse_pdf(path, tenant_id=d['tenant_id'], document_id=d['document_id'], version=d['version'])
        if [p.text for p in pages] != d['pages']:
            raise ValueError('PDF text differs from frozen corpus')
        chunks = chunk_pages(pages, chunk_size=400, overlap=60)
        if len(chunks) != len(pages):
            raise ValueError('Expected one chunk per page')
        entries.append((d, chunks))
    return entries


def inventory(dsn, entries, spec):
    import psycopg
    expected = {(c.chunk_id,c.source.tenant_id,c.source.document_id,c.source.version,c.source.checksum,
                 c.source.filename,c.source.page_number,c.source.text,c.start,c.end,c.text,
                 d['effective_from'],spec.name,spec.revision) for d,cs in entries for c in cs}
    revisions = {(d['tenant_id'],d['document_id'],d['version']) for d,_ in entries}
    with psycopg.connect(dsn) as conn:
        conn.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY')
        rows = conn.execute('''SELECT c.chunk_id,c.tenant_id,c.document_id,c.version,r.checksum,
          c.filename,c.page_number,c.page_text,c.char_start,c.char_end,c.content,r.effective_from::text,
          r.model_name,r.model_revision,c.embedding::text
          FROM ad_chunks c JOIN ad_revisions r USING (tenant_id,document_id,version)
          WHERE c.tenant_id = ANY(%s) ORDER BY c.chunk_id''',(list(TENANTS),)).fetchall()
        actual = conn.execute('SELECT tenant_id,document_id,version FROM ad_revisions WHERE tenant_id = ANY(%s)',(list(TENANTS),)).fetchall()
    if {r[:-1] for r in rows} != expected or set(actual) != revisions:
        raise ValueError('Benchmark database differs from manifest; inspect namespace, do not delete existing data')
    return sha256(json.dumps(rows,ensure_ascii=False).encode()).hexdigest()


def evaluate_case(q, docs, entries, store, model, scorer):
    allowed = eligible(docs,q)
    chunks = {c.chunk_id:c for d,cs in entries if d['tenant_id']==q['tenant_id'] and
              allowed.get(d['document_id']) == d for c in cs}
    by_ref = {(c.source.document_id,c.source.version,c.source.page_number):c.chunk_id for c in chunks.values()}
    gold = {by_ref[(r['document_id'],r['version'],r['page_number'])] for r in q['relevant']}
    start = perf_counter()
    result = store.search_hybrid(q['question'],tenant_id=q['tenant_id'],as_of=date.fromisoformat(q['as_of']),embedder=model,k=20,candidate_k=20)
    search_ms = (perf_counter()-start)*1000
    candidates = select_candidates(q['question'],result,strategy='hybrid',k=20)
    start = perf_counter()
    ranked = rerank(q['question'],candidates,scorer,k=10)
    rerank_ms = (perf_counter()-start)*1000
    methods = [('bm25',result.lexical),('dense',result.dense),('hybrid',candidates),('hybrid_rerank',ranked)]
    rows=[]
    for name,hits in methods:
        if any(chunks.get(h.chunk.chunk_id)!=h.chunk for h in hits):
            raise RuntimeError('Ineligible evidence returned for '+q['id'])
        ids = [h.chunk.chunk_id for h in hits[:10]]
        rows.append(dict(question_id=q['id'],question=q['question'],category=q['category'],tenant_id=q['tenant_id'],
                         answerable=q['answerable'],gold=sorted(gold),method=name,
                         retrieved=[dict(chunk_id=h.chunk.chunk_id,document_id=h.chunk.source.document_id,
                                         version=h.chunk.source.version,page_number=h.chunk.source.page_number) for h in hits[:10]],
                         metrics=metrics(ids,gold) if gold else None,all_gold_at_5=gold<=set(ids[:5]) if gold else None))
    return rows, {'question_id':q['id'],'combined_search_ms':search_ms,'rerank_ms':rerank_ms}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['validate','seed','dev'])
    args=parser.parse_args()
    docs,qs,manifest=load()
    entries=prepare(docs, ROOT/'data/synthetic/benchmark_v1')
    print(f'{len(docs)} revisions; {len(set((d["tenant_id"],d["document_id"]) for d in docs))} families; {sum(len(cs) for _,cs in entries)} chunks; {len(qs)} questions')
    print('Split:',dict(Counter(q['split'] for q in qs)))
    print('Categories:',dict(Counter(q['category'] for q in qs)))
    print('Independent human review: 0 cases. Generated labels only.')
    if args.action=='validate': return
    dsn=os.environ['ATLASDESK_DSN']; store=PostgresIndex(dsn); model=MiniLMEmbedder()
    if args.action=='seed':
        store.initialize(ROOT/'sql/001_dense_store.sql')
        for d,cs in entries:
            store.index_revision(cs,tenant_id=d['tenant_id'],effective_from=date.fromisoformat(d['effective_from']),embedder=model)
        print('Seeded benchmark namespace; fingerprint:',inventory(dsn,entries,model.spec)); return
    before=inventory(dsn,entries,model.spec); scorer=MiniLMReranker(); rows=[]; timings=[]
    for q in qs:
        if q['split']!='dev': continue
        result,timing=evaluate_case(q,docs,entries,store,model,scorer)
        rows.extend(result); timings.append(timing)
        print(q['id'],flush=True)
    if inventory(dsn,entries,model.spec)!=before: raise RuntimeError('Inventory changed during evaluation')
    summary=aggregate(rows)
    for s in summary:
        cases=[r for r in rows if r['method']==s['method'] and r['answerable'] and
               (s['dimension']=='all' or (r['category'] if s['dimension']=='category' else r['tenant_id'])==s['value'])]
        s['all_gold_at_5_rate']=sum(r['all_gold_at_5'] for r in cases)/len(cases) if cases else None
        if s['dimension']=='all': print(s)
    report=dict(protocol='generated-label development retrieval only; not human-reviewed final results',
                created_at=datetime.now(timezone.utc).isoformat(),manifest_sha256=digest(EVAL/'manifest.json'),
                input_hashes=manifest['sha256'],database_fingerprint=before,embedding_model=vars(model.spec),
                reranker=dict(name=scorer.name,revision=scorer.revision),config=dict(candidate_k=20,rrf_constant=60,recall_k=5,mrr_k=10),
                question_count=len(timings),summary=summary,timings=timings,rows=rows)
    output=EVAL/'dev_retrieval_results.json'; tmp=output.with_suffix('.tmp'); tmp.write_text(json.dumps(report,indent=2)+'\n'); tmp.replace(output)
    print('Median combined search ms:',median(t['combined_search_ms'] for t in timings))
    print('Median rerank ms:',median(t['rerank_ms'] for t in timings)); print('Report:',output)

if __name__=='__main__': main()
