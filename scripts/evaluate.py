"""L5.2 synthetic pilot: seed or evaluate development only, using real MiniLM + DB."""
import argparse
from datetime import date, datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import textwrap
import time

from atlasdesk.documents import parse_pdf, chunk_pages
from atlasdesk.dense import MiniLMEmbedder
from atlasdesk.postgres import PostgresIndex
from atlasdesk.evaluation import metrics, aggregate, validate_split

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / 'evaluations'
TENANTS = ('eval_pilot_a', 'eval_pilot_b')


def load_inputs():
    split = json.loads((EVAL / 'pilot_split.json').read_text())
    for name in ('pilot_corpus.json', 'pilot_questions.json'):
        if sha256((EVAL / name).read_bytes()).hexdigest() != split['sha256'][name]:
            raise ValueError(f'Frozen pilot input changed: {name}')
    docs = json.loads((EVAL / 'pilot_corpus.json').read_text())
    qs = json.loads((EVAL / 'pilot_questions.json').read_text())
    return docs, validate_split(qs, split), split


def prepare(docs):
    from reportlab.pdfgen import canvas
    folder = ROOT / 'data/synthetic/evaluation_pilot'
    folder.mkdir(parents=True, exist_ok=True)
    entries = []
    for d in docs:
        path = folder / f"{d['tenant_id']}_{d['document_id']}_v{d['version']}.pdf"
        pdf = canvas.Canvas(str(path), invariant=1)
        for i, line in enumerate(textwrap.wrap(d['text'], 80)):
            pdf.drawString(72, 750-16*i, line)
        pdf.save()
        pages = parse_pdf(path, tenant_id=d['tenant_id'], document_id=d['document_id'], version=d['version'])
        if len(pages) != 1 or pages[0].text != d['text']:
            raise ValueError('PDF text differs from corpus manifest')
        chunks = chunk_pages(pages, chunk_size=400, overlap=60)
        if len(chunks) != 1:
            raise ValueError('Pilot requires one chunk per document revision')
        entries.append((d, chunks[0]))
    return entries


def verify_inventory(dsn, entries, spec):
    import psycopg
    expected = {(c.chunk_id, c.source.tenant_id, c.source.document_id, c.source.version,
                 c.source.checksum, c.source.page_number, c.start, c.end, c.text, d['effective_from'],
                 spec.name, spec.revision) for d, c in entries}
    with psycopg.connect(dsn) as conn:
        rows = conn.execute('''SELECT c.chunk_id,c.tenant_id,c.document_id,c.version,r.checksum,
          c.page_number,c.char_start,c.char_end,c.content,r.effective_from::text,r.model_name,
          r.model_revision,c.embedding::text
          FROM ad_chunks c JOIN ad_revisions r USING (tenant_id,document_id,version)
          WHERE c.tenant_id = ANY(%s) ORDER BY c.chunk_id''', (list(TENANTS),)).fetchall()
        revisions = conn.execute('SELECT tenant_id,document_id,version FROM ad_revisions WHERE tenant_id = ANY(%s)',(list(TENANTS),)).fetchall()
    if {r[:-1] for r in rows} != expected or set(revisions) != {(c.source.tenant_id,c.source.document_id,c.source.version) for _,c in entries}:
        raise ValueError('Pilot database inventory differs from manifest; seed in a clean pilot namespace')
    return sha256(json.dumps(rows,ensure_ascii=False).encode()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['seed','dev'])
    args = p.parse_args()
    docs, questions, split = load_inputs()
    entries = prepare(docs)
    dsn = os.environ['ATLASDESK_DSN']
    store = PostgresIndex(dsn)
    model = MiniLMEmbedder()
    if args.action == 'seed':
        store.initialize(ROOT/'sql/001_dense_store.sql')
        for d,c in entries:
            store.index_revision([c],tenant_id=d['tenant_id'],effective_from=date.fromisoformat(d['effective_from']),embedder=model)
        print(f'Seeded {len(entries)} document revisions; inventory {verify_inventory(dsn,entries,model.spec)}')
        return
    snapshot = verify_inventory(dsn, entries, model.spec)
    gold = {(c.source.tenant_id,c.source.document_id,c.source.version,c.source.page_number):c.chunk_id for _,c in entries}
    rows = []
    for q in questions:
        relevant = {gold[(q['tenant_id'],r['document_id'],r['version'],r['page_number'])] for r in q['relevant']}
        start = time.perf_counter()
        result = store.search_hybrid(q['question'],tenant_id=q['tenant_id'],as_of=date.fromisoformat(q['as_of']),embedder=model,k=10,candidate_k=20,rrf_constant=60)
        elapsed = (time.perf_counter()-start)*1000
        for method,hits in [('bm25',result.lexical),('dense',result.dense),('hybrid',result.fused)]:
            # Fail loudly on a cross-tenant result or a superseded/future revision.
            applicable = {}
            for d,c in entries:
                if d['tenant_id']==q['tenant_id'] and d['effective_from']<=q['as_of']:
                    old=applicable.get(d['document_id'])
                    if old is None or d['effective_from']>old[0]: applicable[d['document_id']]=(d['effective_from'],c.chunk_id)
            allowed={v[1] for v in applicable.values()}
            if any(h.chunk.source.tenant_id!=q['tenant_id'] or h.chunk.chunk_id not in allowed for h in hits):
                raise RuntimeError(f"Ineligible retrieval on {q['id']} / {method}")
            if not relevant <= allowed:
                raise ValueError(f"Gold evidence is ineligible for {q['id']}")
            ids=[h.chunk.chunk_id for h in hits[:10]]
            rows.append(dict(question_id=q['id'],question=q['question'],category=q['category'],tenant_id=q['tenant_id'],as_of=q['as_of'],method=method,answerable=q['answerable'],gold=sorted(relevant),retrieved=[dict(chunk_id=h.chunk.chunk_id,document_id=h.chunk.source.document_id,version=h.chunk.source.version,score=h.score) for h in hits[:10]],metrics=metrics(ids,relevant) if relevant else None,combined_query_ms=elapsed))
    if verify_inventory(dsn,entries,model.spec)!=snapshot:
        raise RuntimeError('Database inventory changed during evaluation')
    summary=aggregate(rows)
    report=dict(protocol='synthetic development pilot; not human-reviewed or final holdout',created_at=datetime.now(timezone.utc).isoformat(),python=platform.python_version(),model=vars(model.spec),config=dict(chunk_size=400,overlap=60,top_k=10,candidate_k=20,rrf_constant=60),input_hashes=split['sha256'],split_sha256=sha256((EVAL/'pilot_split.json').read_bytes()).hexdigest(),database_fingerprint=snapshot,question_count=len(questions),summary=summary,rows=rows)
    out=EVAL/'pilot_dev_results.json'
    out.write_text(json.dumps(report,indent=2)+'\n')
    for r in summary:
        if r['dimension']=='all': print(f"{r['method']:7} | Recall@5={r['recall_at_5']:.4f} | MRR@10={r['mrr_at_10']:.4f} | n={r['n_answerable']} | unanswerable candidates={r['unanswerable_with_candidates']}/{r['n_unanswerable']}")
    print(f'{len(questions)} development questions, {len(rows)} method runs. Report: {out}')

if __name__=='__main__': main()
