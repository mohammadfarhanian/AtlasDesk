import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest
import numpy as np

spec=importlib.util.spec_from_file_location('atlas_benchmark',Path(__file__).resolve().parents[1]/'scripts/benchmark.py')
b=importlib.util.module_from_spec(spec); spec.loader.exec_module(b)

@pytest.fixture(scope='module')
def inputs(): return b.load()

def test_counts(inputs):
    docs,qs,m=inputs
    assert len(docs)==54 and len(qs)==192
    assert len({(d['tenant_id'],d['document_id']) for d in docs})==48
    assert sum(q['split']=='dev' for q in qs)==96
    assert sum(q['split']=='reserved' for q in qs)==96
    assert sum(q['category']=='historical' for q in qs)==6
    assert {q['split'] for q in qs if q['category']=='historical'}=={'dev','reserved'}
    assert all(q['review_status']=='unreviewed' for q in qs)

def test_pdf_roundtrip(inputs,tmp_path):
    entries=b.prepare(inputs[0],tmp_path)
    assert sum(len(cs) for _,cs in entries)==78
    assert len({c.chunk_id for _,cs in entries for c in cs})==78
    assert all(c.text==c.source.text for _,cs in entries for c in cs)

@pytest.mark.parametrize('fault',['stale','split','false_fact','duplicate','review'])
def test_invalid_manifest(inputs,fault):
    docs,qs,m=copy.deepcopy(inputs)
    if fault=='stale':
        q=next(q for q in qs if q['category']=='historical'); q['as_of']='2026-12-01'
    elif fault=='split': qs[0]['split']='reserved' if qs[0]['split']=='dev' else 'dev'
    elif fault=='false_fact': qs[0]['expected_facts'][0]='not supported'
    elif fault=='duplicate': docs.append(docs[0])
    else: qs[0]['review_status']='human_reviewed'
    with pytest.raises(ValueError): b.validate(docs,qs,m)

def test_runner_with_scripted_retrieval(inputs,tmp_path):
    docs,qs,_=inputs; entries=b.prepare(docs,tmp_path)
    q=next(q for q in qs if q['category']=='multi_document')
    allowed=b.eligible(docs,q)
    chunks=[c for d,cs in entries if d['tenant_id']==q['tenant_id'] and allowed.get(d['document_id'])==d for c in cs]
    refs={(r['document_id'],r['version'],r['page_number']) for r in q['relevant']}
    gold=[c for c in chunks if (c.source.document_id,c.source.version,c.source.page_number) in refs]
    hits=[SimpleNamespace(chunk=c,score=1.0) for c in gold]
    # Use real fusion/rerank, fake inputs; this does not evaluate model quality.
    from atlasdesk.hybrid import HybridResult
    class Store:
        def search_hybrid(self,*args,**kwargs): return HybridResult(lexical=hits,dense=hits,fused=[])
    class Scorer:
        def score(self,pairs): return np.ones(len(pairs))
    rows,timing=b.evaluate_case(q,docs,entries,Store(),None,Scorer())
    assert len(rows)==4 and all(r['all_gold_at_5'] for r in rows)
    assert all(r['metrics']['recall_at_5']==1 for r in rows)
    wrong=next(c for d,cs in entries if d['tenant_id']!=q['tenant_id'] for c in cs)
    hits.append(SimpleNamespace(chunk=wrong,score=1.0))
    with pytest.raises(RuntimeError,match='Ineligible'): b.evaluate_case(q,docs,entries,Store(),None,Scorer())
