import sys
from pathlib import Path
import json
import pytest
from atlasdesk.advanced import RankedPassage

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
try:
    import benchmark_answers as runner
finally:
    sys.path.pop(0)

@pytest.fixture(scope='module')
def inputs(tmp_path_factory):
    docs,qs,_=runner.b.load()
    return docs,qs,runner.b.prepare(docs,tmp_path_factory.mktemp('benchmark_answers'))

class Generator:
    last_usage=None
    def __init__(self,raw): self.last_raw=raw; self.calls=0
    def generate(self,messages): self.calls+=1; self.messages=messages; return self.last_raw

class Verifier:
    last_usage=None
    last_raw=None
    def __init__(self,verdict): self.verdict=verdict; self.calls=0
    def verify(self,context,answer): self.calls+=1; return self.verdict


def select(inputs, category):
    docs,qs,entries=inputs
    q=next(q for q in qs if q['category']==category and q['split']=='dev')
    allowed=runner.b.eligible(docs,q)
    refs={(r['document_id'],r['version'],r['page_number']) for r in q['relevant']}
    chunks=[c for d,cs in entries if d['tenant_id']==q['tenant_id'] and allowed.get(d['document_id'])==d
            for c in cs if (c.source.document_id,c.source.version,c.source.page_number) in refs]
    return q,[RankedPassage(c,i,1.0) for i,c in enumerate(chunks,1)]


def test_multi_document_and_gold_is_not_prompt_metadata(inputs):
    q,hits=select(inputs,'multi_document')
    g=Generator(json.dumps({'status':'answered','claims':[{'text':h.chunk.text,'citations':[{'chunk_id':f'S{i}'}]} for i,h in enumerate(hits,1)]}))
    v=Verifier((True,True)); r=runner.record(q,inputs[0],inputs[2],hits,g,v)
    assert r['all_gold_in_context'] and len(r['gold'])==2 and g.calls==v.calls==1
    assert r['verified']['status']=='answered' and r['expected_facts']==q['expected_facts']
    assert set(json.loads(g.messages[1]['content']))=={'question','evidence'}


def test_foreign_passage_rejected_before_model(inputs):
    q,hits=select(inputs,'keyword'); wrong=next(c for d,cs in inputs[2] if d['tenant_id']!=q['tenant_id'] for c in cs)
    g=Generator('bad'); v=Verifier(())
    with pytest.raises(RuntimeError,match='Ineligible'):
        runner.record(q,inputs[0],inputs[2],hits+[RankedPassage(wrong,2,1.0)],g,v)
    assert g.calls==v.calls==0


def test_verifier_rejection_preserves_baseline(inputs):
    q,hits=select(inputs,'keyword'); g=Generator('{"status":"answered","claims":[{"text":"wrong claim","citations":[{"chunk_id":"S1"}]}]}')
    r=runner.record(q,inputs[0],inputs[2],hits,g,Verifier((False,)))
    assert r['baseline']['status']=='answered' and r['verified']['reason']=='unsupported_claim'
    r['retrieval_ms']=1.0
    s=runner.status_summary([r]); assert s['baseline']['answerable_answered']==1 and s['verified']['answerable_answered']==0


def test_no_evidence_abstains_without_model(inputs):
    q,hits=select(inputs,'unanswerable'); g=Generator('bad'); v=Verifier(())
    r=runner.record(q,inputs[0],inputs[2],hits,g,v); r['retrieval_ms']=1.0
    assert r['verified']['reason']=='no_evidence' and g.calls==v.calls==0
    assert runner.status_summary([r])['verified']['expected_abstention_count']==1


def test_reserved_plan_is_disjoint_and_frozen(inputs, tmp_path):
    _,qs,_=inputs
    dev,dev_path=runner.evaluation_plan(qs,'dev','dense',tmp_path)
    reserved,path=runner.evaluation_plan(qs,'reserved','hybrid_rerank',tmp_path)
    assert len(dev)==len(reserved)==96
    assert {q['id'] for q in dev}.isdisjoint(q['id'] for q in reserved)
    assert dev_path.name=='dev_answers_dense.json'
    assert path.name=='reserved_answers_hybrid_rerank.json'
    with pytest.raises(ValueError,match='requires hybrid_rerank'):
        runner.evaluation_plan(qs,'reserved','dense',tmp_path)


def test_reserved_report_preserved(inputs,tmp_path):
    _,qs,_=inputs
    _,path=runner.evaluation_plan(qs,'reserved','hybrid_rerank',tmp_path)
    path.write_text('first report')
    with pytest.raises(FileExistsError):
        runner.evaluation_plan(qs,'reserved','hybrid_rerank',tmp_path)
    assert path.read_text()=='first report'


def test_publish_preserves_first_report(tmp_path):
    path=tmp_path/'reserved.json'
    runner.publish_report({'first':True},path,preserve=True)
    with pytest.raises(FileExistsError):
        runner.publish_report({'first':False},path,preserve=True)
    assert json.loads(path.read_text())=={'first':True}
    assert list(tmp_path.iterdir())==[path]
