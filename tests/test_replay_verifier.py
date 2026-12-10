import json
from pathlib import Path
import sys
import pytest
from atlasdesk.advanced import RankedPassage
from atlasdesk.answer import answer_context, validate_answer
from atlasdesk.context import serialized_bytes

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
try:
    import replay_verifier as r
finally:
    sys.path.pop(0)

@pytest.fixture(scope='module')
def example(tmp_path_factory):
    docs,qs,_=r.b.load(); entries=r.b.prepare(docs,tmp_path_factory.mktemp('replay'))
    q=next(q for q in qs if q['split']=='dev' and q['category']=='keyword')
    ref=q['relevant'][0]
    c=next(c for d,cs in entries if d['tenant_id']==q['tenant_id'] and d['document_id']==ref['document_id'] and d['version']==ref['version'] for c in cs if c.source.page_number==ref['page_number'])
    context=answer_context(q['question'],[RankedPassage(c,1,1.0)],tenant_id=q['tenant_id'],input_budget=2500,count_messages=serialized_bytes,short_ids=True,source_only=True)
    raw=json.dumps({'status':'answered','claims':[{'text':q['expected_facts'][0],'citations':[{'chunk_id':'S1'}]}]})
    a=validate_answer(raw,context)
    row={**q,'question_id':q['id'],'retrieved':[r.source(c)],'included':[r.source(c)],'omitted_ids':[], 'input_bytes':context.input_size,'source_map':{'S1':c.chunk_id},'raw_generation':raw,'baseline':r.normalized(a),'verified':r.normalized(a),'raw_verification':None,'gold':[r.source(c)]}
    return row,q,docs,entries


def test_exact_replay_and_question_no_labels(example):
    row,q,docs,entries=example
    context,answer=r.restore(row,q,docs,entries)
    m=r.messages(context,answer); body=json.loads(m[1]['content'])
    assert set(body)=={'question','evidence','claims'}
    assert body['question']==q['question'] and body['claims'][0]['citations']==['S1']
    assert serialized_bytes(m)<=3000
    assert r.normalized(answer)==row['baseline']


def test_changed_source_rejected(example):
    row,q,docs,entries=example
    changed={**row,'retrieved':[{**row['retrieved'][0],'text':'changed'}]}
    with pytest.raises(ValueError,match='source'): r.restore(changed,q,docs,entries)


def test_changed_baseline_rejected(example):
    row,q,docs,entries=example
    with pytest.raises(ValueError,match='Baseline'): r.restore({**row,'baseline':{}},q,docs,entries)


def test_question_aware_gate_rejects(example):
    row,q,docs,entries=example
    context,answer=r.restore(row,q,docs,entries)
    class V(r.QuestionAwareVerifier):
        def _generate(self,messages,schema):
            assert json.loads(messages[1]['content'])['question']==q['question']
            self.last_raw='{"verdicts":[{"index":0,"supported":false}]}'
            return self.last_raw
    result=r.replay([(row,context,answer)],V)[0]
    assert result['baseline']['status']=='answered' and result['new_verified']['reason']=='unsupported_claim'
    assert result['old_verified']['status']=='answered'


def test_abstention_not_reverified(example):
    row,q,docs,entries=example
    context,_=r.restore(row,q,docs,entries)
    answer=validate_answer('{"status":"abstained","claims":[]}',context)
    class V(r.QuestionAwareVerifier):
        def _generate(self,*args): pytest.fail('unexpected inference')
    row={**row,'baseline':r.normalized(answer),'verified':r.normalized(answer)}
    result=r.replay([(row,context,answer)],V)[0]
    assert not result['verifier_attempted'] and result['new_verified']==row['baseline']
