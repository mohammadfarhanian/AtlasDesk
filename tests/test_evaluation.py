import json
from pathlib import Path
import pytest
from atlasdesk.evaluation import metrics, aggregate, validate_split

ROOT=Path(__file__).resolve().parents[1]


def test_metrics_hand_example():
    assert metrics(['X','A','Y','B','Z'],{'A','B','C','D'}) == {'precision_at_5':.4,'recall_at_5':.5,'rr_at_10':.5}


def test_metrics_short_empty_and_cutoff():
    assert metrics(['A'],{'A'}) == {'precision_at_5':.2,'recall_at_5':1.,'rr_at_10':1.}
    assert metrics([],{'A'}) == {'precision_at_5':0.,'recall_at_5':0.,'rr_at_10':0.}
    assert metrics(list('xyzuvwAB'),{'A'})['rr_at_10']==1/7


@pytest.mark.parametrize('ranking,gold',[(['A','A'],{'A'}),([],set())])
def test_reject_invalid(ranking,gold):
    with pytest.raises(ValueError): metrics(ranking,gold)


def test_aggregate_unanswerable_separate():
    common=dict(method='dense',category='semantic',tenant_id='a')
    result=aggregate([dict(common,answerable=True,metrics=metrics(['A'],{'A'}),retrieved=['A']),dict(common,answerable=False,metrics=None,retrieved=['X'])])
    overall=next(r for r in result if r['dimension']=='all')
    assert overall['recall_at_5']==1 and overall['n_answerable']==1 and overall['unanswerable_with_candidates']==1


def test_pilot_groups_and_category_balance():
    from collections import Counter
    q=json.loads((ROOT/'evaluations/pilot_questions.json').read_text())
    s=json.loads((ROOT/'evaluations/pilot_split.json').read_text())
    dev=validate_split(q,s)
    assert len(dev)==16 and len(q)==24
    assert set(Counter(x['category'] for x in dev).values())=={4}
    assert set(Counter(x['category'] for x in q if x not in dev).values())=={2}


def test_split_rejects_cross_group_and_document():
    q=[dict(id='1',group='a',tenant_id='T',relevant=[dict(document_id='d')],answerable=True),dict(id='2',group='b',tenant_id='T',relevant=[dict(document_id='d')],answerable=True)]
    with pytest.raises(ValueError,match='family'): validate_split(q,dict(dev_groups=['a'],reserved_groups=['b']))
    with pytest.raises(ValueError,match='disjoint'): validate_split(q,dict(dev_groups=['a'],reserved_groups=['a','b']))


def test_manifest_and_pdf_reproducibility(tmp_path, monkeypatch):
    import importlib.util
    spec=importlib.util.spec_from_file_location('pilot_runner',ROOT/'scripts/evaluate.py')
    runner=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    docs, questions, split=runner.load_inputs()
    monkeypatch.setattr(runner,'ROOT',tmp_path)
    first=runner.prepare(docs)
    second=runner.prepare(docs)
    assert first==second and len(first)==13 and len(questions)==16
    refs={(c.source.tenant_id,c.source.document_id,c.source.version,c.source.page_number) for _,c in first}
    for q in questions:
        assert all((q['tenant_id'],r['document_id'],r['version'],r['page_number']) in refs for r in q['relevant'])
