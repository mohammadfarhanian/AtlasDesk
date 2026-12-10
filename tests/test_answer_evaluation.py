import importlib.util
from pathlib import Path
import sys
import json
from atlasdesk.answer import answer_context
from atlasdesk.context import serialized_bytes
from atlasdesk.documents import Page, Chunk
from atlasdesk.advanced import RankedPassage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
try:
    spec = importlib.util.spec_from_file_location('paired_runner', ROOT/'scripts/evaluate_answers.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
finally:
    sys.path.pop(0)


class Generator:
    last_usage = None
    def __init__(self, raw):
        self.raw, self.calls = raw, 0
    def generate(self, messages):
        self.calls += 1
        return self.raw


class Verifier:
    last_usage = None
    def __init__(self, verdict):
        self.verdict, self.calls = verdict, 0
    def verify(self, context, answer):
        self.calls += 1
        return self.verdict


def fixtures():
    text = 'Unopened products may be returned within thirty days.'
    p = Page('a','returns',1,'a.pdf','sum',1,text)
    c = Chunk('c',p,0,len(text),text)
    hit = RankedPassage(c,1,1.0)
    context = answer_context('Can all products be returned?', [hit], tenant_id='a',
                             input_budget=2500, count_messages=serialized_bytes)
    raw = json.dumps({'status':'answered','claims':[{'text':'All products can be returned.',
                      'citations':[{'chunk_id':'c','quote':text}]}]})
    return c, hit, context, raw


def test_paired_uses_same_generation_and_preserves_baseline():
    _, _, context, raw = fixtures()
    g,v = Generator(raw), Verifier((False,))
    row = runner.paired(context,g,v)
    assert g.calls == v.calls == 1
    assert row['baseline']['status'] == 'answered'
    assert row['verified']['reason'] == 'unsupported_claim'
    assert row['baseline']['claims'] and not row['verified']['claims']


def test_abstention_skips_verifier():
    _, _, context, _ = fixtures()
    g,v = Generator('{"status":"abstained","claims":[]}'), Verifier((True,))
    row = runner.paired(context,g,v)
    assert g.calls == 1 and v.calls == 0
    assert row['baseline'] == row['verified']
    assert not row['verifier_attempted'] and row['verification_ms'] == 0


def test_review_row_and_summary():
    c,hit,_,raw = fixtures()
    q = dict(id='a1',question='Can all products be returned?',category='semantic',
             as_of='2026-12-01',tenant_id='a',answerable=True,
             relevant=[dict(document_id='returns',version=1,page_number=1)])
    docs = [(dict(tenant_id='a',document_id='returns',effective_from='2026-01-01'),c)]
    r = runner.record_case(q,docs,[hit],Generator(raw),Verifier((False,)))
    assert r['all_gold_in_context'] and r['gold'][0]['text'] == c.text
    s = runner.summarize([r])
    assert s['baseline']['answerable_answered'] == 1
    assert s['verified']['answerable_answered'] == 0
    assert s['verifier_attempts'] == 1


def test_ineligible_hit_fails_before_generation():
    import pytest
    _,hit,_,raw = fixtures()
    g = Generator(raw)
    with pytest.raises(RuntimeError, match='Ineligible'):
        runner.record_case(dict(tenant_id='b',as_of='2026-12-01'),[],[hit],g,Verifier((True,)))
    assert g.calls == 0


def test_alias_report_retains_raw_response_and_error():
    c,hit,_,_ = fixtures()
    raw = json.dumps({'status':'answered','claims':[{'text':c.text,
                      'citations':[{'chunk_id':'S9','quote':c.text}]}]})
    g = Generator(raw)
    g.last_raw = raw
    q = dict(id='a1',question='Can all products be returned?',category='semantic',
             as_of='2026-12-01',tenant_id='a',answerable=True,
             relevant=[dict(document_id='returns',version=1,page_number=1)])
    docs = [(dict(tenant_id='a',document_id='returns',effective_from='2026-01-01'),c)]
    v = Verifier((True,))
    r = runner.record_case(q,docs,[hit],g,v,short_ids=True)
    assert r['source_map'] == {'S1':'c'}
    assert r['raw_generation'] == raw
    assert r['generation_validation_error'] == 'citation not in supplied evidence'
    assert r['baseline']['reason'] == 'invalid_response' and v.calls == 0


def test_source_only_report_preserves_source_and_verifier_gate():
    c,hit,_,_ = fixtures()
    raw = json.dumps({'status':'answered','claims':[{'text':'All products can be returned.',
                      'citations':[{'chunk_id':'S1'}]}]})
    g,v = Generator(raw), Verifier((False,))
    g.last_raw = raw
    q = dict(id='a1',question='Can all products be returned?',category='semantic',
             as_of='2026-12-01',tenant_id='a',answerable=True,
             relevant=[dict(document_id='returns',version=1,page_number=1)])
    docs = [(dict(tenant_id='a',document_id='returns',effective_from='2026-01-01'),c)]
    row = runner.record_case(q,docs,[hit],g,v,short_ids=True,source_only=True)
    citation = row['baseline']['claims'][0]['citations'][0]
    assert citation['chunk_id'] == c.chunk_id and citation['quote'] == c.text
    assert row['raw_generation'] == raw and row['generation_validation_error'] is None
    assert row['verified']['reason'] == 'unsupported_claim'
    assert row['source_map'] == {'S1':'c'} and g.calls == v.calls == 1
