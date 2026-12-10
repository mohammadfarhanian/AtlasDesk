"""Whole-chunk citation regression tests; never call live Ollama."""
from copy import deepcopy
from dataclasses import replace
import json

import pytest
from atlasdesk.answer import answer_context, validate_answer, generate_answer, InvalidAnswer
from atlasdesk.context import serialized_bytes
from atlasdesk.ollama import OllamaGenerator, ANSWER_SCHEMA
from atlasdesk.verification import verifier_messages
from test_citation_aliases import hit


def ctx(hits=None, source_only=True, short_ids=True):
    return answer_context('PX-410 cartridge capacity', [hit(text='Model PX-410 replacement cartridge capacity is 400 pages.')] if hits is None else hits,
                          tenant_id='a', input_budget=2500, count_messages=serialized_bytes,
                          short_ids=short_ids, source_only=source_only)


def raw(refs=None, text='PX-410 cartridge capacity is 400 pages'):
    return json.dumps({'status':'answered','claims':[{'text':text,'citations':[{'chunk_id':'S1'}] if refs is None else refs}]})


def test_original_text_and_offsets_are_resolved_without_copying():
    context = ctx()
    c = context.included[0]
    result = validate_answer(raw(), context).claims[0].citations[0]
    assert result.quote == c.text
    assert result.chunk_id == c.chunk_id
    assert (result.document_id, result.version, result.page_number) == (c.source.document_id,2,3)
    assert (result.quote_start,result.quote_end) == (c.start,c.end)
    assert result.quote == c.source.text[c.start:c.end]


@pytest.mark.parametrize('refs', [[{'chunk_id':'S9'}], [{'chunk_id':'a'*64}],
                                  [{'chunk_id':'S1','quote':'corrupted'}],
                                  [{'chunk_id':'S1'},{'chunk_id':'S1'}], [], [{}]])
def test_bad_references_rejected(refs):
    with pytest.raises(InvalidAnswer):
        validate_answer(raw(refs),ctx())


def test_no_quote_mode_not_accepted_in_original_mode():
    with pytest.raises(InvalidAnswer):
        validate_answer(raw(),ctx(source_only=False))
    with pytest.raises(ValueError):
        ctx(short_ids=False)


def test_invalid_span_rejected_even_if_context_tampered():
    context = ctx()
    c = context.included[0]
    altered = replace(context, included=(replace(c,start=c.start-1),))
    with pytest.raises(InvalidAnswer, match='quote span mismatch'):
        validate_answer(raw(),altered)


def test_verifier_receives_full_evidence_and_resolved_id():
    context = ctx()
    answer = validate_answer(raw(),context)
    data = json.loads(verifier_messages(context,answer)[1]['content'])
    assert data['claims'][0]['citations'] == [{'chunk_id':'S1','quote':context.included[0].text}]
    assert data['evidence'][0]['text'] == context.included[0].text


def test_schema_constrains_refs_and_omits_quote(monkeypatch):
    g = OllamaGenerator()
    original = deepcopy(ANSWER_SCHEMA)
    def post(payload):
        citation = payload['format']['properties']['claims']['items']['properties']['citations']['items']
        assert citation['required'] == ['chunk_id']
        assert citation['properties'] == {'chunk_id':{'type':'string','enum':['S1']}}
        return dict(model='qwen3:4b',done=True,done_reason='stop',message=dict(role='assistant',content=raw()),
                    prompt_eval_count=100,eval_count=25,total_duration=100_000_000,load_duration=0)
    monkeypatch.setattr(g,'_post',post)
    assert generate_answer(ctx(),g).status == 'answered'
    assert g.last_raw == raw()
    assert ANSWER_SCHEMA == original


def test_source_membership_not_entailment():
    # Deliberately unsupported claim passes provenance, not semantic verification.
    result = validate_answer(raw(text='All products have lifetime warranties.'),ctx())
    assert result.status == 'answered'
    assert result.claims[0].citations[0].quote.startswith('Model PX-410')


def test_abstained_and_no_evidence():
    assert validate_answer('{"status":"abstained","claims":[]}',ctx()).reason == 'model_abstained'
    class MustNotCall:
        def generate(self,_):
            pytest.fail('must not call model without evidence')
    assert generate_answer(ctx([]),MustNotCall()).reason == 'no_evidence'
