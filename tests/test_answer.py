import json
from dataclasses import replace
import pytest
from atlasdesk.answer import (ANSWER_PROMPT, answer_context, generate_answer,
                              validate_answer, InvalidAnswer)
from atlasdesk.advanced import RankedPassage
from atlasdesk.context import serialized_bytes
from atlasdesk.documents import Page, Chunk


def hit(cid='c1', text='Water damage is excluded.', tenant='a'):
    page = Page(tenant, 'policy', 2, 'policy.pdf', 'checksum', 3, 'Intro. '+text)
    return RankedPassage(Chunk(cid, page, 7, len(page.text), text), 1, .9)


def context(hits=None, budget=10000):
    return answer_context('Is water damage covered?', [hit()] if hits is None else hits,
                          tenant_id='a', input_budget=budget, count_messages=serialized_bytes)


def raw(cid='c1', quote='Water damage is excluded.', text='Water damage is not covered.'):
    return json.dumps({'status':'answered','claims':[{'text':text,'citations':[{'chunk_id':cid,'quote':quote}]}]})


class Mock:
    def __init__(self, value):
        self.value = value
        self.calls = 0
    def generate(self, messages):
        self.calls += 1
        assert messages[0]['content'] == ANSWER_PROMPT
        if isinstance(self.value, Exception):
            raise self.value
        return self.value


def test_valid_answer_server_resolves_offsets():
    result = generate_answer(context(), Mock(raw(quote='damage is excluded.')))
    assert result.status == 'answered'
    c = result.claims[0].citations[0]
    assert (c.document_id, c.version, c.page_number, c.quote_start, c.quote_end) == ('policy', 2, 3, 13, 32)
    assert context().included[0].source.text[c.quote_start:c.quote_end] == c.quote


@pytest.mark.parametrize('bad', [raw(cid='invented'), raw(quote='covered forever'),
    '{"status":"answered","claims":[]}', '{"status":"abstained","claims":[1]}',
    '{"status":"abstained","status":"answered","claims":[]}',
    '{"status":"abstained","claims":[],"answer":"invented"}', '```json\n{}\n```',
    '{"status":"answered","claims":[{"text":"x","citations":[]}]}'])
def test_invalid_response_abstains(bad):
    with pytest.raises(InvalidAnswer):
        validate_answer(bad, context())
    r = generate_answer(context(), Mock(bad))
    assert r.status == 'abstained' and r.reason == 'invalid_response' and not r.claims


def test_omitted_id_not_allowed():
    ctx = context([hit(), hit('c2')], budget=context().input_size)
    assert ctx.omitted_ids == ('c2',)
    assert generate_answer(ctx, Mock(raw(cid='c2'))).status == 'abstained'


def test_no_evidence_no_model_call():
    model = Mock(raw())
    assert generate_answer(context([]), model).reason == 'no_evidence'
    assert model.calls == 0


def test_model_abstention_and_failure():
    assert generate_answer(context(), Mock('{"status":"abstained","claims":[]}')).reason == 'model_abstained'
    assert generate_answer(context(), Mock(RuntimeError('provider detail'))).reason == 'generator_error'


def test_budget_includes_structured_instruction():
    ctx = context()
    assert ctx.messages[0]['content'] == ANSWER_PROMPT
    assert serialized_bytes(ctx.messages) == ctx.input_size
    with pytest.raises(ValueError, match='Base prompt'):
        context([], budget=context([]).input_size - 1)


def test_real_quote_does_not_prove_entailment():
    # Deliberately documents the limitation; never call this semantic validation.
    result = validate_answer(raw(text='All water damage is covered.'), context())
    assert result.status == 'answered'


def test_ambiguous_quote_rejected():
    assert generate_answer(context([hit(text='Excluded. Excluded.')]), Mock(raw(quote='Excluded.'))).status == 'abstained'
