import json
from copy import deepcopy
from dataclasses import replace

import pytest
from atlasdesk.advanced import RankedPassage
from atlasdesk.answer import answer_context, validate_answer, generate_answer, InvalidAnswer
from atlasdesk.context import serialized_bytes
from atlasdesk.documents import Chunk, Page
from atlasdesk.ollama import OllamaGenerator, ANSWER_SCHEMA
from atlasdesk.verification import verifier_messages


def hit(cid='a'*64, text='Error E218 indicates a blocked exhaust vent.', tenant='a'):
    page = Page(tenant, 'doc-'+cid[:4], 2, 'file.pdf', 'sum', 3, 'Intro. '+text)
    return RankedPassage(Chunk(cid, page, 7, len(page.text), text), 1, .9)


def ctx(hits=None, budget=2500, short_ids=True):
    return answer_context('What does E218 mean?', [hit()] if hits is None else hits,
                          tenant_id='a', input_budget=budget,
                          count_messages=serialized_bytes, short_ids=short_ids)


def raw(cid='S1', quote='Error E218 indicates a blocked exhaust vent.'):
    return json.dumps({'status':'answered','claims':[{'text':quote,
                         'citations':[{'chunk_id':cid,'quote':quote}]}]})


def test_aliases_are_local_and_resolve_permanent_ids():
    a,b = hit(),hit('b'*64,'Other information.')
    context = ctx([a,b])
    assert list(context.source_map) == ['S1','S2']
    assert context.source_map['S1'] == a.chunk
    assert ctx([b,a]).source_map['S1'] == b.chunk
    data = json.loads(context.messages[1]['content'])
    assert [r['chunk_id'] for r in data['evidence']] == ['S1','S2']
    assert a.chunk.chunk_id not in context.messages[1]['content']
    c = validate_answer(raw(),context).claims[0].citations[0]
    assert c.chunk_id == a.chunk.chunk_id
    assert (c.document_id,c.version,c.page_number,c.quote_start,c.quote_end) == (
        a.chunk.source.document_id,2,3,7,len(a.chunk.source.text))
    assert a.chunk.source.text[c.quote_start:c.quote_end] == c.quote


@pytest.mark.parametrize('bad', ['S2','S0','s1','a'*64,'S1:'])
def test_unknown_or_permanent_id_rejected_in_alias_mode(bad):
    with pytest.raises(InvalidAnswer, match='citation not in supplied evidence'):
        validate_answer(raw(bad),ctx())


def test_copy_error_still_rejected():
    with pytest.raises(InvalidAnswer, match='quote absent'):
        validate_answer(raw(quote='Error E21: indicates a blocked exhaust vent.'),ctx())


def test_aliases_after_budget_skips():
    a,b,c = hit(),hit('b'*64,'Long text '*1000),hit('c'*64,'Other information.')
    budget = ctx([a,c]).input_size
    result = ctx([a,b,c],budget)
    assert list(result.source_map) == ['S1','S2']
    assert result.source_map['S2'] == c.chunk
    assert result.omitted_ids == (b.chunk.chunk_id,)
    assert result.input_size == serialized_bytes(result.messages) == budget
    with pytest.raises(InvalidAnswer):
        validate_answer(raw('S2'),result)


def test_short_prompt_saves_bytes():
    hits = [hit(chr(97+i)*64) for i in range(5)]
    assert ctx(hits).input_size < ctx(hits, short_ids=False).input_size


def test_verifier_uses_same_aliases_and_full_text():
    context = ctx()
    answer = validate_answer(raw(quote='blocked exhaust vent.'),context)
    data = json.loads(verifier_messages(context,answer)[1]['content'])
    assert data['evidence'][0]['chunk_id'] == data['claims'][0]['citations'][0]['chunk_id'] == 'S1'
    assert data['evidence'][0]['text'] == context.included[0].text
    assert data['claims'][0]['citations'][0]['quote'] == 'blocked exhaust vent.'


def test_request_schema_enum_is_local_and_raw_retained(monkeypatch):
    original = deepcopy(ANSWER_SCHEMA)
    g = OllamaGenerator()
    def post(payload):
        enum = payload['format']['properties']['claims']['items']['properties']['citations']['items']['properties']['chunk_id']['enum']
        assert enum == ['S1']
        return dict(model='qwen3:4b',done=True,done_reason='stop',
                    message=dict(role='assistant',content=raw()),prompt_eval_count=100,
                    eval_count=25,total_duration=100_000_000,load_duration=0)
    monkeypatch.setattr(g,'_post',post)
    result = generate_answer(ctx(),g)
    assert result.status == 'answered' and g.last_raw == raw()
    assert ANSWER_SCHEMA == original


def test_schema_does_not_replace_server_validation(monkeypatch):
    g = OllamaGenerator()
    monkeypatch.setattr(g,'_post',lambda _:dict(model='qwen3:4b',done=True,done_reason='stop',
                        message=dict(role='assistant',content=raw('S99')),prompt_eval_count=100,
                        eval_count=25,total_duration=100_000_000,load_duration=0))
    assert generate_answer(ctx(),g).reason == 'invalid_response'
    assert g.last_raw == raw('S99')
