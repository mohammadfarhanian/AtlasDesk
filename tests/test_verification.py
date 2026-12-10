import json
import pytest
from atlasdesk.answer import answer_context, generate_answer
from atlasdesk.advanced import RankedPassage
from atlasdesk.context import serialized_bytes
from atlasdesk.documents import Page, Chunk
from atlasdesk.verification import (OllamaVerifier, VERIFIER_SCHEMA, parse_verdicts,
                                   generate_verified_answer, verifier_messages)


def ctx():
    text = 'Unopened products can be returned within 30 days.'
    page = Page('a', 'returns', 1, 'returns.pdf', 'sum', 1, text)
    hit = RankedPassage(Chunk('c1', page, 0, len(text), text), 1, .9)
    return answer_context('Can I return this?', [hit], tenant_id='a',
                          input_budget=2500, count_messages=serialized_bytes)


class Generator:
    def __init__(self, value=None):
        self.value = value or json.dumps({'status': 'answered', 'claims': [
            {'text': 'All products can be returned.', 'citations': [
                {'chunk_id': 'c1', 'quote': 'products can be returned'}]}]})
    def generate(self, messages):
        return self.value


class Verifier:
    def __init__(self, value):
        self.value = value
        self.calls = 0
    def verify(self, context, answer):
        self.calls += 1
        if isinstance(self.value, Exception):
            raise self.value
        return self.value


def test_verifier_receives_full_context_not_only_quote():
    context = ctx()
    answer = generate_answer(context, Generator())
    data = json.loads(verifier_messages(context, answer)[1]['content'])
    assert data['evidence'][0]['text'].startswith('Unopened')
    assert data['claims'][0]['citations'][0]['quote'] == 'products can be returned'


def test_accept_and_reject():
    assert generate_verified_answer(ctx(), Generator(), Verifier((True,))).status == 'answered'
    answer = generate_verified_answer(ctx(), Generator(), Verifier((False,)))
    assert answer.status == 'abstained' and answer.reason == 'unsupported_claim' and not answer.claims


@pytest.mark.parametrize('bad', [(), (1,), [True], (True, False), TimeoutError()])
def test_bad_verifier_fails_closed(bad):
    answer = generate_verified_answer(ctx(), Generator(), Verifier(bad))
    assert answer.reason == 'verifier_error' and not answer.claims


def test_skip_verifier_after_abstention_or_invalid_response():
    verifier = Verifier((True,))
    for raw in ['{"status":"abstained","claims":[]}', '{}']:
        assert generate_verified_answer(ctx(), Generator(raw), verifier).status == 'abstained'
    assert verifier.calls == 0


def test_index_order():
    assert parse_verdicts('{"verdicts":[{"index":1,"supported":false},{"index":0,"supported":true}]}', 2) == (True, False)


@pytest.mark.parametrize('raw', ['{}', '{"verdicts":[]}',
    '{"verdicts":[{"index":0,"supported":"true"}]}',
    '{"verdicts":[{"index":true,"supported":true}]}',
    '{"verdicts":[{"index":1,"supported":true}]}',
    '{"verdicts":[{"index":0,"supported":false,"supported":true}]}',
    '{"verdicts":[{"index":0,"supported":true},{"index":0,"supported":false}]}'])
def test_bad_verdict_json(raw):
    with pytest.raises(ValueError):
        parse_verdicts(raw, 1)


def test_ollama_schema_and_usage(monkeypatch):
    verifier = OllamaVerifier()
    def post(payload):
        assert payload['format'] == VERIFIER_SCHEMA
        assert payload['think'] is False
        return dict(model='qwen3:4b', done=True, done_reason='stop',
                    message=dict(role='assistant', content='{"verdicts":[{"index":0,"supported":false}]}'),
                    prompt_eval_count=100, eval_count=12, total_duration=120000000, load_duration=0)
    monkeypatch.setattr(verifier, '_post', post)
    answer = generate_verified_answer(ctx(), Generator(), verifier)
    assert answer.reason == 'unsupported_claim' and verifier.last_usage.output_tokens == 12


def test_one_rejected_claim_rejects_whole_answer():
    raw = json.loads(Generator().value)
    raw['claims'].append({'text': 'Unopened products can be returned.',
                          'citations': [{'chunk_id': 'c1', 'quote': 'Unopened products can be returned'}]})
    verifier = Verifier((False, True))
    answer = generate_verified_answer(ctx(), Generator(json.dumps(raw)), verifier)
    assert answer.reason == 'unsupported_claim' and not answer.claims and verifier.calls == 1
