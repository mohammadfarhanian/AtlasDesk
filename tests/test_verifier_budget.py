"""Regression: valid generation messages can overflow the independent verifier bound."""
import json
from unittest.mock import Mock


from atlasdesk.advanced import RankedPassage
from atlasdesk.answer import answer_context, validate_answer
from atlasdesk.context import serialized_bytes
from atlasdesk.documents import Chunk, Page
from atlasdesk.ollama import MAX_MESSAGE_BYTES
from atlasdesk.verification import (
    OllamaVerifier, budgeted_verifier_messages, verifier_messages, verify_answer,
)


def example(count=3, claim_size=0, source_only=True):
    hits = []
    for i in range(count):
        text = (f'Product Model {i}: warranty is 24 months. ' + 'Keep the original receipt for support. ' * 20)[:400]
        page = Page('a', f'policy-{i}', 1, f'{i}.pdf', 'sum', 1, text)
        hits.append(RankedPassage(Chunk(f'c{i}', page, 0, len(text), text), i+1, 1.0))
    context = answer_context('Compare warranty periods.', hits, tenant_id='a',
                             input_budget=2500, count_messages=serialized_bytes,
                             short_ids=True, source_only=source_only)
    claims = []
    for i, chunk in enumerate(context.included):
        citation = {'chunk_id': f'S{i+1}'}
        if not source_only:
            citation['quote'] = chunk.text
        claims.append({'text': f'Product {i} warranty is 24 months.' + 'x' * claim_size,
                       'citations': [citation]})
    answer = validate_answer(json.dumps({'status': 'answered', 'claims': claims}), context)
    return context, answer


def test_original_prompt_is_unchanged_when_within_limit():
    context, answer = example(count=1)
    original = verifier_messages(context, answer)
    assert serialized_bytes(original) <= MAX_MESSAGE_BYTES
    assert budgeted_verifier_messages(context, answer) == original


def test_oversize_compaction_retains_all_evidence_and_claims(monkeypatch):
    context, answer = example()
    original = verifier_messages(context, answer)
    assert context.input_size <= 2500 < MAX_MESSAGE_BYTES < serialized_bytes(original)
    compact = budgeted_verifier_messages(context, answer)
    assert serialized_bytes(compact) <= MAX_MESSAGE_BYTES
    before, after = [json.loads(m[1]['content']) for m in (original, compact)]
    assert before['evidence'] == after['evidence']
    for a, b in zip(before['claims'], after['claims'], strict=True):
        assert a['index'] == b['index'] and a['text'] == b['text']
        assert b['citations'] == [{'chunk_id': c['chunk_id']} for c in a['citations']]
    verifier = OllamaVerifier()
    def post(payload):
        assert payload['messages'] == compact
        return dict(model='qwen3:4b', done=True, done_reason='stop',
                    message=dict(role='assistant', content=json.dumps({'verdicts': [
                        {'index': i, 'supported': True} for i in range(len(answer.claims))]})),
                    prompt_eval_count=100, eval_count=12, total_duration=120000000, load_duration=0)
    monkeypatch.setattr(verifier, '_post', post)
    assert verify_answer(context, answer, verifier) == answer


def test_still_oversize_remains_fail_closed(monkeypatch, caplog):
    context, answer = example(claim_size=300)
    assert serialized_bytes(budgeted_verifier_messages(context, answer)) > MAX_MESSAGE_BYTES
    verifier = OllamaVerifier()
    post = Mock(side_effect=AssertionError('No model request should occur'))
    monkeypatch.setattr(verifier, '_post', post)
    result = verify_answer(context, answer, verifier)
    assert result.reason == 'verifier_error' and not result.claims
    post.assert_not_called()
    assert 'stage=verification category=input_budget' in caplog.text
    assert 'Product Model' not in caplog.text


def test_quote_mode_keeps_exact_quotes_even_if_oversize():
    context, answer = example(source_only=False, claim_size=300)
    original = verifier_messages(context, answer)
    assert serialized_bytes(original) > MAX_MESSAGE_BYTES
    assert budgeted_verifier_messages(context, answer) == original
