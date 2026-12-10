import json
import pytest
from atlasdesk.ollama import OllamaGenerator, ANSWER_SCHEMA
from atlasdesk.answer import answer_context, generate_answer
from atlasdesk.context import serialized_bytes
from atlasdesk.advanced import RankedPassage
from atlasdesk.documents import Page, Chunk


def response():
    return dict(model='qwen3:4b', done=True, done_reason='stop',
                message=dict(role='assistant', content='{"status":"abstained","claims":[]}'),
                prompt_eval_count=100, eval_count=12, total_duration=120_000_000, load_duration=20_000_000)


def test_payload_and_usage(monkeypatch):
    generator = OllamaGenerator()
    def post(payload):
        assert payload['format'] == ANSWER_SCHEMA
        assert payload['stream'] is False and payload['think'] is False
        assert payload['options'] == dict(temperature=0, num_ctx=4096, num_predict=512)
        assert payload['messages'] == [{'role': 'user', 'content': 'Question'}]
        return response()
    monkeypatch.setattr(generator, '_post', post)
    assert json.loads(generator.generate([{'role': 'user', 'content': 'Question'}]))['status'] == 'abstained'
    assert generator.last_usage.prompt_tokens == 100
    assert generator.last_usage.total_ms == 120
    assert generator.last_usage.load_ms == 20


@pytest.mark.parametrize('changes', [dict(done=False), dict(done_reason='length'),
    dict(model='unexpected'), dict(message={'role':'assistant','content':''}),
    dict(message={'role':'assistant','content':'{}','tool_calls':[{}]}),
    dict(prompt_eval_count=4000), dict(eval_count=513), dict(load_duration=-1),
    dict(prompt_eval_count=None)])
def test_invalid_envelope(monkeypatch, changes):
    g = OllamaGenerator()
    monkeypatch.setattr(g, '_post', lambda _: {**response(), **changes})
    with pytest.raises(ValueError):
        g.generate([])
    assert g.last_usage is None


def test_guard_before_request(monkeypatch):
    g = OllamaGenerator()
    monkeypatch.setattr(g, '_post', lambda _: pytest.fail('request should not happen'))
    with pytest.raises(ValueError):
        g.generate([{'role':'user','content':'x'*3001}])


def test_real_adapter_boundary_with_mock_transport(monkeypatch):
    text = 'Accidental liquid damage is excluded from warranty.'
    p = Page('demo','warranty',2,'warranty.pdf','checksum',1,text)
    hit = RankedPassage(Chunk('c1', p, 0, len(text), text), 1, .9)
    ctx = answer_context('Is accidental water damage covered?', [hit], tenant_id='demo',
                         input_budget=2500, count_messages=serialized_bytes)
    g = OllamaGenerator()
    def post(_):
        r = response()
        r['message']['content'] = json.dumps({'status':'answered','claims':[{'text':text,
            'citations':[{'chunk_id':'c1','quote':text}]}]})
        return r
    monkeypatch.setattr(g, '_post', post)
    answer = generate_answer(ctx, g)
    assert answer.status == 'answered' and answer.claims[0].citations[0].quote == text
    def fail(_):
        raise TimeoutError()
    monkeypatch.setattr(g, '_post', fail)
    assert generate_answer(ctx,g).reason == 'generator_error'
    assert g.last_usage is None
