"""Scripted response validation demonstration; no real LLM calls."""
from dataclasses import asdict
import json
from atlasdesk.advanced import RankedPassage
from atlasdesk.answer import answer_context, generate_answer
from atlasdesk.context import serialized_bytes
from atlasdesk.documents import Page, Chunk


class ScriptedGenerator:
    def __init__(self, response):
        self.response = response
    def generate(self, messages):
        return json.dumps(self.response)


def main():
    text = 'Accidental liquid damage is excluded from warranty.'
    page = Page('demo', 'warranty', 2, 'warranty.pdf', 'demo-checksum', 1, text)
    hit = RankedPassage(Chunk('demo_chunk', page, 0, len(text), text), 1, .9)
    def response(cid, claim, quote=text):
        return {'status': 'answered', 'claims': [{'text': claim, 'citations': [{'chunk_id': cid, 'quote': quote}]}]}
    cases = [
        ('Valid citation', 'Is liquid damage covered?', [hit], response('demo_chunk', 'Liquid damage is excluded.')),
        ('Invented citation', 'Is liquid damage covered?', [hit], response('invented_id', 'Liquid damage is covered.')),
        ('Invented quote', 'Is liquid damage covered?', [hit], response('demo_chunk', 'Liquid damage is covered.', 'Liquid damage is covered.')),
        ('Scripted abstention', 'How do I repair my wet device?', [hit], {'status': 'abstained', 'claims': []}),
        ('No evidence', 'How do I repair my wet device?', [], response('demo_chunk', 'Liquid damage is covered.')),
        ('Known limitation: true quote, contradictory claim', 'Is liquid damage covered?', [hit], response('demo_chunk', 'Liquid damage is covered.')),
    ]
    print('SCRIPTED MOCK RESPONSES — no LLM inference or semantic validation')
    for name, question, hits, payload in cases:
        ctx = answer_context(question, hits, tenant_id='demo', input_budget=4000, count_messages=serialized_bytes)
        result = generate_answer(ctx, ScriptedGenerator(payload))
        print('\n'+name)
        print(json.dumps(asdict(result), ensure_ascii=False))
        print('Answer:', result.text)


if __name__ == '__main__':
    main()
