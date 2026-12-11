"""Local Ollama generation adapter. Semantic validation is not provided."""
from copy import deepcopy
from dataclasses import dataclass
import json
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from atlasdesk.context import MessageBudgetExceeded, Messages, serialized_bytes
from atlasdesk.answer import ALIAS_ANSWER_PROMPT, SOURCE_ONLY_ANSWER_PROMPT

OLLAMA_BASE_URL = 'http://127.0.0.1:11434'
OLLAMA_MODEL = 'qwen3:4b'
CONTEXT_TOKENS = 4096
MAX_MESSAGE_BYTES = 3000

ANSWER_SCHEMA = {
    'type': 'object', 'additionalProperties': False,
    'required': ['status', 'claims'],
    'properties': {
        'status': {'type': 'string', 'enum': ['answered', 'abstained']},
        'claims': {'type': 'array', 'maxItems': 8, 'items': {
            'type': 'object', 'additionalProperties': False,
            'required': ['text', 'citations'],
            'properties': {
                'text': {'type': 'string'},
                'citations': {'type': 'array', 'minItems': 1, 'maxItems': 5,
                              'items': {'type': 'object', 'additionalProperties': False,
                                        'required': ['chunk_id', 'quote'],
                                        'properties': {'chunk_id': {'type': 'string'},
                                                       'quote': {'type': 'string'}}}}
            }}}
    }
}


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int
    output_tokens: int
    total_ms: float
    load_ms: float


class OllamaGenerator:
    """One synchronous local request; the existing answer validator remains authoritative.

    Byte guard is a conservative demo limit, not exact model token accounting.
    Use one instance per request (last_usage is mutable diagnostic state).
    """
    def __init__(self):
        self.last_usage: Usage | None = None
        self.last_raw: str | None = None

    def _post(self, payload):
        request = Request(OLLAMA_BASE_URL + '/api/chat',
                          data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
                          headers={'Content-Type': 'application/json'}, method='POST')
        opener = build_opener(ProxyHandler({}), _NoRedirect())
        with opener.open(request, timeout=180) as response:
            raw = response.read(1_000_001)
        if len(raw) > 1_000_000:
            raise ValueError('Ollama response too large')
        return json.loads(raw)

    def generate(self, messages: Messages) -> str:
        # Only explicit short-ID prompts activate the per-request enum.
        self.last_usage = None
        self.last_raw = None
        schema = ANSWER_SCHEMA
        prompt = messages[0].get('content') if messages else None
        if prompt in (ALIAS_ANSWER_PROMPT, SOURCE_ONLY_ANSWER_PROMPT):
            evidence = json.loads(messages[1]['content'])['evidence']
            refs = [row['chunk_id'] for row in evidence]
            if not refs or refs != [f'S{i}' for i in range(1, len(refs) + 1)]:
                raise ValueError('Invalid request-local source references')
            schema = deepcopy(ANSWER_SCHEMA)
            citation = schema['properties']['claims']['items']['properties']['citations']['items']
            citation['properties']['chunk_id']['enum'] = refs
            if prompt == SOURCE_ONLY_ANSWER_PROMPT:
                citation['required'] = ['chunk_id']
                del citation['properties']['quote']
        return self._generate(messages, schema)

    def _generate(self, messages: Messages, schema: dict) -> str:
        self.last_usage = None
        self.last_raw = None
        if serialized_bytes(messages) > MAX_MESSAGE_BYTES:
            raise MessageBudgetExceeded('Demo input exceeds byte guard')
        payload = {'model': OLLAMA_MODEL, 'messages': messages, 'stream': False,
                   'think': False, 'format': schema,
                   'options': {'temperature': 0, 'num_ctx': CONTEXT_TOKENS, 'num_predict': 512}}
        result = self._post(payload)
        if not isinstance(result, dict) or result.get('done') is not True or result.get('done_reason') != 'stop':
            raise ValueError('Ollama did not complete normally')
        if result.get('model') != OLLAMA_MODEL:
            raise ValueError('Unexpected response model')
        message = result.get('message')
        if not isinstance(message, dict) or message.get('role') != 'assistant' or message.get('tool_calls'):
            raise ValueError('Unexpected response message')
        content = message.get('content')
        if not isinstance(content, str) or not content.strip():
            raise ValueError('Empty response content')
        counts = [result.get(key) for key in ('prompt_eval_count', 'eval_count', 'total_duration', 'load_duration')]
        if any(type(n) is not int or n < 0 for n in counts):
            raise ValueError('Missing or invalid usage metrics')
        prompt, output, total, load = counts
        if prompt > CONTEXT_TOKENS - 512 or output > 512 or prompt == 0 or output == 0:
            raise ValueError('Unexpected token usage')
        self.last_usage = Usage(prompt, output, total / 1e6, load / 1e6)
        self.last_raw = content
        return content
