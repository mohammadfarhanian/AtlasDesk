"""Bounded local HTTP input and request correlation. No raw payload logging."""
import json
import logging
import re
from secrets import token_hex

import anyio
from starlette.responses import JSONResponse

from atlasdesk.diagnostics import request_id, report_failure

MAX_BODY_BYTES = 16384


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate key')
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError('Invalid JSON constant')


class HTTPBoundary:
    def __init__(self, app, audit=None):
        self.app = app
        self.audit = audit

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        ident = token_hex(16)
        scope.setdefault('state', {})['request_id'] = ident

        response_started = False

        async def send_headers(message):
            nonlocal response_started
            if message['type'] == 'http.response.start':
                response_started = True
                headers = [(k, v) for k,v in message['headers']
                           if k.lower() not in (b'cache-control', b'x-request-id')]
                message = {**message, 'headers': headers + [(b'cache-control', b'no-store'), (b'x-request-id', ident.encode())]}
            await send(message)
            if message['type'] == 'http.response.start' and self.audit is not None:
                # Never store raw paths, credentials, query strings or request bodies.
                path = scope['path']
                route = path if path in ('/health','/ready','/v1/sessions','/v1/chat','/v1/escalations','/v1/documents') else 'other'
                for pattern, label in ((r'/v1/sessions/[^/]+(?:/history)?','/v1/sessions/{id}'),
                                       (r'/v1/sources/[^/]+','/v1/sources/{id}'),
                                       (r'/v1/orders/[^/]+','/v1/orders/{id}'),
                                       (r'/v1/jobs/[^/]+','/v1/jobs/{id}')):
                    if re.fullmatch(pattern, path):
                        route = label
                        break
                method = scope['method'] if scope['method'] in ('GET','POST','DELETE') else 'OTHER'
                try:
                    await anyio.to_thread.run_sync(self.audit, ident, method, route, message['status'])
                except Exception:
                    logging.getLogger(__name__).warning('Local audit write failed')

        async def reject(status, detail):
            await JSONResponse({'detail': detail}, status_code=status)(scope, receive, send_headers)

        # All supported requests have small bodies (including chunked transfer).
        body = bytearray()
        try:
            with anyio.fail_after(10):
                while True:
                    message = await receive()
                    if message['type'] == 'http.disconnect':
                        return
                    data = message.get('body', b'')
                    if len(body) + len(data) > MAX_BODY_BYTES:
                        return await reject(413, 'Request too large')
                    body.extend(data)
                    if not message.get('more_body', False):
                        break
        except TimeoutError:
            return await reject(408, 'Request timeout')
        if scope['method'] == 'POST' and scope['path'] in ('/v1/chat', '/v1/escalations', '/v1/documents'):
            try:
                json.loads(body.decode('utf-8'), object_pairs_hook=_unique_pairs,
                           parse_constant=_invalid_constant)
            except (ValueError, RecursionError):
                return await reject(422, 'Invalid request')
        delivered = False
        async def replay():
            nonlocal delivered
            if delivered:
                return await receive()
            delivered = True
            return {'type':'http.request','body':bytes(body),'more_body':False}
        correlation = request_id.set(ident)
        try:
            return await self.app(scope, replay, send_headers)
        except Exception:
            # Catch unexpected failures before response start, preventing default server
            # traceback logging of private exception messages. Do not mask partial sends.
            report_failure('http', 'unexpected_error')
            if response_started:
                raise
            return await reject(500, 'Service unavailable')
        finally:
            request_id.reset(correlation)
