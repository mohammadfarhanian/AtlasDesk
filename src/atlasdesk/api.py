"""Local demo HTTP boundary; existing services enforce data authorization."""
from dataclasses import asdict
from datetime import date
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from atlasdesk.diagnostics import report_failure
from atlasdesk.local_state import StateCapacity
from atlasdesk.ingestion import InvalidDocument, JobNotFound, IngestionBusy
from atlasdesk.chat import SessionNotFound, SessionCapacityError, SessionBusy
from atlasdesk.http_boundary import HTTPBoundary
from atlasdesk.escalation import HandoffNotFound
from atlasdesk.security import AuthenticationError, SourceNotFound


class StrictBody(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)


class ChatRequest(StrictBody):
    session_id: str = Field(min_length=32, max_length=32)
    question: str = Field(min_length=1, max_length=1000)


class ConfirmationRequest(StrictBody):
    confirmation_id: str = Field(min_length=32, max_length=32)
    confirmed: bool

    @field_validator('confirmed')
    @classmethod
    def require_consent(cls, value):
        if value is not True:
            raise ValueError('Explicit confirmation required')
        return value


class IngestionRequest(StrictBody):
    filename: str = Field(min_length=1, max_length=120)
    document_id: str = Field(min_length=1, max_length=80)
    version: int = Field(ge=1, le=2147483647)
    effective_from: str = Field(min_length=10, max_length=10)


def create_app(auth, chat, knowledge, orders, escalations, *, mode: str, readiness=None, ingestion=None, operator_auth=None, audit=None):
    app = FastAPI(title='AtlasDesk local demo', version='0.1.0', docs_url=None,
                  redoc_url=None, openapi_url=None)

    app.add_middleware(HTTPBoundary, audit=audit)

    @app.exception_handler(RequestValidationError)
    async def invalid_body(request, exc):
        return JSONResponse({'detail': 'Invalid request'}, status_code=422)

    @app.exception_handler(AuthenticationError)
    async def unauthorized(request, exc):
        return JSONResponse({'detail': 'Authentication required'}, status_code=401,
                            headers={'WWW-Authenticate': 'Bearer'})

    @app.exception_handler(SessionNotFound)
    @app.exception_handler(SourceNotFound)
    @app.exception_handler(HandoffNotFound)
    async def not_found(request, exc):
        return JSONResponse({'detail': 'Not found'}, status_code=404)

    @app.exception_handler(SessionCapacityError)
    async def capacity(request, exc):
        return JSONResponse({'detail': 'Session capacity reached'}, status_code=503)

    @app.exception_handler(StateCapacity)
    @app.exception_handler(SessionBusy)
    async def busy(request, exc):
        return JSONResponse({"detail":"Service busy"}, status_code=503)

    @app.exception_handler(Exception)
    async def unexpected(request, exc):
        return JSONResponse({'detail': 'Service unavailable'}, status_code=500,
                            headers={'Cache-Control': 'no-store', 'X-Request-ID': getattr(request.state, 'request_id', '')})

    def authenticated(request: Request) -> str:
        values = request.headers.getlist('authorization')
        if len(values) != 1:
            raise AuthenticationError('Authentication required')
        auth.authenticate(values[0])
        return values[0]

    Credential = Annotated[str, Depends(authenticated)]

    @app.get('/health')
    def health():
        # Liveness only. No claim about model/index readiness.
        return {'status': 'alive', 'mode': mode}

    @app.get('/ready')
    def ready():
        try:
            ok = readiness is not None and readiness() is True
        except Exception:
            report_failure('readiness', 'dependency_error')
            ok = False
        return JSONResponse({'status': 'ready' if ok else 'not_ready'}, status_code=200 if ok else 503)

    @app.delete('/v1/sessions/{session_id}')
    def close(session_id: str, authorization: Credential):
        chat.close(authorization, session_id)
        return {'status': 'closed'}

    @app.post('/v1/sessions', status_code=201)
    def start(authorization: Credential):
        return {'session_id': chat.start(authorization)}

    @app.post('/v1/chat')
    def ask(body: ChatRequest, authorization: Credential, request: Request):
        if not body.question.strip():
            raise HTTPException(422, 'Invalid request')
        return {**asdict(chat.ask(authorization, body.session_id, body.question)), 'request_id': request.state.request_id}

    @app.get('/v1/sessions/{session_id}/history')
    def history(session_id: str, authorization: Credential):
        return {'turns': [asdict(t) for t in chat.history(authorization, session_id)]}

    @app.get('/v1/sources/{chunk_id}')
    def source(chunk_id: str, authorization: Credential):
        chunk = knowledge.source(authorization, chunk_id)
        return {'chunk_id': chunk.chunk_id, 'document_id': chunk.source.document_id,
                'version': chunk.source.version, 'filename': chunk.source.filename,
                'page_number': chunk.source.page_number, 'start': chunk.start,
                'end': chunk.end, 'text': chunk.text}

    @app.get('/v1/orders/{order_id}')
    def order(order_id: str, authorization: Credential):
        result = orders.lookup(authorization, order_id)
        if result.reason == 'order_not_found':
            raise HTTPException(404, 'Not found')
        if result.status != 'answered':
            raise HTTPException(422, 'Invalid request')
        return asdict(result)

    @app.post('/v1/escalations')
    def confirm(body: ConfirmationRequest, authorization: Credential):
        return asdict(escalations.confirm(authorization, body.confirmation_id,
                                          confirmed=body.confirmed))

    @app.get('/v1/escalations')
    def tickets(authorization: Credential):
        return {'tickets': [asdict(t) for t in escalations.list_tickets(authorization)]}

    if ingestion is not None and operator_auth is not None:
        def operator(request: Request):
            values = request.headers.getlist('authorization')
            if len(values) != 1:
                raise AuthenticationError()
            return operator_auth.authenticate(values[0])

        @app.post('/v1/documents', status_code=201)
        def ingest(body: IngestionRequest, principal=Depends(operator)):
            try:
                effective = date.fromisoformat(body.effective_from)
                if effective.isoformat() != body.effective_from:
                    raise ValueError()
                result = ingestion.run(principal.tenant_id, body.filename, body.document_id, body.version, effective)
            except (InvalidDocument, ValueError):
                raise HTTPException(422, 'Invalid document metadata') from None
            except IngestionBusy:
                raise HTTPException(503, 'Ingestion busy or job capacity reached') from None
            return {'ingestion_job_id': result['job_id'], 'status': result['status']}

        @app.get('/v1/jobs/{job_id}')
        def job(job_id: str, principal=Depends(operator)):
            try:
                return ingestion.get(principal.tenant_id, job_id)
            except JobNotFound:
                raise HTTPException(404, 'Not found') from None

    return app
