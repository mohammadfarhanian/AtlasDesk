"""Safe operational diagnostics. Never pass request text or exception messages."""
from contextvars import ContextVar
import logging

request_id: ContextVar[str] = ContextVar('atlasdesk_request_id', default='-')
_logger = logging.getLogger('atlasdesk.diagnostics')


def report_failure(stage: str, category: str) -> None:
    """Callers supply fixed stage/category names, never user-controlled values."""
    _logger.warning('stage=%s category=%s request_id=%s', stage, category, request_id.get())
