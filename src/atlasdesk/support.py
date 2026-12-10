"""Read-only synthetic order service. Model requests never carry authority."""
from dataclasses import dataclass
import re
from typing import Protocol

from atlasdesk.security import Principal, TokenAuthenticator

_ORDER_ID = re.compile(r'[0-9]{1,12}')
_MENTION = re.compile(r'(?<![\w-])[0-9]{1,12}(?![\w-])')
_STATUSES = frozenset({'processing', 'shipped', 'delivered'})


class InvalidToolCall(ValueError):
    pass


@dataclass(frozen=True)
class Order:
    tenant_id: str
    subject: str
    order_id: str
    status: str


@dataclass(frozen=True)
class OrderResult:
    status: str
    order_id: str | None = None
    order_status: str | None = None
    reason: str | None = None

    @property
    def text(self) -> str:
        if self.status == 'answered':
            return f'Order #{self.order_id} is {self.order_status}.'
        if self.reason == 'order_not_found':
            return 'Order not found.'
        return 'I could not reliably check the order. Please provide one order number.'


class OrderSelector(Protocol):
    def select(self, question: str) -> dict: ...


def valid_order_id(value) -> bool:
    return isinstance(value, str) and _ORDER_ID.fullmatch(value) is not None


def parse_order_call(message: dict) -> str:
    """Accept exactly one known read-only function and its single argument."""
    if not isinstance(message, dict) or message.get('role') != 'assistant':
        raise InvalidToolCall('Invalid assistant message')
    calls = message.get('tool_calls')
    if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
        raise InvalidToolCall('Expected one tool call')
    function = calls[0].get('function')
    if not isinstance(function, dict) or function.get('name') != 'get_order_status':
        raise InvalidToolCall('Unknown tool')
    args = function.get('arguments')
    if not isinstance(args, dict) or set(args) != {'order_id'} or not valid_order_id(args['order_id']):
        raise InvalidToolCall('Invalid order arguments')
    return args['order_id']


class OrderStore:
    """Server-owned demo fixture. No writes or enumeration exposed to the model."""
    def __init__(self, orders: list[Order]):
        self._orders = {}
        for order in orders:
            if (not isinstance(order, Order) or not isinstance(order.tenant_id, str)
                    or not order.tenant_id.strip() or not isinstance(order.subject, str)
                    or not order.subject.strip() or not valid_order_id(order.order_id)
                    or not isinstance(order.status, str) or order.status not in _STATUSES):
                raise ValueError('Invalid order fixture')
            key = (order.tenant_id, order.subject, order.order_id)
            if key in self._orders:
                raise ValueError('Duplicate scoped order')
            self._orders[key] = order

    def lookup(self, principal: Principal, order_id: str) -> Order | None:
        return self._orders.get((principal.tenant_id, principal.subject, order_id))


class AuthorizedOrders:
    def __init__(self, store: OrderStore, authenticator: TokenAuthenticator):
        self._store = store
        self._auth = authenticator

    def _lookup(self, principal: Principal, order_id: str) -> OrderResult:
        if not valid_order_id(order_id):
            return OrderResult('abstained', reason='order_not_found')
        order = self._store.lookup(principal, order_id)
        if (order is None or order.tenant_id != principal.tenant_id
                or order.subject != principal.subject or order.order_id != order_id):
            return OrderResult('abstained', reason='order_not_found')
        return OrderResult('answered', order_id, order.status)

    def lookup(self, authorization: str | None, order_id: str) -> OrderResult:
        return self._lookup(self._auth.authenticate(authorization), order_id)

    def answer(self, authorization: str | None, question: str, selector: OrderSelector) -> OrderResult:
        principal = self._auth.authenticate(authorization)
        # Learning scope: a single explicit numeric ID; no inference from history.
        if not isinstance(question, str) or len(question) > 1000:
            return OrderResult('abstained', reason='invalid_question')
        mentioned = set(_MENTION.findall(question))
        if len(mentioned) != 1:
            return OrderResult('abstained', reason='ambiguous_order')
        try:
            order_id = parse_order_call(selector.select(question))
        except InvalidToolCall:
            return OrderResult('abstained', reason='invalid_tool_call')
        except Exception:
            return OrderResult('abstained', reason='tool_selector_error')
        if order_id not in mentioned:
            return OrderResult('abstained', reason='order_id_mismatch')
        return self._lookup(principal, order_id)
