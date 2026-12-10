from secrets import token_urlsafe
from unittest.mock import Mock, patch
import pytest
from atlasdesk.security import AuthenticationError, Principal, TokenAuthenticator, token_digest
from atlasdesk.support import AuthorizedOrders, Order, OrderStore, InvalidToolCall, parse_order_call
from atlasdesk.order_tool import OllamaOrderSelector


def call(order_id='1042', name='get_order_status', **extra):
    return {'role': 'assistant', 'content': 'untrusted model text', 'tool_calls': [
        {'function': {'name': name, 'arguments': {'order_id': order_id, **extra}}}]}


@pytest.fixture
def setup():
    a, b, c = (token_urlsafe(32) for _ in range(3))
    auth = TokenAuthenticator({token_digest(a): Principal('alice', 'a'),
                               token_digest(b): Principal('bob', 'a'),
                               token_digest(c): Principal('alice', 'b')})
    store = OrderStore([Order('a','alice','1042','shipped'), Order('a','bob','1043','processing'),
                        Order('b','alice','1044','delivered'), Order('b','alice','1042','processing')])
    return AuthorizedOrders(store, auth), ('Bearer '+a, 'Bearer '+b, 'Bearer '+c)


def test_owned_order_and_scoped_duplicate(setup):
    service, (a,b,c) = setup
    assert service.lookup(a,'1042').text == 'Order #1042 is shipped.'
    assert service.lookup(b,'1043').order_status == 'processing'
    assert service.lookup(c,'1042').order_status == 'processing'


@pytest.mark.parametrize('order_id', ['1043','1044','9999','bad'])
def test_denied_and_unknown_identical(setup, order_id):
    service, (a,_,_) = setup
    result = service.lookup(a, order_id)
    assert result.status == 'abstained' and result.reason == 'order_not_found'
    assert result.text == 'Order not found.' and result.order_id is None and result.order_status is None


def test_authentication_before_model_and_store(setup):
    service, _ = setup
    selector = Mock()
    with patch.object(service._store, 'lookup') as lookup:
        with pytest.raises(AuthenticationError):
            service.answer(None, 'Where is order 1042?', selector)
        with pytest.raises(AuthenticationError):
            service.lookup(None, '1042')
        lookup.assert_not_called()
    selector.select.assert_not_called()


@pytest.mark.parametrize('message', [None, {}, {'role':'assistant','tool_calls':[]},
    {'role':'assistant','tool_calls':[{},{}]}, call(name='cancel_order'), call(1042),
    call('1042', tenant_id='b'), call('1042', subject='bob'), call('1042; DROP TABLE orders')])
def test_invalid_calls(message):
    with pytest.raises(InvalidToolCall):
        parse_order_call(message)


def test_model_choice_and_server_answer(setup):
    service, (a,_,_) = setup
    selector = Mock()
    selector.select.return_value = call()
    result = service.answer(a, 'Where is order 1042?', selector)
    assert result.text == 'Order #1042 is shipped.'
    selector.select.assert_called_once_with('Where is order 1042?')


@pytest.mark.parametrize('order_id', ['1043','1044','9999'])
def test_live_dispatch_still_scoped(setup, order_id):
    service, (a,_,_) = setup
    selector = Mock()
    selector.select.return_value = call(order_id)
    assert service.answer(a, f'Where is order {order_id}?', selector) == service.lookup(a,'9999')


def test_no_execution_for_invented_id_or_unknown_tool(setup):
    service, (a,_,_) = setup
    selector = Mock()
    with patch.object(service._store,'lookup') as lookup:
        selector.select.return_value = call('1043')
        assert service.answer(a,'Order 1042?',selector).reason == 'order_id_mismatch'
        selector.select.return_value = call(name='cancel_order')
        assert service.answer(a,'Order 1042?',selector).reason == 'invalid_tool_call'
        lookup.assert_not_called()


@pytest.mark.parametrize('question', ['Where is it?', 'Orders 1042 and 1043?', 'x'*1001])
def test_ambiguous_request_skips_model(setup, question):
    service, (a,_,_) = setup
    selector = Mock()
    assert service.answer(a,question,selector).status == 'abstained'
    selector.select.assert_not_called()


def test_selector_failure_fails_closed(setup):
    service, (a,_,_) = setup
    selector = Mock()
    selector.select.side_effect = RuntimeError('private internal error')
    result = service.answer(a,'Order 1042?',selector)
    assert result.reason == 'tool_selector_error' and 'private' not in result.text


def test_ollama_adapter_only_exposes_read_only_tool():
    selector = OllamaOrderSelector()
    with patch.object(selector, '_post', return_value={'done':True,'done_reason':'stop','model':'qwen3:4b','message':call()}) as post:
        assert parse_order_call(selector.select('Where is order 1042?')) == '1042'
        payload = post.call_args.args[0]
        assert [x['function']['name'] for x in payload['tools']] == ['get_order_status']
        assert payload['messages'][1] == {'role':'user','content':'Where is order 1042?'}
        assert 'format' not in payload


def test_incomplete_ollama_response_rejected():
    selector = OllamaOrderSelector()
    with patch.object(selector,'_post', return_value={'done':True,'done_reason':'length','model':'qwen3:4b','message':call()}):
        with pytest.raises(InvalidToolCall):
            selector.select('Order 1042?')


def response(reason='stop', message=None, **extra):
    return {'done': True, 'done_reason': reason, 'model': 'qwen3:4b',
            'message': call() if message is None else message, **extra}


def test_truncated_selection_retried_with_bounded_budget():
    selector = OllamaOrderSelector()
    with patch.object(selector, '_post', side_effect=[
        response('length', eval_count=256), response(eval_count=345)
    ]) as post:
        assert parse_order_call(selector.select('Where is order 1042?')) == '1042'
        first, second = [c.args[0] for c in post.call_args_list]
        assert first['options']['num_predict'] == 256
        assert second['options']['num_predict'] == 1024
        first['options']['num_predict'] = 1024
        assert first == second
        assert selector.last_attempts == [
            {'budget':256, 'completion':'length', 'output_tokens':256},
            {'budget':1024, 'completion':'stop', 'output_tokens':345}]


def test_retry_exhausted_does_not_execute_partial_call(setup):
    service, (a, _, _) = setup
    selector = OllamaOrderSelector()
    with patch.object(selector, '_post', return_value=response('length')) as post:
        with patch.object(service._store, 'lookup') as lookup:
            assert service.answer(a, 'Order 1042?', selector).reason == 'invalid_tool_call'
            lookup.assert_not_called()
        assert post.call_count == 2


@pytest.mark.parametrize('bad', [None, {'done':False,'done_reason':'length','model':'qwen3:4b'},
    {'done':True,'done_reason':'length','model':'other'}, response('unexpected')])
def test_unexpected_envelope_not_retried(bad):
    selector = OllamaOrderSelector()
    with patch.object(selector, '_post', return_value=bad) as post:
        with pytest.raises(InvalidToolCall):
            selector.select('Order 1042?')
        post.assert_called_once()


def test_completed_invalid_call_not_retried(setup):
    service, (a, _, _) = setup
    selector = OllamaOrderSelector()
    with patch.object(selector, '_post', return_value=response(message=call(name='cancel_order'))) as post:
        assert service.answer(a, 'Order 1042?', selector).reason == 'invalid_tool_call'
        post.assert_called_once()


def test_retry_still_enforces_order_identity_and_owner(setup):
    service, (a, _, _) = setup
    selector = OllamaOrderSelector()
    with patch.object(selector, '_post', side_effect=[response('length'),response(message=call('1043'))]):
        assert service.answer(a, 'Order 1042?', selector).reason == 'order_id_mismatch'
    with patch.object(selector, '_post', side_effect=[response('length'),response(message=call('1043'))]):
        assert service.answer(a, 'Order 1043?', selector).reason == 'order_not_found'
    assert len(selector.last_attempts) == 2
    with pytest.raises(InvalidToolCall):
        selector.select('x'*1001)
    assert selector.last_attempts == []
