"""Local-only HTTP client. No direct access to database or model."""
import re
import httpx


class UIError(Exception):
    pass


class LocalAPI:
    def __init__(self, token: str, *, transport=None):
        if not isinstance(token, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', token):
            raise UIError('Invalid demo token.')
        self._token = token
        self._transport = transport

    def _request(self, method, path, *, body=None):
        try:
            with httpx.Client(base_url='http://127.0.0.1:8765', trust_env=False,
                              follow_redirects=False, timeout=600,
                              transport=self._transport) as client:
                response = client.request(method, path, headers={
                    'Authorization': 'Bearer ' + self._token}, json=body)
            if response.status_code == 401:
                raise UIError('Authentication required. Sign out and reconnect.')
            if response.status_code == 404:
                raise UIError('Resource not found or no longer available.')
            if not 200 <= response.status_code < 300:
                raise UIError('Request could not be completed.')
            result = response.json()
            if not isinstance(result, dict):
                raise UIError('Unexpected server response.')
            return result
        except (httpx.HTTPError, ValueError):
            raise UIError('Local API unavailable or returned invalid data.') from None

    def start(self):
        return self._request('POST', '/v1/sessions')['session_id']

    def close(self, session_id):
        if not isinstance(session_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{32}", session_id):
            raise UIError("Invalid session reference.")
        return self._request("DELETE", "/v1/sessions/" + session_id)

    def ask(self, session_id, question):
        return self._request('POST', '/v1/chat', body={'session_id': session_id, 'question': question})

    def source(self, chunk_id):
        if not isinstance(chunk_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', chunk_id):
            raise UIError('Invalid source reference.')
        return self._request('GET', '/v1/sources/' + chunk_id)

    def confirm(self, confirmation_id):
        return self._request('POST', '/v1/escalations', body={'confirmation_id': confirmation_id, 'confirmed': True})

    def tickets(self):
        return self._request('GET', '/v1/escalations')['tickets']
