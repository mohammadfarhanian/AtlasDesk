"""Synthetic/demo bearer identities and a trusted application access boundary.

This is not an HTTP endpoint, an enterprise identity provider, or database RLS.
The server owns token bindings, retrieval configuration and the effective date.
"""
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from hmac import compare_digest
import re
from typing import Mapping

from atlasdesk.advanced import retrieve

_TOKEN = re.compile(r'[A-Za-z0-9_-]{43,128}')
_DIGEST = re.compile(r'[0-9a-f]{64}')


class AuthenticationError(Exception):
    pass


class SourceNotFound(Exception):
    pass


@dataclass(frozen=True)
class Principal:
    subject: str
    tenant_id: str


def token_digest(token: str) -> str:
    if not isinstance(token, str) or not _TOKEN.fullmatch(token):
        raise ValueError('Expected an opaque URL-safe high-entropy token')
    return sha256(token.encode('ascii')).hexdigest()


class TokenAuthenticator:
    """Server-owned digest-to-principal registry; provision random 32-byte tokens."""
    def __init__(self, bindings: Mapping[str, Principal]):
        if not bindings:
            raise ValueError('Empty credential registry')
        self._bindings = tuple(bindings.items())
        for digest, principal in self._bindings:
            if (not isinstance(digest, str) or not _DIGEST.fullmatch(digest)
                    or not isinstance(principal, Principal)
                    or not isinstance(principal.subject, str) or not principal.subject.strip()
                    or not isinstance(principal.tenant_id, str) or not principal.tenant_id.strip()):
                raise ValueError('Invalid credential registry')

    def authenticate(self, authorization: str | None) -> Principal:
        if not isinstance(authorization, str) or not authorization.startswith('Bearer '):
            raise AuthenticationError('Authentication required')
        try:
            digest = token_digest(authorization[7:])
        except ValueError:
            raise AuthenticationError('Authentication required') from None
        principal = None
        for key, candidate in self._bindings:
            if compare_digest(key, digest):
                principal = candidate
        if principal is None:
            raise AuthenticationError('Authentication required')
        return principal


class AuthorizedKnowledge:
    """Only a trusted server constructs this service. No tenant from request data."""
    def __init__(self, store, authenticator, embedder, *, scorer=None, clock=date.today):
        self._store = store
        self._auth = authenticator
        self._embedder = embedder
        self._scorer = scorer
        self._clock = clock

    def search(self, authorization: str | None, question: str):
        principal = self._auth.authenticate(authorization)
        hits = retrieve(self._store, question, tenant_id=principal.tenant_id,
                        as_of=self._clock(), embedder=self._embedder, strategy='hybrid',
                        candidate_k=20, k=5, scorer=self._scorer)
        if any(h.chunk.source.tenant_id != principal.tenant_id for h in hits):
            raise RuntimeError('Ineligible search result')
        return hits

    def source(self, authorization: str | None, chunk_id: str):
        principal = self._auth.authenticate(authorization)
        # Unknown, unauthorized and no-longer-current IDs have the same outcome.
        if not isinstance(chunk_id, str) or not _DIGEST.fullmatch(chunk_id):
            raise SourceNotFound('Source not found')
        chunk = self._store.get_source(chunk_id, tenant_id=principal.tenant_id,
                                       as_of=self._clock())
        if chunk is None or chunk.source.tenant_id != principal.tenant_id or chunk.chunk_id != chunk_id:
            raise SourceNotFound('Source not found')
        return chunk
