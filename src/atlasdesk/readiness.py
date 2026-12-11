"""Bounded best-effort dependency probes; not a generation or load test."""
import json
from datetime import date
from urllib.request import Request, build_opener, ProxyHandler
from atlasdesk.ollama import OLLAMA_BASE_URL, OLLAMA_MODEL, _NoRedirect
from atlasdesk.postgres import CURRENT


def database_ready(dsn, spec, tenants):
    import psycopg
    with psycopg.connect(dsn, connect_timeout=3) as conn:
        conn.execute('SET LOCAL statement_timeout = 2000')
        for tenant in tenants:
            ok, = conn.execute(CURRENT + '''
                SELECT EXISTS(SELECT 1 FROM current_revisions r JOIN ad_chunks c
                    USING(tenant_id,document_id,version))
                AND NOT EXISTS(SELECT 1 FROM current_revisions r
                    WHERE r.model_name <> %s OR r.model_revision <> %s)
                ''', (tenant, date.today(), spec.name, spec.revision)).fetchone()
            if not ok:
                return False
        return True


def ollama_ready(expected_prefix='359d7dd4bcda'):
    opener = build_opener(ProxyHandler({}), _NoRedirect())
    with opener.open(Request(OLLAMA_BASE_URL + '/api/tags'), timeout=3) as response:
        raw = response.read(1_000_001)
    if len(raw) > 1_000_000:
        return False
    models = json.loads(raw)['models']
    return any(m.get('name') == OLLAMA_MODEL and isinstance(m.get('digest'), str)
               and m['digest'].removeprefix('sha256:').startswith(expected_prefix) for m in models)


def demo_ready(dsn, spec, tenants):
    return database_ready(dsn, spec, tenants) and ollama_ready()
