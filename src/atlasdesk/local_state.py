"""Bounded local demo state. SQLite transactions protect confirmed ticket writes.

Only trusted filesystem operators may access this database. No real PII expected.
"""
from contextlib import contextmanager
from pathlib import Path
from secrets import token_urlsafe
import sqlite3
from time import time
import json
from atlasdesk.escalation import Handoff, HandoffNotFound, Ticket


class StateCapacity(Exception):
    pass


class LocalState:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        # Exclusive creation with restrictive permissions; existing files must be private.
        if self.path.is_symlink():
            raise ValueError('State database cannot be a symlink')
        if not self.path.exists():
            self.path.touch(mode=0o600, exist_ok=False)
        if self.path.stat().st_mode & 0o077:
            raise ValueError('State database must be a private regular file')
        if not self.path.is_file():
            raise ValueError('State database must be a regular file')
        with self.transaction() as db:
            db.execute('''CREATE TABLE IF NOT EXISTS handoffs (
                id TEXT PRIMARY KEY, tenant TEXT NOT NULL, subject TEXT NOT NULL,
                question TEXT NOT NULL, reason TEXT NOT NULL, expires REAL NOT NULL,
                ticket_id TEXT UNIQUE, packet TEXT NOT NULL)''')
            db.execute('''CREATE TABLE IF NOT EXISTS audit (
                seq INTEGER PRIMARY KEY, at REAL NOT NULL, request_id TEXT NOT NULL,
                method TEXT NOT NULL, route TEXT NOT NULL, status INTEGER NOT NULL)''')

    @contextmanager
    def transaction(self):
        db = sqlite3.connect(self.path, timeout=3)
        try:
            db.execute('BEGIN IMMEDIATE')
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def audit(self, request_id, method, route, status):
        with self.transaction() as db:
            db.execute('INSERT INTO audit(at,request_id,method,route,status) VALUES(?,?,?,?,?)',
                       (time(), request_id, method, route, status))
            db.execute('DELETE FROM audit WHERE seq <= (SELECT MAX(seq)-10000 FROM audit)')


class PersistentEscalations:
    """Explicit consent, one pending draft per principal, restart-safe idempotency."""
    def __init__(self, auth, state, *, clock=time, capacity=1000):
        if type(capacity) is not int or capacity < 1:
            raise ValueError('Positive capacity required')
        self.auth, self.state, self.clock, self.capacity = auth, state, clock, capacity

    def propose(self, authorization, question, *, reason, source_ids=(), failure_reason=None):
        owner = self.auth.authenticate(authorization)
        if not isinstance(question, str) or not question.strip() or len(question)>1000:
            raise ValueError('Invalid question')
        if reason not in ('user_requested','insufficient_evidence'):
            raise ValueError('Invalid handoff reason')
        packet = json.dumps({'source_ids':list(source_ids), 'failure_reason':failure_reason})
        if len(packet)>2048:
            raise ValueError('Invalid evidence packet')
        now = self.clock()
        with self.state.transaction() as db:
            db.execute('DELETE FROM handoffs WHERE ticket_id IS NULL AND expires<=?', (now,))
            db.execute('DELETE FROM handoffs WHERE ticket_id IS NULL AND tenant=? AND subject=?', (owner.tenant_id,owner.subject))
            if db.execute('SELECT COUNT(*) FROM handoffs').fetchone()[0]>=self.capacity:
                raise StateCapacity('Ticket store full')
            ident = token_urlsafe(24)
            db.execute('INSERT INTO handoffs VALUES(?,?,?,?,?,?,NULL,?)',
                       (ident,owner.tenant_id,owner.subject,question,reason,now+300,packet))
        return Handoff(ident,question,reason)

    def confirm(self, authorization, confirmation_id, *, confirmed):
        owner = self.auth.authenticate(authorization)
        if confirmed is not True:
            raise ValueError('Explicit confirmation required')
        if not isinstance(confirmation_id,str) or len(confirmation_id)!=32:
            raise HandoffNotFound('Handoff not found')
        with self.state.transaction() as db:
            row = db.execute('SELECT question,reason,expires,ticket_id FROM handoffs WHERE id=? AND tenant=? AND subject=?',
                             (confirmation_id,owner.tenant_id,owner.subject)).fetchone()
            if row is None or (row[3] is None and row[2]<=self.clock()):
                raise HandoffNotFound('Handoff not found')
            question,reason,_,ticket_id = row
            if ticket_id is None:
                ticket_id = 'T-'+token_urlsafe(18)
                db.execute('UPDATE handoffs SET ticket_id=? WHERE id=?',(ticket_id,confirmation_id))
            return Ticket(ticket_id,question,reason)

    def list_tickets(self, authorization):
        owner = self.auth.authenticate(authorization)
        with self.state.transaction() as db:
            rows = db.execute('SELECT ticket_id,question,reason FROM handoffs WHERE tenant=? AND subject=? AND ticket_id IS NOT NULL ORDER BY rowid',(owner.tenant_id,owner.subject)).fetchall()
        return tuple(Ticket(*row) for row in rows)
