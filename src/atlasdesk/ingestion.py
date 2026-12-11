"""Controlled local text ingestion. Not an untrusted public file-upload sandbox."""
from contextlib import closing
from datetime import date
from hashlib import sha256
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path
import os
import re
import sqlite3
import stat
from threading import Lock
from uuid import uuid4
from zipfile import ZipFile
from xml.etree import ElementTree as ET

from pypdf import PdfReader
from atlasdesk.documents import Page, chunk_pages
from atlasdesk.diagnostics import report_failure

MAX_FILE = 2 * 1024 * 1024
MAX_EXPANDED = 8 * 1024 * 1024
MAX_UNITS = 200
MAX_TEXT = 60_000
MAX_CHUNKS = 256
NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,119}')
IDENT = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}')
W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'


class InvalidDocument(ValueError):
    pass


class JobNotFound(Exception):
    pass


class IngestionBusy(Exception):
    pass


def _normalize(text):
    return ' '.join(text.split())


def _read_staged(root, tenant, filename):
    if not IDENT.fullmatch(tenant) or not NAME.fullmatch(filename):
        raise InvalidDocument('Invalid staged name')
    # The operator owns the staging root; do not follow symlinks for tenant or file.
    fd = os.open(Path(root) / tenant, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        f = os.open(filename, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
        with os.fdopen(f, 'rb') as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_FILE:
                raise InvalidDocument('Invalid staged file')
            raw = stream.read(MAX_FILE + 1)
    finally:
        os.close(fd)
    if not raw or len(raw) > MAX_FILE:
        raise InvalidDocument('Invalid file size')
    return raw


class _HTML(HTMLParser):
    BLOCK = {'p','div','li','h1','h2','h3','h4','h5','h6','tr','section','article','br','hr','blockquote','pre','td','th'}
    IGNORE = {'head','script','style','template','noscript','iframe','object','svg','canvas','textarea','select','button'}
    VOID = {'area','base','br','col','embed','hr','img','input','link','meta','param','source','track','wbr'}
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.units = []
        self.hidden = []

    def flush(self):
        text = _normalize(''.join(self.parts))
        if text:
            self.units.append(text)
        self.parts.clear()

    def handle_starttag(self, tag, attrs):
        if self.hidden:
            if tag not in self.VOID:
                self.hidden.append(tag)
            return
        attrs = dict(attrs)
        if tag in self.IGNORE or 'hidden' in attrs or attrs.get('aria-hidden') == 'true':
            if tag not in self.VOID:
                self.hidden.append(tag)
            return
        if tag in self.BLOCK:
            self.flush()

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in self.VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        if self.hidden:
            if tag in self.hidden:
                while self.hidden.pop() != tag:
                    pass
            return
        if tag in self.BLOCK:
            self.flush()

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def _docx(raw):
    with ZipFile(BytesIO(raw)) as z:
        entries = z.infolist()
        if len(entries) > 250 or sum(x.file_size for x in entries) > MAX_EXPANDED:
            raise InvalidDocument('DOCX archive limit')
        if len({x.filename for x in entries}) != len(entries) or any(x.flag_bits & 1 for x in entries):
            raise InvalidDocument('Invalid DOCX archive')
        if '[Content_Types].xml' not in z.namelist() or 'word/document.xml' not in z.namelist() or any('vbaproject' in x.filename.lower() for x in entries):
            raise InvalidDocument('Unsupported DOCX package')
        data = z.read('word/document.xml').decode('utf-8-sig')
        if '\x00' in data or re.search(r'<!\s*(DOCTYPE|ENTITY)', data, re.I):
            raise InvalidDocument('XML declarations not allowed')
        root = ET.fromstring(data)
        body = root.find(W+'body')
        if root.tag != W+'document' or body is None:
            raise InvalidDocument('Missing document body')
        # Reject changes/embedded objects rather than accidentally indexing deleted text.
        if any(node.tag in {W+x for x in ('ins','del','moveFrom','moveTo','altChunk','object','drawing','pict','sdt','fldSimple','instrText','vanish')} for node in body.iter()):
            raise InvalidDocument('Unsupported DOCX content')
        return [_normalize(''.join(n.text or '' if n.tag == W+'t' else ' ' for n in p.iter() if n.tag in {W+'t',W+'tab',W+'br'})) for p in body.iter(W+'p')]


def parse_staged(raw, filename, *, tenant_id, document_id, version):
    if not IDENT.fullmatch(tenant_id) or not IDENT.fullmatch(document_id) or not NAME.fullmatch(filename) or type(version) is not int or not 1 <= version <= 2_147_483_647:
        raise InvalidDocument('Invalid document identity')
    if not isinstance(raw, bytes) or not 0 < len(raw) <= MAX_FILE:
        raise InvalidDocument('Invalid file size')
    suffix = Path(filename).suffix.lower()
    try:
        if suffix == '.pdf':
            if not raw.startswith(b'%PDF-'):
                raise InvalidDocument('Invalid PDF signature')
            reader = PdfReader(BytesIO(raw), strict=True)
            if reader.is_encrypted or not 1 <= len(reader.pages) <= MAX_UNITS:
                raise InvalidDocument('Unsupported PDF')
            units = []
            for page in reader.pages:
                text = _normalize(page.extract_text() or '')
                if not text:
                    raise InvalidDocument('Empty PDF page')
                units.append(text)
                if sum(map(len, units)) > MAX_TEXT:
                    raise InvalidDocument('Text limit')
        elif suffix == '.docx':
            units = [u for u in _docx(raw) if u]
        elif suffix in {'.html','.htm'}:
            data = raw.decode('utf-8-sig')
            if '\x00' in data or not re.search(r'<\s*(?:!doctype\s+html|html|body|p|div|h[1-6]|article|section|table)\b', data, re.I):
                raise InvalidDocument('Expected HTML markup')
            parser = _HTML(); parser.feed(data); parser.close(); parser.flush()
            units = parser.units
        else:
            raise InvalidDocument('Unsupported file type')
    except InvalidDocument:
        raise
    except Exception:
        raise InvalidDocument('Cannot parse document') from None
    if not 1 <= len(units) <= MAX_UNITS or sum(map(len,units)) > MAX_TEXT or any('\x00' in u for u in units):
        raise InvalidDocument('Empty document or text limit')
    digest = sha256(raw).hexdigest()
    return [Page(tenant_id,document_id,version,filename,digest,i,text) for i,text in enumerate(units,1)]


class IngestionService:
    """Synchronous trusted staging jobs; durable status, no remote URL fetching."""
    def __init__(self, root, jobs_path, store, embedder_factory):
        self.root = Path(root).resolve(strict=True)
        self.jobs_path = Path(jobs_path)
        self.store = store
        self.embedder_factory = embedder_factory
        self.lock = Lock()
        with closing(sqlite3.connect(self.jobs_path)) as db, db:
            db.execute('''CREATE TABLE IF NOT EXISTS jobs (job_id TEXT PRIMARY KEY,
              tenant TEXT NOT NULL, document_id TEXT NOT NULL, version INTEGER NOT NULL,
              effective_from TEXT NOT NULL, filename TEXT NOT NULL, status TEXT NOT NULL,
              checksum TEXT, units INTEGER, chunks INTEGER, error TEXT)''')

    def get(self, tenant, job_id):
        with closing(sqlite3.connect(self.jobs_path)) as db, db:
            db.row_factory = sqlite3.Row
            row = db.execute('SELECT * FROM jobs WHERE tenant=? AND job_id=?',(tenant,job_id)).fetchone()
        if row is None:
            raise JobNotFound()
        return {k: row[k] for k in row.keys() if k != 'tenant'}

    def mark_interrupted(self, tenant: str, job_id: str, *, confirm_offline: bool) -> dict:
        """Record an operator-confirmed interrupted job, not a proven rollback.

        The caller must stop ALL writers sharing the jobs DB first. The instance
        lock only protects against concurrent operations in this service instance.
        Never infer PostgreSQL commit status from the SQLite record.
        """
        if confirm_offline is not True:
            raise InvalidDocument('Offline operator confirmation required')
        if not self.lock.acquire(blocking=False):
            raise IngestionBusy()
        try:
            with closing(sqlite3.connect(self.jobs_path)) as db, db:
                db.execute('BEGIN IMMEDIATE')
                row = db.execute('SELECT status FROM jobs WHERE tenant=? AND job_id=?',
                                 (tenant, job_id)).fetchone()
                if row is None:
                    raise JobNotFound()
                if row[0] == 'interrupted':
                    # Idempotent operator retry; no new state transition.
                    pass
                elif row[0] == 'processing':
                    db.execute("UPDATE jobs SET status='interrupted', error='index_commit_unknown' "
                               "WHERE tenant=? AND job_id=? AND status='processing'", (tenant, job_id))
                else:
                    raise InvalidDocument('Only processing jobs can be marked interrupted')
            return self.get(tenant, job_id)
        finally:
            self.lock.release()

    def run(self, tenant, filename, document_id, version, effective_from):
        if not IDENT.fullmatch(tenant) or not IDENT.fullmatch(document_id) or not NAME.fullmatch(filename) or type(version) is not int or not 1 <= version <= 2_147_483_647 or type(effective_from) is not date:
            raise InvalidDocument('Invalid job metadata')
        if not self.lock.acquire(blocking=False):
            raise IngestionBusy()
        try:
            job = uuid4().hex
            with closing(sqlite3.connect(self.jobs_path)) as db, db:
                db.execute('BEGIN IMMEDIATE')
                if db.execute('SELECT count(*) FROM jobs').fetchone()[0] >= 1000:
                    raise IngestionBusy()
                db.execute('INSERT INTO jobs VALUES (?,?,?,?,?,?,?,NULL,NULL,NULL,NULL)', (job,tenant,document_id,version,effective_from.isoformat(),filename,'processing'))
            digest = count = n = None
            try:
                raw = _read_staged(self.root,tenant,filename)
                pages = parse_staged(raw,filename,tenant_id=tenant,document_id=document_id,version=version)
                digest = pages[0].checksum
                count = len(pages)
                chunks = chunk_pages(pages)
                if len(chunks) > MAX_CHUNKS:
                    raise InvalidDocument('Chunk limit')
            except (InvalidDocument, OSError):
                status, error = 'failed', 'invalid_or_unavailable_file'
                report_failure('ingestion', 'invalid_or_unavailable_file')
            except Exception:
                # Backend errors may include document text or a DSN. Log only the category.
                status, error = 'failed', 'indexing_failed'
                report_failure('ingestion', 'indexing_failed')
            else:
                try:
                    n = self.store.index_revision(
                        chunks, tenant_id=tenant, effective_from=effective_from,
                        embedder=self.embedder_factory(),
                    )
                    status, error = 'indexed', None
                except Exception:
                    # A storage/embedding failure (including OSError) is not a bad file.
                    status, error = 'failed', 'indexing_failed'
                    report_failure('ingestion', 'indexing_failed')
            with closing(sqlite3.connect(self.jobs_path)) as db, db:
                db.execute('UPDATE jobs SET status=?,checksum=?,units=?,chunks=?,error=? WHERE job_id=?',(status,digest,count,n,error,job))
            return self.get(tenant,job)
        finally:
            self.lock.release()
