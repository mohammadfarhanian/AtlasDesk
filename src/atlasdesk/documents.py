"""PDF extraction and traceable character-based chunks (learning increment)."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError


@dataclass(frozen=True)
class Page:
    tenant_id: str
    document_id: str
    version: int
    filename: str
    checksum: str
    page_number: int
    text: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source: Page
    start: int
    end: int
    text: str


def parse_pdf(path: Path, *, tenant_id: str, document_id: str, version: int) -> list[Page]:
    """Extract normalized page snapshots from one trusted synthetic file."""
    if not tenant_id.strip() or not document_id.strip() or version < 1:
        raise ValueError("tenant_id, document_id and positive version are required")

    path = Path(path)
    raw = path.read_bytes()
    checksum = sha256(raw).hexdigest()
    pages = []
    try:
        reader = PdfReader(BytesIO(raw))
        for number, page in enumerate(reader.pages, start=1):
            text = " ".join((page.extract_text() or "").split())
            if not text:
                raise ValueError(f"Page {number} has no extractable text")
            pages.append(Page(tenant_id, document_id, version, path.name, checksum, number, text))
    except PdfReadError as exc:
        raise ValueError(f"Cannot parse PDF: {path.name}") from exc
    if not pages:
        raise ValueError("PDF has no pages")
    return pages


def chunk_pages(pages: list[Page], *, chunk_size: int = 400, overlap: int = 60) -> list[Chunk]:
    """Split each page independently; offsets refer to normalized page text."""
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Require chunk_size > 0 and 0 <= overlap < chunk_size")

    chunks = []
    for page in pages:
        for start in range(0, len(page.text), chunk_size - overlap):
            end = min(start + chunk_size, len(page.text))
            text = page.text[start:end]
            identity = [page.tenant_id, page.document_id, page.version,
                        page.checksum, page.page_number, start, end, text]
            chunk_id = sha256(json.dumps(identity, ensure_ascii=False).encode("utf-8")).hexdigest()
            chunks.append(Chunk(chunk_id, page, start, end, text))
            if end == len(page.text):
                break
    return chunks
