from pathlib import Path

import pytest
from reportlab.pdfgen import canvas

from atlasdesk.documents import chunk_pages, parse_pdf


def make_pdf(path: Path, second_page: str = "Accidental liquid damage is excluded."):
    pdf = canvas.Canvas(str(path), invariant=1)
    pdf.drawString(72, 750, "Manufacturing defects are covered for 24 months.")
    pdf.showPage()
    if second_page:
        pdf.drawString(72, 750, second_page)
    pdf.showPage()
    pdf.save()
    return path


@pytest.fixture
def pdf_path(tmp_path):
    return make_pdf(tmp_path / "warranty.pdf")


def read(path, tenant="northstar_a", version=3):
    return parse_pdf(path, tenant_id=tenant, document_id="warranty_001", version=version)


def test_parsing_preserves_pages_and_metadata(pdf_path):
    pages = read(pdf_path)
    assert [p.page_number for p in pages] == [1, 2]
    assert pages[1].text == "Accidental liquid damage is excluded."
    assert pages[1].tenant_id == "northstar_a"
    assert pages[1].document_id == "warranty_001"
    assert pages[1].version == 3
    assert pages[0].checksum == pages[1].checksum
    assert len(pages[0].checksum) == 64


def test_exact_spans_and_overlap(pdf_path):
    pages = read(pdf_path)
    chunks = chunk_pages(pages, chunk_size=20, overlap=5)
    for page in pages:
        current = [c for c in chunks if c.source == page]
        assert current[0].start == 0
        assert current[-1].end == len(page.text)
        for c in current:
            assert c.text == page.text[c.start:c.end]
            assert 0 < len(c.text) <= 20
        for previous, following in zip(current, current[1:]):
            assert previous.end - following.start == 5


def test_stable_ids_and_no_duplicates(pdf_path):
    first = chunk_pages(read(pdf_path), chunk_size=20, overlap=5)
    second = chunk_pages(read(pdf_path), chunk_size=20, overlap=5)
    ids = [c.chunk_id for c in first]
    assert ids == [c.chunk_id for c in second]
    assert len(set(ids)) == len(ids)


def test_tenant_and_version_change_ids(pdf_path):
    a = {c.chunk_id for c in chunk_pages(read(pdf_path))}
    b = {c.chunk_id for c in chunk_pages(read(pdf_path, tenant="northstar_b"))}
    old = {c.chunk_id for c in chunk_pages(read(pdf_path, version=2))}
    assert a.isdisjoint(b)
    assert a.isdisjoint(old)


def test_changed_pdf_changes_checksum_and_ids(pdf_path):
    before = read(pdf_path)
    make_pdf(pdf_path, "Accidental liquid damage is covered.")
    after = read(pdf_path)
    assert before[0].checksum != after[0].checksum
    assert {c.chunk_id for c in chunk_pages(before)}.isdisjoint(
        {c.chunk_id for c in chunk_pages(after)}
    )


@pytest.mark.parametrize("size,overlap", [(0, 0), (10, 10), (10, -1)])
def test_invalid_chunk_parameters(pdf_path, size, overlap):
    with pytest.raises(ValueError):
        chunk_pages(read(pdf_path), chunk_size=size, overlap=overlap)


def test_empty_page_is_explicit_failure(tmp_path):
    path = make_pdf(tmp_path / "empty.pdf", "")
    with pytest.raises(ValueError, match="Page 2"):
        read(path)


def test_malformed_pdf_is_explicit_failure(tmp_path):
    path = tmp_path / "invalid.pdf"
    path.write_bytes(b"not a pdf")
    with pytest.raises(ValueError, match="Cannot parse PDF"):
        read(path)


def test_invalid_metadata(pdf_path):
    with pytest.raises(ValueError, match="tenant_id"):
        read(pdf_path, tenant="")
