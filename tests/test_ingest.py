from io import BytesIO

import pytest
from pypdf import PdfWriter

from app import ingest
from app.ingest import IngestionError, chunk_pages, extract_pages, ingest_file


def blank_pdf(pages: int = 1) -> bytes:
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=612, height=792)
    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_text_file_is_chunked_with_metadata():
    text = ("Paragraph about leave policy. " * 50 + "\n\n") * 4
    chunks = ingest_file("handbook.txt", text.encode(), chunk_size=500, chunk_overlap=50)

    assert len(chunks) > 1
    assert all(len(c.page_content) <= 500 for c in chunks)
    assert all(c.metadata == {"source": "handbook.txt", "page": 1} for c in chunks)


def test_unsupported_extension_is_rejected():
    with pytest.raises(IngestionError, match="Unsupported file type"):
        extract_pages("data.xlsx", b"whatever")


def test_scanned_pdf_pages_fall_back_to_ocr(monkeypatch):
    ocr_calls = []

    def fake_ocr(data, page_index):
        ocr_calls.append(page_index)
        return f"Scanned invoice text on page {page_index + 1}"

    monkeypatch.setattr(ingest, "ocr_pdf_page", fake_ocr)

    pages = extract_pages("scan.pdf", blank_pdf(pages=2))

    assert ocr_calls == [0, 1]
    assert pages == [(1, "Scanned invoice text on page 1"), (2, "Scanned invoice text on page 2")]


def test_images_use_ocr(monkeypatch):
    monkeypatch.setattr(ingest, "ocr_image", lambda data: "Receipt total 450")

    assert extract_pages("receipt.PNG", b"fake-bytes") == [(1, "Receipt total 450")]


def test_corrupt_pdf_raises_ingestion_error():
    with pytest.raises(IngestionError, match="Could not read PDF"):
        extract_pages("broken.pdf", b"not a pdf")


def test_empty_document_raises(monkeypatch):
    monkeypatch.setattr(ingest, "ocr_pdf_page", lambda data, i: "")

    with pytest.raises(IngestionError, match="No text"):
        ingest_file("empty.pdf", blank_pdf())


def test_page_numbers_are_preserved():
    chunks = chunk_pages("doc.pdf", [(1, "First page text."), (2, "Second page text.")])

    assert [c.metadata["page"] for c in chunks] == [1, 2]
