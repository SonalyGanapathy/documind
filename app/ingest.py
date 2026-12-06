"""Document ingestion: extract text (with OCR fallback) and split it into chunks.

Supported formats:
  - PDF: text layer via pypdf; pages without a text layer are OCR'd with Tesseract
  - Images (PNG/JPG): OCR with Tesseract
  - Plain text and Markdown
"""

from __future__ import annotations

import logging
from io import BytesIO
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".txt", ".md"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}

# A PDF page with less extractable text than this is treated as scanned.
MIN_TEXT_CHARS = 20


class IngestionError(ValueError):
    """Raised when a file can't be ingested."""


# ---------- OCR (imported lazily so Tesseract is only needed when used) ----------


def ocr_image(data: bytes) -> str:
    import pytesseract
    from PIL import Image

    with Image.open(BytesIO(data)) as image:
        return pytesseract.image_to_string(image)


def ocr_pdf_page(data: bytes, page_index: int) -> str:
    import pytesseract
    from pdf2image import convert_from_bytes

    images = convert_from_bytes(data, dpi=300, first_page=page_index + 1, last_page=page_index + 1)
    return pytesseract.image_to_string(images[0]) if images else ""


# ---------- Text extraction ----------


def extract_pages(filename: str, data: bytes) -> list[tuple[int, str]]:
    """Return (page_number, text) pairs. Page numbers start at 1."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise IngestionError(
            f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    if ext == ".pdf":
        return _extract_pdf(data)
    if ext in IMAGE_EXTENSIONS:
        return [(1, ocr_image(data))]
    return [(1, data.decode("utf-8", errors="replace"))]


def _extract_pdf(data: bytes) -> list[tuple[int, str]]:
    try:
        reader = PdfReader(BytesIO(data))
    except Exception as exc:  # pypdf raises several exception types
        raise IngestionError(f"Could not read PDF: {exc}") from exc

    pages = []
    for index, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if len(text.strip()) < MIN_TEXT_CHARS:
            logger.info("Page %d has no text layer; running OCR", index + 1)
            text = ocr_pdf_page(data, index)
        pages.append((index + 1, text))
    return pages


# ---------- Chunking ----------


def chunk_pages(
    filename: str,
    pages: list[tuple[int, str]],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks: list[Document] = []
    for page_number, text in pages:
        for piece in splitter.split_text(text):
            if piece.strip():
                chunks.append(
                    Document(page_content=piece, metadata={"source": filename, "page": page_number})
                )
    return chunks


def ingest_file(
    filename: str, data: bytes, chunk_size: int = 1000, chunk_overlap: int = 150
) -> list[Document]:
    """Extract and chunk a file. Raises IngestionError if no text is found."""
    pages = extract_pages(filename, data)
    chunks = chunk_pages(filename, pages, chunk_size, chunk_overlap)
    if not chunks:
        raise IngestionError(f"No text could be extracted from '{filename}'.")
    return chunks
