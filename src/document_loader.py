"""Validate uploaded PDFs and extract their text page by page."""
from dataclasses import dataclass
from io import BytesIO

from pypdf import PdfReader

import config


class DocumentError(ValueError):
    """A problem with an uploaded file that the user can understand."""


@dataclass
class Page:
    source: str   # file name
    page: int     # 1-based position in the PDF
    text: str


def load_pdf(name: str, data: bytes) -> list[Page]:
    if not name.lower().endswith(".pdf"):
        raise DocumentError(f"{name}: only PDF files are supported.")
    if len(data) > config.MAX_FILE_MB * 1024 * 1024:
        raise DocumentError(f"{name}: larger than {config.MAX_FILE_MB} MB.")
    if b"%PDF" not in data[:1024]:
        raise DocumentError(f"{name}: this is not a valid PDF file.")

    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise DocumentError(f"{name}: the PDF is password protected.")
        pages = []
        for number, pdf_page in enumerate(reader.pages, start=1):
            text = (pdf_page.extract_text() or "").strip()
            if text:
                pages.append(Page(name, number, text))
    except DocumentError:
        raise
    except Exception as error:
        raise DocumentError(f"{name}: could not read the PDF ({error}).") from error

    if not pages:
        raise DocumentError(f"{name}: no text found. It may be a scanned PDF (OCR is not supported).")
    return pages
