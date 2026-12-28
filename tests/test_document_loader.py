from io import BytesIO

import pytest
from pypdf import PdfWriter
from reportlab.pdfgen import canvas

from src.document_loader import DocumentError, load_pdf
from src.text_chunker import chunk_pages


def make_pdf(pages):
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer)
    for text in pages:
        pdf.drawString(50, 750, text)
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def test_extracts_text_with_page_numbers():
    pages = load_pdf("a.pdf", make_pdf(["first page", "second page"]))
    assert [(p.page, p.text) for p in pages] == [(1, "first page"), (2, "second page")]
    assert [c.page for c in chunk_pages(pages)] == [1, 2]


@pytest.mark.parametrize("name,data", [("a.txt", b"%PDF"), ("a.pdf", b"hello"), ("a.pdf", b"%PDF-broken")])
def test_rejects_bad_files(name, data):
    with pytest.raises(DocumentError):
        load_pdf(name, data)


def test_rejects_pdf_without_text():
    writer, buffer = PdfWriter(), BytesIO()
    writer.add_blank_page(width=200, height=200)
    writer.write(buffer)
    with pytest.raises(DocumentError, match="no text"):
        load_pdf("blank.pdf", buffer.getvalue())
