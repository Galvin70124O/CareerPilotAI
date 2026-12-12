"""Limits and parsing in app.read_upload: PDF page cap, text cap (DOCX is added in the next commit)."""
import io

import pytest
from fpdf import FPDF
from pypdf import PdfReader
from werkzeug.datastructures import FileStorage

import app

RESUME_LINE = "Skills: Python, SQL, Flask. Projects: built a Flask app. Education: B.E. CSE. Experience: intern."


def storage(data, name):
    return FileStorage(stream=io.BytesIO(data), filename=name)


def pdf_with_pages(count):
    pdf = FPDF()
    for _ in range(count):
        pdf.add_page()
        pdf.set_font("Helvetica", size=10)
        pdf.multi_cell(0, 5, RESUME_LINE)
    return bytes(pdf.output())


def test_pdf_at_the_page_cap_is_read():
    text, error = app.read_upload(storage(pdf_with_pages(app.MAX_PDF_PAGES), "cv.pdf"))
    assert error == ""
    assert "Python" in text


def test_pdf_over_the_page_cap_is_refused_with_a_clear_message():
    text, error = app.read_upload(storage(pdf_with_pages(app.MAX_PDF_PAGES + 1), "cv.pdf"))
    assert text == ""
    assert error == app.TOO_LONG


def test_each_pdf_page_is_extracted_once(monkeypatch):
    calls = []
    original = PdfReader.pages.fget

    class CountingPage:
        def __init__(self, page):
            self.page = page

        def extract_text(self):
            calls.append(1)
            return self.page.extract_text()

        def get(self, key, default=None):
            return self.page.get(key, default)

    monkeypatch.setattr(PdfReader, "pages", property(lambda self: [CountingPage(p) for p in original(self)]))
    app.read_upload(storage(pdf_with_pages(3), "cv.pdf"))
    assert len(calls) == 3


def test_text_over_the_character_cap_is_refused():
    big = (RESUME_LINE + "\n") * (app.MAX_SIMULATE_TEXT // len(RESUME_LINE) + 5)
    text, error = app.read_upload(storage(big.encode(), "cv.txt"))
    assert (text, error) == ("", app.TOO_LONG)


# ---- DOCX ----
import zipfile

from docx import Document


def docx_bytes(build):
    document = Document()
    build(document)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_docx_text_in_tables_is_read_in_document_order():
    def build(doc):
        doc.add_paragraph("Alex Morgan")
        table = doc.add_table(rows=2, cols=2)
        table.cell(0, 0).text = "Skills"
        table.cell(0, 1).text = "Python, SQL"
        table.cell(1, 0).text = "Education"
        table.cell(1, 1).text = "B.E. CSE"
        doc.add_paragraph("Projects: Flask app")

    text = app.extract_text_from_resume(storage(docx_bytes(build), "cv.docx"))
    assert text.splitlines() == ["Alex Morgan", "Skills", "Python, SQL", "Education", "B.E. CSE", "Projects: Flask app"]


def test_docx_merged_and_nested_table_cells_are_read_once():
    def build(doc):
        table = doc.add_table(rows=2, cols=2)
        table.cell(0, 0).merge(table.cell(0, 1)).text = "Technical Skills"
        inner = table.cell(1, 0).add_table(rows=1, cols=1)
        inner.cell(0, 0).text = "Docker"
        table.cell(1, 1).text = "Kubernetes"

    text = app.extract_text_from_resume(storage(docx_bytes(build), "cv.docx"))
    assert text.count("Technical Skills") == 1
    assert "Docker" in text and "Kubernetes" in text


def test_docx_that_expands_too_much_is_refused():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", b"0" * (app.MAX_DOCX_UNZIPPED + 1))   # ~25 KB once compressed
    assert len(buffer.getvalue()) < 100_000
    assert app.read_upload(storage(buffer.getvalue(), "bomb.docx")) == ("", app.TOO_LONG)


def test_docx_with_too_many_entries_is_refused():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for number in range(app.MAX_DOCX_ENTRIES + 1):
            archive.writestr(f"f{number}.txt", b"x")
    assert app.read_upload(storage(buffer.getvalue(), "many.docx")) == ("", app.TOO_LONG)


def test_a_docx_that_is_not_a_zip_still_gets_the_could_not_open_message():
    text, error = app.read_upload(storage(b"not a zip", "fake.docx"))
    assert text == "" and "Could not open" in error


# --- audit fixes: work done per upload, not only bytes ---
import time


def test_docx_with_a_huge_grid_span_is_read_quickly():
    """A 1-line cell claiming gridSpan=10 million made python-docx build a 10-million-item tuple."""
    def build(doc):
        table = doc.add_table(rows=1, cols=2)
        table.cell(0, 0).text = "Skills Python"
        table.cell(0, 0)._tc.get_or_add_tcPr().get_or_add_gridSpan().val = 10_000_000
    start = time.monotonic()
    text, error = app.read_upload(storage(docx_bytes(build), "cv.docx"))
    assert time.monotonic() - start < 1
    assert "Python" in text or error     # read, or refused: never a hang


def test_docx_with_endless_empty_paragraphs_is_refused_early():
    def build(doc):
        for _ in range(app.MAX_DOCX_LINES + 1):
            doc.add_paragraph("")
    start = time.monotonic()
    text, error = app.read_upload(storage(docx_bytes(build), "cv.docx"))
    assert error == app.TOO_LONG
    assert time.monotonic() - start < 5


def heavy_pdf(pages, stream_bytes):
    """A tiny PDF whose `pages` pages all point at ONE big content stream: small file, slow to read."""
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
    writer = PdfWriter()
    font = writer._add_object(DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                                NameObject("/Subtype"): NameObject("/Type1"),
                                                NameObject("/BaseFont"): NameObject("/Helvetica")}))
    stream = DecodedStreamObject()
    unit = b"1 0 0 1 10 10 Tm\n"
    stream.set_data(b"BT /F1 12 Tf ET\n" + unit * (stream_bytes // len(unit)))
    contents = writer._add_object(stream.flate_encode())
    for _ in range(pages):
        page = writer.add_blank_page(612, 792)
        page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
        page[NameObject("/Contents")] = contents
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_pdf_with_a_huge_content_stream_is_refused_before_it_is_parsed():
    """5 KB file, 2 MB of drawing operators on each of 20 pages: took minutes to read."""
    data = heavy_pdf(pages=app.MAX_PDF_PAGES, stream_bytes=2_000_000)
    assert len(data) < 20_000
    start = time.monotonic()
    text, error = app.read_upload(storage(data, "cv.pdf"))
    assert error == app.TOO_LONG
    assert time.monotonic() - start < 3
