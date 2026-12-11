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

    monkeypatch.setattr(PdfReader, "pages", property(lambda self: [CountingPage(p) for p in original(self)]))
    app.read_upload(storage(pdf_with_pages(3), "cv.pdf"))
    assert len(calls) == 3


def test_text_over_the_character_cap_is_refused():
    big = (RESUME_LINE + "\n") * (app.MAX_SIMULATE_TEXT // len(RESUME_LINE) + 5)
    text, error = app.read_upload(storage(big.encode(), "cv.txt"))
    assert (text, error) == ("", app.TOO_LONG)
