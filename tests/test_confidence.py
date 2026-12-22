"""The "not sure" rule (features/confidence.py) and its banner on the page and in the PDF report."""
import io
import re

import pytest
from pypdf import PdfReader

import app
from features import confidence

TOP = [{"career": "Data Science", "label": "Data Science", "percent": 49, "band": "moderate"}]


def test_rule_is_off_until_a_threshold_is_set():
    assert confidence.NOT_SURE_BELOW is None     # set by hand after the real-resume evaluation, see MODEL_CARD.md
    assert confidence.is_not_sure(TOP, True) is False


def test_fires_below_the_threshold_only_for_uploaded_resumes(monkeypatch):
    monkeypatch.setattr(confidence, "NOT_SURE_BELOW", 50)
    assert confidence.is_not_sure(TOP, True) is True
    assert confidence.is_not_sure(TOP, False) is False          # typed skills: threshold was not measured for them
    assert confidence.is_not_sure([{**TOP[0], "percent": 50}], True) is False   # at the threshold = sure


def upload(monkeypatch, threshold):
    monkeypatch.setattr(confidence, "NOT_SURE_BELOW", threshold)
    monkeypatch.setattr(app, "fetch_job_listings", lambda title, limit=5: [])
    with open("tests/fixtures/good_resume.txt", "rb") as f:
        data = {"resume_file": (io.BytesIO(f.read()), "cv.txt")}
    return app.app.test_client().post("/", data=data, content_type="multipart/form-data").get_data(as_text=True)


def cards(html):
    return set(re.findall(r'data-card="(\w+)"', html))


def test_banner_shows_and_every_card_stays(monkeypatch):
    firm = upload(monkeypatch, None)
    unsure = upload(monkeypatch, 101)        # nothing can reach 101%, so the rule always fires
    assert 'data-not-sure' in unsure and "best guess" in unsure.lower()
    assert cards(unsure) == cards(firm)      # option (i): nothing is hidden, the banner is the only difference
    assert {"route", "closing", "careers", "notes", "score"} <= cards(unsure)


def test_banner_is_absent_when_the_rule_is_off_or_the_match_is_firm(monkeypatch):
    assert "data-not-sure" not in upload(monkeypatch, None)
    assert "data-not-sure" not in upload(monkeypatch, 1)


def test_banner_is_not_shown_for_typed_skills(monkeypatch):
    monkeypatch.setattr(confidence, "NOT_SURE_BELOW", 101)
    monkeypatch.setattr(app, "fetch_job_listings", lambda title, limit=5: [])
    html = app.app.test_client().post("/", data={"input_text": "python, sql, pandas"}).get_data(as_text=True)
    assert "data-not-sure" not in html


def test_pdf_report_carries_the_best_guess_line(monkeypatch):
    monkeypatch.setattr(confidence, "NOT_SURE_BELOW", 101)
    with open("tests/fixtures/good_resume.txt", encoding="utf-8") as f:
        text = f.read()
    response = app.app.test_client().post("/report", data={"text": text, "is_resume": "1"})
    pdf_text = "\n".join(page.extract_text() for page in PdfReader(io.BytesIO(response.data)).pages)
    assert "best guess" in pdf_text.lower()
    monkeypatch.setattr(confidence, "NOT_SURE_BELOW", None)
    response = app.app.test_client().post("/report", data={"text": text, "is_resume": "1"})
    pdf_text = "\n".join(page.extract_text() for page in PdfReader(io.BytesIO(response.data)).pages)
    assert "best guess" not in pdf_text.lower()
