"""Download report (PDF)."""
import io
import re
from html import unescape

import pytest
from pypdf import PdfReader

import app
from features.report import latin1
from features.skills import KNOWN_SKILLS


def post_report(data):
    return app.app.test_client().post("/report", data=data)


def pdf_text(response):
    reader = PdfReader(io.BytesIO(response.data))
    return len(reader.pages), "\n".join(page.extract_text() for page in reader.pages)


def sample_text():
    with open(app.SAMPLE_RESUME_PATH, encoding="utf-8") as f:
        return f.read()


def test_resume_report_is_a_one_or_two_page_pdf_with_every_section():
    response = post_report({"text": sample_text(), "is_resume": "1", "name": "cv.txt"})
    assert response.status_code == 200
    assert response.mimetype == "application/pdf"
    assert response.headers["Content-Disposition"] == 'attachment; filename="careerpilot-report.pdf"'
    assert response.data.startswith(b"%PDF")
    pages, text = pdf_text(response)
    assert 1 <= pages <= 2
    for section in ["CareerPilot AI report", "Resume: cv.txt", *PDF_SECTIONS, "91 out of 100", "Fix first",
                    "Learn machine learning with scikit-learn.", "Kaggle Learn: Intro to Machine Learning"]:
        assert section in text, section


# The open sections of the report, then the tools that also print
PDF_SECTIONS = ["Your route to Data Science", "What closes the gap", "Top 3 careers", "Notes on your resume", "Resume score",
                "Practice interviews"]


def test_the_pdf_has_the_pages_order_and_wording(monkeypatch):
    monkeypatch.setattr(app, "fetch_job_listings", lambda title, limit=5: [])
    page = unescape(app.app.test_client().post("/", data={"sample": "1"}).get_data(as_text=True))
    _, text = pdf_text(post_report({"text": sample_text(), "is_resume": "1", "name": "cv.txt"}))
    flat = " ".join(text.split())
    body = page.split('<section class="report"')[1]
    for source in (body, flat):
        positions = [source.index(name) for name in PDF_SECTIONS]
        assert positions == sorted(positions)
    report = app.analyze(sample_text(), True)
    same = [report["match_line"], report["insights"]["readiness"]["facts"], report["closing"]["last"], *report["score_tips"]]
    same += [note["text"] for row in report["notes"] for note in row["notes"]] + [row["line"] for row in report["notes"]]
    same += [item["step"] for item in report["closing"]["learn"]] + [q["question"] for q in report["interview"]]
    for words in same:
        assert words in body and words in flat, words


def test_the_pdf_route_names_every_stop_with_its_state():
    _, text = pdf_text(post_report({"text": sample_text(), "is_resume": "1"}))
    route = text.split("What closes the gap")[0]
    for point in app.analyze(sample_text(), True)["route"]["points"]:
        assert re.search(rf"^{re.escape(point['name'])}\s*{point['state']}$", route, re.M), point["name"]


def test_the_dashes_to_missing_skills_have_gaps_you_can_see():
    # PDF lines have square ends, which add one line width to every dash: a gap must be wider than the line
    page = PdfReader(io.BytesIO(post_report({"text": sample_text(), "is_resume": "1"}).data)).pages[0]
    drawing = page.get_contents().get_data().decode("latin-1")
    before, *dashed = re.split(r"\[[\d.]+ ([\d.]+)\] [\d.]+ d", drawing)
    width = float(re.findall(r"([\d.]+) w\b", before)[-1])
    assert len(dashed) == 2 * 3                         # Machine Learning, R and the career
    assert all(float(gap) > 1.4 * width for gap in dashed[::2])


LINE = "- Responsible for {} work across every team"
EDGE_CASES = {
    "0 skills": ("Asha Rao\nExperience\n- Looked after the family garden\n", "cv.txt"),
    "46 skills": ("Asha Rao\nSkills\n" + ", ".join(list(KNOWN_SKILLS)[:46]) + "\nProjects\n"
                  + "\n".join(LINE.format(skill) for skill in list(KNOWN_SKILLS)[:46]), "cv.txt"),
    "long names": ("Skills\nPython, SQL\nProjects\n- Python " + "w" * 400 + "\n", "a_very_long_file_name_" * 12 + ".pdf"),
    "long career": ("victim advocate, crisis intervention, court accompaniment, domestic violence survivors", "cv.txt"),
}


@pytest.mark.parametrize("case", EDGE_CASES)
def test_the_pdf_fits_the_page_for_unusual_resumes(case):
    text, name = EDGE_CASES[case]
    response = post_report({"text": text, "is_resume": "1", "name": name})
    assert response.status_code == 200
    reader = PdfReader(io.BytesIO(response.data))
    right_edge = float(reader.pages[0].mediabox.width)
    for page in reader.pages:
        runs = []
        page.extract_text(visitor_text=lambda run, cm, tm, font, size: runs.append((run, tm[4], tm[5])))
        for run, x, y in runs:
            assert not run.strip() or (0 <= x < right_edge and y > 20), run     # starts on the page, above its edge
    report = app.analyze(text, True)
    flat = " ".join(" ".join(page.extract_text() for page in reader.pages).split())
    assert report["match_line"] in flat and report["insights"]["readiness"]["facts"] in flat
    for point in report["route"]["points"]:
        assert point["name"] in flat


def test_a_very_long_resume_prints_twenty_notes_and_says_how_many_are_left():
    text, name = EDGE_CASES["46 skills"]
    count = len(app.analyze(text, True)["notes"])
    assert count > 20
    assert f"{count - 20} more notes are on the page." in pdf_text(post_report({"text": text, "is_resume": "1"}))[1]


def test_typed_skills_report_has_no_resume_score():
    pages, text = pdf_text(post_report({"text": "java, spring, hibernate", "is_resume": "0"}))
    assert "Typed skills" in text and "Java Developer" in text
    assert "Resume score" not in text and "out of 100" not in text and "Notes on your resume" not in text


def test_report_links_to_courses():
    response = post_report({"text": "python, sql", "is_resume": "0"})
    assert b"/URI" in response.data                               # clickable course links


def test_report_rejects_bad_input():
    assert post_report({"text": ""}).status_code == 400
    assert post_report({"text": "x" * 100_001}).status_code == 400


def test_non_latin_characters_do_not_break_the_pdf():
    assert latin1("“Built…” → • ok") == '"Built..." -> - ok'
    response = post_report({"text": "• Built “tools” → Python, SQL… ✓ 日本語", "is_resume": "1", "name": "résumé.pdf"})
    assert response.status_code == 200 and response.data.startswith(b"%PDF")


def test_download_button_in_the_results_bar(monkeypatch):
    monkeypatch.setattr(app, "fetch_job_listings", lambda title, limit=5: [])
    html = app.app.test_client().post("/", data={"sample": "1"}).get_data(as_text=True)
    bar = html.split("data-compact-bar")[1].split('id="analyze-panel"')[0]
    form = re.search(r'<form method="POST" action="/report".*?</form>', bar, re.S).group(0)
    assert 'name="text"' in form and '<input type="hidden" name="is_resume" value="1">' in form
    assert "Download PDF" in form


def test_no_section_heading_ends_a_page_alone():
    headings = [*PDF_SECTIONS, "Fix first", "Readiness", "Other skills found", "Match a job ad", "Compare versions"]
    texts = [sample_text(), *(text for text, _ in EDGE_CASES.values())]
    for text in texts:
        response = post_report({"text": text, "is_resume": "1", "name": "cv.txt"})
        for page in PdfReader(io.BytesIO(response.data)).pages:
            lines = [line for line in page.extract_text().splitlines() if line.strip() and "Page " not in line]
            assert not any(lines[-1].startswith(h) for h in headings), lines[-1]
