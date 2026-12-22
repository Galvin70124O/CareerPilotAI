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


def test_resume_report_is_a_pdf_of_at_most_three_pages_with_every_section():
    response = post_report({"text": sample_text(), "is_resume": "1", "name": "cv.txt"})
    assert response.status_code == 200
    assert response.mimetype == "application/pdf"
    assert response.headers["Content-Disposition"] == 'attachment; filename="careerpilot-report.pdf"'
    assert response.data.startswith(b"%PDF")
    pages, text = pdf_text(response)
    assert 1 <= pages <= 3          # 11 pt text, so it can be read on a phone
    for section in ["CareerPilot AI report", "Resume: cv.txt", *PDF_SECTIONS, "91 out of 100", "Already working, 3 lines",
                    "4 checks with full marks",
                    "Learn machine learning with scikit-learn.", "Kaggle Learn: Intro to Machine Learning"]:
        assert section in text, section


# The open sections of the report, then the tools that also print
PDF_SECTIONS = ["Your route to Data Science", "Do this first", "Route", "Fix first", "Top 3 careers", "Notes on your resume",
                "Resume score", "Practice interviews"]


def headings(lines):
    """The section names in the order they appear, each on a line of its own."""
    return [name for line in lines for name in PDF_SECTIONS if line.startswith(name) and (name != "Route" or line == name)]


def test_the_pdf_has_the_pages_order_and_wording(monkeypatch):
    monkeypatch.setattr(app, "fetch_job_listings", lambda title, limit=5: [])
    page = unescape(app.app.test_client().post("/", data={"sample": "1"}).get_data(as_text=True))
    _, text = pdf_text(post_report({"text": sample_text(), "is_resume": "1", "name": "cv.txt"}))
    flat = " ".join(text.split())
    body = re.sub(r"</?mark>", "", page.split('<section class="report"')[1])
    on_page = [re.sub(r"<[^>]+>", "", title) for title in re.findall(r"<h[123][^>]*>(.*?)</h[123]>", body)]
    assert headings(on_page) == headings(text.splitlines()) == PDF_SECTIONS
    report = app.analyze(sample_text(), True)
    same = [report["first_step"]["text"], *(words for fact in report["summary"] for words in fact), report["fix"]["last"]]
    same += report["fix"]["prove"] + [reason for check in report["score_checks"]["lost"] for reason in check["why"]]
    same += [note["text"] for row in report["notes"] for note in row["notes"]] + [row["line"] for row in report["notes"]]
    same += [item["step"] for item in report["fix"]["learn"]] + [q["question"] for q in report["interview"]]
    for words in same:
        assert words in body and words in flat, words


def test_the_pdf_route_names_every_stop_with_its_state():
    _, text = pdf_text(post_report({"text": sample_text(), "is_resume": "1"}))
    route = text.split("Fix first")[0]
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
    assert report["first_step"]["text"] in flat
    assert all(title in flat and words in flat for title, words in report["summary"])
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
    assert "Download report" in form


def test_a_second_download_button_ends_the_report_and_sends_the_same_form(monkeypatch):
    # the same form, so a job ad or a compared version added on the page is in this PDF too
    monkeypatch.setattr(app, "fetch_job_listings", lambda title, limit=5: [])
    html = app.app.test_client().post("/", data={"sample": "1"}).get_data(as_text=True)
    assert html.count("Download report") == 2 and html.count('action="/report"') == 1 and "Download PDF" not in html
    end = html.split('data-card="jobs"')[1]
    assert '<button type="submit" class="btn btn-secondary" data-download form="report-form">' in end
    assert 'id="report-form" data-report-form' in html
    js = app.app.test_client().get("/static/js/app.js").get_data(as_text=True)
    assert "event.submitter" in js                  # the button that was pressed shows "Preparing PDF…"


def test_no_section_heading_ends_a_page_alone():
    titles = [*PDF_SECTIONS, "Fix these", "Already working", "Not proven yet", "Before you apply", "Match a job ad",
              "Compare versions"]
    texts = [sample_text(), *(text for text, _ in EDGE_CASES.values())]
    for text in texts:
        response = post_report({"text": text, "is_resume": "1", "name": "cv.txt"})
        for page in PdfReader(io.BytesIO(response.data)).pages:
            lines = [line for line in page.extract_text().splitlines() if line.strip() and "Page " not in line]
            assert not any(lines[-1].startswith(title) for title in titles), lines[-1]
