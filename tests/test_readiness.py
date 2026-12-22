"""features/readiness.py: verdict, next step, low-information warning; and the page / PDF / top 3."""
import io
import re

import numpy as np
import pytest
from pypdf import PdfReader

import app
from features.evidence import CLAIMED, COURSEWORK, PROVEN
from features.readiness import (CLOSE_GAP, NOT_READY, ONE_PROJECT, READY, first_step, low_information, readiness,
                                summary)

# Data Science key skills: python, machine learning, sql, r, visualization, data analysis, statistics, tableau
DS = {"career": "Data Science", "label": "Data Science", "band": "moderate"}
ALL_DS = ["python", "machine learning", "sql", "r", "visualization", "data analysis", "statistics", "tableau"]


def with_band(band):
    return {**DS, "band": band}


def test_ready_to_apply_needs_a_good_match_and_three_proven_skills():
    result = readiness(DS, {"python": PROVEN, "sql": PROVEN, "tableau": PROVEN, "statistics": CLAIMED})
    assert result["level"] == READY
    assert (result["proven"], result["have"], result["total"]) == (3, 4, 8)
    # strong enough already: the one thing left is the first missing skill, not a list of them
    assert result["next_step"] == "Learn Machine Learning. It is a key skill for Data Science and missing from your resume."


def test_nothing_missing_asks_for_proof_and_nothing_unproven_leaves_no_step():
    nearly = {**dict.fromkeys(ALL_DS, PROVEN), "r": CLAIMED, "sql": COURSEWORK}
    assert readiness(DS, nearly)["next_step"] == "Use SQL in one project, so it is proven."      # coursework first
    assert readiness(DS, dict.fromkeys(ALL_DS, PROVEN))["next_step"] is None


def test_one_project_away_names_the_skills_to_prove_coursework_first():
    result = readiness(with_band("strong"), {"python": PROVEN, "sql": CLAIMED, "statistics": COURSEWORK})
    assert result["level"] == ONE_PROJECT
    assert result["next_step"] == "Use Statistics and SQL in one project, so they are proven."


def test_one_project_away_with_one_skill_to_prove():
    result = readiness(DS, {"python": PROVEN, "sql": PROVEN, "tableau": CLAIMED})
    assert result["level"] == ONE_PROJECT
    assert result["next_step"] == "Use Tableau in one project, so it is proven."


def test_not_ready_with_too_few_key_skills_names_one_skill_to_learn():
    result = readiness(with_band("strong"), {"python": PROVEN, "sql": PROVEN})
    assert result["level"] == NOT_READY
    assert result["next_step"] == "Learn Machine Learning. It is a key skill for Data Science and missing from your resume."


def test_not_ready_with_a_weak_match_even_with_proven_skills():
    result = readiness(with_band("weak"), {"python": PROVEN, "sql": PROVEN, "tableau": PROVEN, "r": PROVEN})
    assert result["level"] == NOT_READY
    assert result["next_step"] == ("Build one project that uses Python, SQL and R, then list it under Projects "
                                   "so the resume reads clearly as Data Science.")


def test_no_verdict_mentions_a_time_estimate():
    for band in ["strong", "weak"]:
        for skills in [{}, {"python": CLAIMED, "sql": CLAIMED, "r": CLAIMED}]:
            text = str(readiness(with_band(band), skills))
            assert "week" not in text and "month" not in text and "day" not in text


def careers(first, second):
    return [{"label": "Data Science", "percent": first}, {"label": "Python Developer", "percent": second},
            {"label": "Database", "percent": 3}]


def test_low_information_warning_when_the_top_two_are_close():
    warning = low_information(careers(34, 30), "SKILLS\nPython, SQL\n")
    assert warning["missing_sections"] == ["Projects", "Experience", "Education"]
    assert warning["message"] == ("Your top two matches are close: Data Science at 34%, Python Developer at 30%. This "
                                  "resume doesn't separate them yet. Add Projects, Experience and Education sections "
                                  "with specific details.")


def test_low_information_warning_with_one_missing_section():
    text = "EDUCATION\nB.Sc\nSKILLS\nPython\nEXPERIENCE\nAnalyst\n"
    assert "Add a Projects section with specific details." in low_information(careers(40, 35), text)["message"]


def test_a_skills_label_line_counts_as_a_skills_section():
    text = "Kiran\nSkills: Excel, accounting, Tally, sales, customer service\n"
    assert low_information(careers(48, 46), text)["missing_sections"] == ["Projects", "Experience", "Education"]


def test_no_low_information_warning_when_the_top_two_are_far_apart():
    assert low_information(careers(60, 60 - CLOSE_GAP), "SKILLS\nPython\n") is None
    assert low_information(careers(70, 20), "SKILLS\nPython\n") is None


# --- the page, the PDF, and the top 3 ----------------------------------------------

FRESHER = open("tests/fixtures/good_resume.txt", encoding="utf-8").read()


def post(data, monkeypatch):
    monkeypatch.setattr(app, "fetch_job_listings", lambda title, limit=5: [])
    return app.app.test_client().post("/", data=data, content_type="multipart/form-data").get_data(as_text=True)


def test_an_uploaded_resume_shows_its_first_step_and_evidence_tags(monkeypatch):
    html = post({"resume_file": (io.BytesIO(FRESHER.encode()), "cv.txt")}, monkeypatch)
    top = html.split('id="first-title"')[1].split('class="jump"')[0]
    assert "data-first-step>Learn R. It is a key skill for Data Science and missing from your resume.</p>" in top
    # the levels are named in the comparison table, so their rule is explained there
    assert "How readiness is decided" in html.split('data-card="compare"')[1].split('data-card="interview"')[0]
    states = re.findall(r'<span class="stop-state">(\w+)</span>', html)
    assert {"Proven", "Claimed", "Missing"} <= set(states)
    assert "week" not in top


def test_typed_skills_show_no_evidence_tags_or_warning(monkeypatch):
    html = post({"input_text": "python, sql, statistics"}, monkeypatch)
    assert "Strongest skills" not in html and "<dt>Skills found</dt>" in html and 'class="board-note"' not in html
    states = set(re.findall(r'<span class="stop-state">([^<]+)</span>', html))
    assert states == {"Start", "Typed", "Missing", "Top match"}
    assert "Upload a resume to see which skills it proves" in html.split('data-card="route"')[1].split('data-card="fix"')[0]


# --- the top of the report: "Do this first", then a summary that states facts ----------------

def top_of_report(tags, percent=49, band="moderate"):
    gap = {"have": [s for s in ALL_DS if s in tags], "missing": [s for s in ALL_DS if s not in tags], "total": 8}
    top = {**DS, "percent": percent, "band": band}
    return summary(top, gap, {"evidence": tags, "readiness": readiness(top, tags)})


@pytest.mark.parametrize("tags, facts", [
    ({"python": PROVEN, "sql": PROVEN, "tableau": PROVEN, "statistics": COURSEWORK, "visualization": CLAIMED,
      "data analysis": CLAIMED},
     [("49% match, moderate", "6 of 8 key skills found"), ("Strongest skills", "Python, SQL, Tableau"),
      ("Missing skills", "Machine Learning, R")]),
    (dict.fromkeys(ALL_DS, PROVEN),
     [("49% match, moderate", "8 of 8 key skills found"), ("Strongest skills", "Python, Machine Learning, SQL and 5 more"),
      ("Missing skills", "None")]),
    ({"python": CLAIMED, "sql": COURSEWORK},                                    # found, but nothing proves them
     [("49% match, moderate", "2 of 8 key skills found"), ("Strongest skills", "SQL, Python. None proven yet."),
      ("Missing skills", "Machine Learning, R, Visualization and 3 more")]),
    ({}, [("49% match, moderate", "0 of 8 key skills found"), ("Strongest skills", "None found yet"),
          ("Missing skills", "Python, Machine Learning, SQL and 5 more")]),
])
def test_the_summary_states_the_match_the_strongest_and_the_missing_skills(tags, facts):
    assert top_of_report(tags) == facts


def test_typed_skills_are_called_found_not_strongest():
    gap = {"have": ["python"], "missing": ["sql"], "total": 2}
    assert summary({"percent": 20, "band": "weak"}, gap, None) == [
        ("20% match, weak", "1 of 2 key skills found"), ("Skills found", "Python"), ("Missing skills", "SQL")]


SCORE = {"total": 88, "tips": ["Add numbers that show results."]}


def test_do_this_first_is_the_readiness_step_and_links_to_the_fixes():
    tags = {"python": PROVEN, "sql": PROVEN, "tableau": PROVEN}
    step = first_step(DS, {"have": list(tags), "missing": ["r"]}, {"readiness": readiness(DS, tags)}, SCORE)
    assert step["text"].startswith("Learn Machine Learning.") and step["target"] == "fix-first"


def test_do_this_first_for_a_weak_match_points_at_the_matches_not_at_a_skill_to_learn():
    tags = {"python": PROVEN, "sql": PROVEN, "tableau": PROVEN}
    weak = with_band("weak")
    step = first_step(weak, {"have": list(tags), "missing": ["r"]}, {"readiness": readiness(weak, tags)}, SCORE)
    assert step["text"].startswith("Build one project") and (step["link"], step["target"]) == ("See your matches", "careers")


def test_do_this_first_falls_back_to_the_score_when_every_key_skill_is_proven():
    tags = dict.fromkeys(ALL_DS, PROVEN)
    step = first_step(DS, {"have": ALL_DS, "missing": []}, {"readiness": readiness(DS, tags)}, SCORE)
    assert (step["text"], step["target"]) == ("Add numbers that show results.", "score")
    step = first_step(DS, {"have": ALL_DS, "missing": []}, {"readiness": readiness(DS, tags)}, {"total": 100, "tips": ["Tailor it."]})
    assert (step["link"], step["target"]) == ("Match a job ad", "tools")      # full marks: the score has nothing to add


def test_do_this_first_for_typed_skills():
    step = first_step(DS, {"have": ["python"], "missing": ["sql", "r"]}, None, None)
    assert step["text"] == "Learn SQL. It is a key skill for Data Science and missing from your list."
    step = first_step(DS, {"have": ALL_DS, "missing": []}, None, None)
    assert step["text"].startswith("Upload your resume") and step["target"] is None      # nothing to learn: go home


def test_the_first_row_of_fix_first_is_what_do_this_first_says(monkeypatch):
    few_proven = "Asha\nSkills\nPython, SQL, Tableau, Statistics, Machine learning\nEducation\nB.Sc Data Science\n"
    for text, step, row in [(FRESHER, "Learn R.", "R"),
                            (few_proven, "Use Python, Machine Learning and SQL in one project", "Not proven yet")]:
        html = post({"resume_file": (io.BytesIO(text.encode()), "cv.txt")}, monkeypatch)
        assert f"data-first-step>{step}" in html
        fix = html.split('data-card="fix"')[1].split("</section>")[0]
        assert re.findall(r"<h3>([^<]+)</h3>", fix)[0] == row and fix.count("Not proven yet") == 1
        pdf = app.app.test_client().post("/report", data={"text": text, "is_resume": "1"})
        printed = "\n".join(page.extract_text() for page in PdfReader(io.BytesIO(pdf.data)).pages)
        assert printed.split("\nFix first\n")[1].splitlines()[0] == row and printed.count("Not proven yet") == 1


def test_the_page_and_the_pdf_never_tell_anyone_to_apply(monkeypatch):
    weak = "Asha\nExperience\n- Looked after the garden\nSkills\nCooking\n"
    few_proven = "Asha\nSkills\nPython, SQL, Tableau, Statistics, Machine learning\nEducation\nB.Sc Data Science\n"
    seen = set()
    for text in [FRESHER, few_proven, weak]:
        seen.add(app.analyze(text, True)["insights"]["readiness"]["level"])
        html = post({"resume_file": (io.BytesIO(text.encode()), "cv.txt")}, monkeypatch)
        pdf = app.app.test_client().post("/report", data={"text": text, "is_resume": "1", "compare_text": FRESHER})
        printed = " ".join(" ".join(page.extract_text() for page in PdfReader(io.BytesIO(pdf.data)).pages).split())
        for shown in (html, printed):
            assert "Do this first" in shown
            assert not re.search(r"ready to apply|worth applying|not ready", shown, re.I)
    assert seen == {READY, ONE_PROJECT, NOT_READY}      # all three levels were rendered


def test_the_top_3_is_still_the_classifier_alone():
    # evidence and readiness are display only: the top 3 is exactly the classifier's order
    probabilities = app.model.predict_proba([FRESHER])[0]
    classifier_top = [app.model.classes_[i] for i in np.argsort(probabilities)[::-1][:3]]
    assert [item["career"] for item in app.predict_top_careers(FRESHER)] == classifier_top


def test_the_pdf_has_strongest_skills_and_tags_for_a_resume_only():
    client = app.app.test_client()
    resume = client.post("/report", data={"text": FRESHER, "is_resume": "1", "name": "cv.txt"})
    text = "\n".join(page.extract_text() for page in PdfReader(io.BytesIO(resume.data)).pages)
    assert re.search(r"Strongest skills\n.+\nMissing skills\nR\n", text)
    assert re.search(r"Python\s*Proven", text) and re.search(r"R\s*Missing", text)
    typed = client.post("/report", data={"text": "python, sql", "is_resume": "0"})
    typed_text = "\n".join(page.extract_text() for page in PdfReader(io.BytesIO(typed.data)).pages)
    assert "Strongest" not in typed_text and "Proven" not in typed_text and re.search(r"Python\s*Typed", typed_text)
