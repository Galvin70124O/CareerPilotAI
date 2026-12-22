"""Notes beside the resume's own lines (features/notes.py)."""
import io

import app
from features.evidence import evidence_tags
from features.notes import highlighted, resume_notes
from features.roadmap import build_roadmap
from features.skills import analyze_skill_gap

RESUME = """Asha Rao
asha@example.com | github.com/asha

Skills
Python, SQL, Tableau

Projects
- Built a sales dashboard in Tableau for 40 store managers
- Responsible for the weekly SQL reports
- Clustered 50,000 customers with scikit-learn
- Python scripts
"""


def notes_for(text, career="Data Science"):
    gap = analyze_skill_gap(career, text)
    return resume_notes(app.model.named_steps["tfidf"], text, gap, evidence_tags(text, gap["have"]),
                        build_roadmap(career, text))


def kinds(notes, part):
    return [n["kind"] for item in notes if part in item["line"] for n in item["notes"]]


def test_a_proven_key_skill_is_noted_on_the_line_that_proves_it():
    item = next(i for i in notes_for(RESUME) if "dashboard" in i["line"])
    assert item["section"] == "Projects"
    assert item["line"] == "Built a sales dashboard in Tableau for 40 store managers"     # no bullet
    assert item["notes"] == [{"kind": "proven", "text": "Proves Tableau."}] and not item["fix"]


def test_a_line_with_anything_to_fix_goes_under_fix_these_with_all_its_notes():
    fix = {item["line"]: item["fix"] for item in notes_for(RESUME)}
    assert fix["Responsible for the weekly SQL reports"]           # proves SQL, but opens weakly and has no number
    assert fix["Clustered 50,000 customers with scikit-learn"] and not fix["Python scripts"]


def marked(line, *skills):
    return [part["text"] for part in highlighted(line, skills) if part["hit"]]


def test_the_exact_skill_is_marked_in_the_line_as_it_is_written():
    assert marked("Wrote SQL queries in MS Excel", "sql", "excel") == ["SQL", "Excel"]
    assert marked("Built the stats page", "statistics") == ["stats"]                         # a synonym counts
    assert marked("Built it with NodeJS", "node.js") == ["NodeJS"]
    assert marked("Built models in Python, R and Go", "r") == ["R"]                          # not "Python, R"
    assert marked("GitHub pages", "git") == []                                               # not a part of a word


def test_marking_a_line_never_changes_its_text():
    for line, skills in [("SQL", ["sql"]), ("no skill here", ["sql"]), ("SQL Server and SQL", ["sql", "sql server"]),
                         ("İstanbul Python team", ["python"]), ("", ["sql"])]:
        assert "".join(part["text"] for part in highlighted(line, skills)) == line


def test_a_skill_is_noted_once_on_its_first_line():
    text = RESUME + "- Second Tableau dashboard for 12 regional teams\n"
    assert kinds(notes_for(text), "Second Tableau") == []


def test_a_weak_opening_and_a_missing_number_are_both_noted():
    assert kinds(notes_for(RESUME), "Responsible for") == ["weak", "number", "proven"]      # what to fix comes first


def test_a_line_with_a_number_gets_no_number_note():
    assert "number" not in kinds(notes_for(RESUME), "50,000")


def test_a_missing_skill_is_pointed_at_the_line_most_like_its_roadmap_step():
    assert kinds(notes_for(RESUME), "scikit-learn") == ["missing"]


def test_short_bullets_and_skill_list_lines_are_not_asked_for_numbers():
    notes = notes_for(RESUME.replace("Python, SQL, Tableau", "- Python and also SQL and Tableau"))
    assert kinds(notes, "Python scripts") == ["proven"]
    assert kinds(notes, "and also SQL") == []


def test_the_contact_line_is_never_quoted():
    assert not any("asha@example.com" in item["line"] for item in notes_for(RESUME))


def test_very_long_lines_are_cut():
    notes = notes_for(RESUME + "- Responsible for " + "many different things " * 60)
    assert max(len(item["line"]) for item in notes) <= 241


def test_a_resume_with_nothing_to_note_gives_an_empty_list():
    assert notes_for("Hobbies\nChess and running") == []


# --- on the page ------------------------------------------------------------------------

def test_html_in_a_resume_is_shown_as_text(monkeypatch):
    monkeypatch.setattr(app, "fetch_job_listings", lambda title, limit=5: [])
    text = ("Skills\nPython, SQL\nProjects\n"
            "- Responsible for <script>alert(1)</script> Python tools & <img src=x onerror=alert(1)> dashboards\n"
            "</section><script>alert(2)</script>\n- Built {{ 7 * 7 }} SQL reports for every <b>team</b>\n")
    html = app.app.test_client().post("/", data={"resume_file": (io.BytesIO(text.encode()), "<b>cv</b>.txt")},
                                      content_type="multipart/form-data").get_data(as_text=True)
    notes = html.split('data-card="notes"')[1].split("</section>")[0]
    assert "&lt;script&gt;alert(1)&lt;/script&gt; <mark>Python</mark> tools &amp; &lt;img" in notes and "{{ 7 * 7 }}" in notes
    assert "<script>alert" not in html and "<img src=x" not in html and "<b>" not in html
