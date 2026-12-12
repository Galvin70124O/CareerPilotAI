"""evaluation/real/real_set.py: layout, label check, redaction, clean, freeze. Uses only invented text in tmp folders."""
import csv
import os

import pytest

from evaluation.real import real_set as rs

HEADER = ["id", "label", "also_ok", "level", "source", "consent", "notes"]
BODY = ("Skills: Python, SQL, Pandas\nProjects: built a small analysis project with Pandas and SQL queries\n"
        "Education: B.E. Computer Science\nExperience: intern, data cleaning and reports, wrote Python scripts\n" * 3)


def row(id_, label="Data Science", also_ok="", level="fresher", source="own", consent="yes", notes=""):
    return [id_, label, also_ok, level, source, consent, notes]


def build(tmp_path, rows, files=None):
    """A resumes_real-shaped folder: raw/<id>.txt for every row (or for `files`), plus labels.csv."""
    (tmp_path / "raw").mkdir(exist_ok=True)
    for id_ in (files if files is not None else [r[0] for r in rows]):
        (tmp_path / "raw" / f"{id_}.txt").write_text(BODY, encoding="utf-8")
    with open(tmp_path / "labels.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([HEADER] + rows)
    return str(tmp_path)


# ---- labels and layout ----

def test_allowed_labels_are_the_49_careers_including_the_fresher_ones():
    labels = rs.allowed_labels()
    assert len(labels) == 49 and labels == sorted(labels)
    assert {"Data Science", "Java Developer", "QA/Test Engineer"} <= set(labels)


def test_sheet_creates_the_layout_and_lists_new_files_without_touching_existing_rows(tmp_path):
    folder = str(tmp_path / "real")
    rs.make_sheet(folder)
    for name in ["raw", "clean"]:
        assert os.path.isdir(os.path.join(folder, name))
    assert "Data Science" in open(os.path.join(folder, "labels_allowed.txt"), encoding="utf-8").read().splitlines()
    assert os.path.exists(os.path.join(folder, "redact_names.txt"))
    with open(os.path.join(folder, "raw", "r001.txt"), "w", encoding="utf-8") as f:
        f.write(BODY)
    assert rs.make_sheet(folder)["added"] == ["r001"]
    path = os.path.join(folder, "labels.csv")
    text = open(path, encoding="utf-8").read().replace("r001,,,,,,", "r001,Data Science,,fresher,own,yes,mine")
    open(path, "w", encoding="utf-8").write(text)
    assert rs.make_sheet(folder)["added"] == []          # already listed, and the filled-in row is untouched
    assert "mine" in open(path, encoding="utf-8").read()


def test_a_good_set_passes_the_check(tmp_path):
    folder = build(tmp_path, [row("r001"), row("r002", "Java Developer", "Python Developer|Testing")])
    result = rs.check_set(folder)
    assert result["problems"] == []
    assert result["counts"] == {"Data Science": 1, "Java Developer": 1}


@pytest.mark.parametrize("rows, files, expected", [
    ([row("r001")], ["r001", "r002"], "r002: file has no row in labels.csv"),
    ([row("r001"), row("r002")], ["r001"], "r002: no file in raw/"),
    ([row("r001", "Wizard")], None, "r001: unknown label"),
    ([row("r001", also_ok="Wizard")], None, "r001: unknown also_ok"),
    ([row("r001", also_ok="Testing|Java Developer|Database")], None, "r001: at most 2 also_ok"),
    ([row("r001", also_ok="Data Science")], None, "r001: also_ok repeats the label"),
    ([row("r001", consent="no")], None, "r001: consent must be yes"),
    ([row("r001"), row("r001")], None, "r001: duplicate id"),
    ([row("r001", level="senior")], None, "r001: level must be fresher or experienced"),
    ([row("resume1")], None, "resume1: id must look like r001"),
    ([row("r001", "")], None, "r001: no label"),
])
def test_check_reports_each_kind_of_problem(tmp_path, rows, files, expected):
    problems = rs.check_set(build(tmp_path, rows, files))["problems"]
    assert any(expected in p for p in problems), problems


def test_check_warns_about_classes_with_fewer_than_5_resumes(tmp_path):
    warnings = rs.check_set(build(tmp_path, [row("r001")]))["warnings"]
    assert any("Data Science" in w and "5" in w for w in warnings)


def test_load_rows_returns_the_clean_text_and_parsed_also_ok(tmp_path):
    folder = build(tmp_path, [row("r001", also_ok="Database|Testing")])
    (tmp_path / "clean").mkdir()
    (tmp_path / "clean" / "r001.txt").write_text("clean text", encoding="utf-8")
    loaded = rs.load_rows(folder)
    assert loaded == [{"id": "r001", "label": "Data Science", "also_ok": ["Database", "Testing"],
                       "level": "fresher", "text": "clean text"}]


# ---- redaction ----

def test_redaction_removes_contact_details_and_keeps_the_skills():
    text = ("Skills: Python, SQL\nContact: jane.doe@example.com\nPhone: +91 98765 43210 or 9876543210\n"
            "Links: https://www.linkedin.com/in/testperson and github.com/testperson and www.example.com/me\n"
            "Education: B.E. CSE 2019 - 2023\nProjects: forecasting with Pandas\n")
    clean, counts = rs.redact_text(text, [])
    for leaked in ["example.com", "98765", "9876543210", "linkedin", "github", "jane.doe"]:
        assert leaked not in clean
    assert "Python, SQL" in clean and "forecasting with Pandas" in clean
    assert "2019 - 2023" in clean                     # a date range is not a phone number
    assert counts["emails"] == 1 and counts["phones"] == 2 and counts["urls"] == 3


def test_redaction_drops_address_and_personal_detail_lines():
    text = "Skills: Java\nAddress: 12 Example Street, Sampletown 600001\nDate of Birth: 01/01/2000\nFather's Name: Someone\nProjects: billing app\n"
    clean, counts = rs.redact_text(text, [])
    assert clean.strip().splitlines() == ["Skills: Java", "Projects: billing app"]
    assert counts["pii_lines"] == 3


def test_redaction_removes_each_listed_phrase_as_whole_words_in_any_case():
    text = ("Skills: Java\nSummary: Testname Examplesurname builds apps. TESTNAME led the project at Sampleton College."
            " Another college is not listed.\n")
    clean, counts = rs.redact_text(text, ["Testname", "Testname Examplesurname", "Sampleton College"])
    for leaked in ["testname", "examplesurname", "sampleton"]:
        assert leaked not in clean.lower()
    assert "builds apps" in clean and "Another college is not listed" in clean   # only the listed phrases go
    assert counts["names"] == 3


def test_redaction_does_not_cut_words_that_merely_contain_a_listed_name():
    clean, _ = rs.redact_text("Skills: Java\nProjects: Anagram solver, Dania scheduler\n", ["Ana"])
    assert "Anagram" in clean and "Dania" in clean


def test_first_line_name_is_removed_but_a_heading_or_a_skills_line_is_kept():
    clean, counts = rs.redact_text("Testname Example\nSkills: Python\nProjects: x\n", [])
    assert clean.splitlines()[0] == "Skills: Python" and counts["first_line"] == 1
    for first in ["Skills", "Python, SQL", "Curriculum Vitae and a long first sentence about work experience here"]:
        kept, c = rs.redact_text(f"{first}\nProjects: x\n", [])
        assert kept.splitlines()[0] == first and c["first_line"] == 0


def test_possible_leftovers_flags_a_capitalised_name_line_near_the_top():
    assert rs.possible_leftovers("Sampleperson Surname\nSkills: Python\n") == [1]      # line numbers, never the text
    assert rs.possible_leftovers("Skills: Python\nProjects: x\n") == []


@pytest.mark.parametrize("heading", ["Professional Summary", "Career Objective", "Technical Skills", "Personal Details"])
def test_possible_leftovers_ignores_two_word_section_headings(heading):
    assert rs.possible_leftovers(f"{heading}\nSkills: Python\n") == []


# ---- clean, freeze, verify ----

def cleaned(tmp_path, rows=None):
    folder = build(tmp_path, rows or [row("r001"), row("r002", "Java Developer")])
    report = rs.clean_set(folder)
    assert report["problems"] == [], report
    return folder


def test_clean_writes_text_through_the_apps_own_reader_and_redacts(tmp_path):
    folder = build(tmp_path, [row("r001")])
    (tmp_path / "raw" / "r001.txt").write_text("Testname Example\nmail me: jane@example.com\n" + BODY, encoding="utf-8")
    (tmp_path / "redact_names.txt").write_text("# names to remove\nTestname Example\n", encoding="utf-8")
    report = rs.clean_set(folder)
    out = (tmp_path / "clean" / "r001.txt").read_text(encoding="utf-8")
    assert "jane@example.com" not in out and "testname" not in out.lower() and "Python" in out
    assert report["removed"]["r001"]["emails"] == 1
    assert (tmp_path / "raw" / "r001.txt").read_text(encoding="utf-8").startswith("Testname")   # raw is never edited


def test_clean_reports_an_upload_the_app_would_reject(tmp_path):
    folder = build(tmp_path, [row("r001")])
    (tmp_path / "raw" / "r001.txt").write_text("Invoice 123. Amount due: 40. Thank you for your custom.", encoding="utf-8")
    assert any("r001" in p for p in rs.clean_set(folder)["problems"])


def test_freeze_writes_a_manifest_and_verify_notices_any_change(tmp_path):
    folder = cleaned(tmp_path)
    digest = rs.freeze(folder)
    assert len(digest) == 64 and os.path.exists(tmp_path / "MANIFEST.sha256")
    assert rs.verify_manifest(folder) == []
    (tmp_path / "clean" / "r001.txt").write_text("edited", encoding="utf-8")
    assert any("r001" in p for p in rs.verify_manifest(folder))


def test_verify_notices_a_changed_label_and_an_added_file(tmp_path):
    folder = cleaned(tmp_path)
    rs.freeze(folder)
    path = tmp_path / "labels.csv"
    path.write_text(path.read_text(encoding="utf-8").replace("Java Developer", "Python Developer"), encoding="utf-8")
    assert any("labels.csv" in p for p in rs.verify_manifest(folder))
    (tmp_path / "clean" / "r009.txt").write_text("new", encoding="utf-8")
    assert any("r009" in p for p in rs.verify_manifest(folder))


def test_line_endings_do_not_change_the_hash(tmp_path):
    folder = cleaned(tmp_path)
    first = rs.freeze(folder)
    path = tmp_path / "labels.csv"
    path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert rs.verify_manifest(folder) == [] and rs.freeze(folder) == first


def test_freeze_refuses_a_set_that_fails_the_check_or_is_not_cleaned(tmp_path):
    folder = build(tmp_path, [row("r001", "Wizard")])
    with pytest.raises(ValueError):
        rs.freeze(folder)
    second = tmp_path / "second"
    second.mkdir()
    folder = build(second, [row("r001")])
    with pytest.raises(ValueError):     # labels fine but clean/ is empty
        rs.freeze(folder)


# ---- the set can never be trained on ----

def test_training_code_never_mentions_the_real_set():
    for path in ["train.py", os.path.join("data", "prepare_data.py")]:
        assert "resumes_real" not in open(path, encoding="utf-8").read()


# ---- audit F7: raw file names never printed or stored outside the private map ----

PERSON_FILE = "Priya_Sharma_CV.txt"


def put_raw(tmp_path, *names):
    (tmp_path / "raw").mkdir(exist_ok=True)
    for name in names:
        (tmp_path / "raw" / name).write_text(BODY, encoding="utf-8")
    return str(tmp_path)


def test_sheet_gives_every_raw_file_a_neutral_id_and_keeps_the_map_private(tmp_path):
    folder = put_raw(tmp_path, PERSON_FILE, "second.TXT")
    result = rs.make_sheet(folder)
    assert result["added"] == ["r001", "r002"] and result["renamed"] == 2
    assert sorted(os.listdir(tmp_path / "raw")) == ["r001.txt", "r002.txt"]
    assert "Priya" in (tmp_path / "_id_map.csv").read_text(encoding="utf-8")       # the map is where the name lives
    assert "Priya" not in (tmp_path / "labels.csv").read_text(encoding="utf-8")


def test_new_files_continue_the_numbering_and_existing_ids_are_never_renamed(tmp_path):
    folder = put_raw(tmp_path, "r001.txt", "r005.txt")
    rs.make_sheet(folder)
    put_raw(tmp_path, PERSON_FILE)
    assert rs.make_sheet(folder)["added"] == ["r006"]
    assert os.path.exists(tmp_path / "raw" / "r001.txt") and os.path.exists(tmp_path / "raw" / "r005.txt")


def test_the_check_names_no_file_that_has_no_id_yet(tmp_path):
    folder = build(tmp_path, [row("r001")])
    put_raw(tmp_path, PERSON_FILE)
    problems = " ".join(rs.check_set(folder)["problems"])
    assert "Priya" not in problems and "no id yet" in problems


@pytest.mark.parametrize("value", ["=cmd|' /C calc'!A0", "+1+1", "-2", "@SUM(A1)"])
def test_cells_that_start_like_a_spreadsheet_formula_are_neutralised(value):
    assert rs.safe_cell(value).startswith("'") and rs.safe_cell(value)[1:] == value
    assert rs.safe_cell("plain.txt") == "plain.txt"


def test_a_file_name_that_looks_like_a_formula_is_neutralised_in_the_map(tmp_path):
    folder = put_raw(tmp_path, "=HYPERLINK(1).txt")
    rs.make_sheet(folder)
    cells = [r[1] for r in csv.reader(open(tmp_path / "_id_map.csv", encoding="utf-8"))][1:]
    assert cells and all(not c.startswith(("=", "+", "-", "@")) for c in cells)


def test_prepare_real_sheet_prints_ids_and_counts_only(tmp_path, capsys):
    from evaluation.real import prepare_real
    folder = put_raw(tmp_path, PERSON_FILE)
    prepare_real.main(["sheet", "--dir", folder])
    prepare_real.main(["check", "--dir", folder])
    assert "Priya" not in capsys.readouterr().out
