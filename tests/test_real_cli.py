"""prepare_real.py (sheet / check / clean / freeze) and evaluate_real.py, end to end on invented text in tmp folders.
The fake predictor reads its answer from a 'marker <career> <percent>' line, so no model is involved except in the last test."""
import csv
import os
import re

import pytest

from evaluation.real import evaluate_real, prepare_real, real_set as rs

HEADER = rs.HEADER
FILLER = ("Skills: Python, SQL, Pandas\nProjects: built a small analysis project with Pandas and SQL queries\n"
          "Education: B.E. Computer Science\nExperience: intern, data cleaning and reports, wrote Python scripts\n")
CARD = "# Model card\n\n## Limits\n- something\n"
# 90 classifier-scored resumes (a threshold needs 40 per half); 70% right overall, the wrong ones are the low-confidence ones
NINETY = ([("Data Science", "Data Science", 90)] * 35 + [("Data Science", "Database", 30)] * 15 +
          [("Java Developer", "Java Developer", 85)] * 28 + [("Java Developer", "Python Developer", 25)] * 12)


def make_raw(folder, specs):
    """specs: [(label, predicted career, percent)] -> raw/r001.txt ... and labels.csv."""
    os.makedirs(os.path.join(folder, "raw"), exist_ok=True)
    rows = []
    for i, (label, predicted, percent) in enumerate(specs, start=1):
        id_ = f"r{i:03d}"
        with open(os.path.join(folder, "raw", id_ + ".txt"), "w", encoding="utf-8") as f:
            f.write(FILLER * 2 + f"marker {predicted} {percent}\n")
        rows.append([id_, label, "", "fresher", "own", "yes", ""])
    with open(os.path.join(folder, "labels.csv"), "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([HEADER] + rows)


def fake_predict(text):
    career, percent = re.search(r"marker (.+) (\d+)", text).groups()
    return [{"career": career, "percent": int(percent)}, {"career": "Zzz Two", "percent": 5}], []


def frozen_set(tmp_path, specs):
    folder = str(tmp_path / "real")
    make_raw(folder, specs)
    assert prepare_real.main(["--dir", folder, "clean"]) == 0
    assert prepare_real.main(["--dir", folder, "freeze"]) == 0
    return folder


def run(folder, card, *extra, predict=fake_predict):
    return evaluate_real.main(["--dir", folder, "--card", card, *extra], predict=predict)


@pytest.fixture
def card(tmp_path):
    path = tmp_path / "MODEL_CARD.md"
    path.write_text(CARD, encoding="utf-8")
    return str(path)


# ---- prepare_real ----

def test_prepare_flow_sheet_check_clean_freeze(tmp_path, capsys):
    folder = str(tmp_path / "real")
    os.makedirs(os.path.join(folder, "raw"))
    with open(os.path.join(folder, "raw", "r001.txt"), "w", encoding="utf-8") as f:
        f.write(FILLER)
    assert prepare_real.main(["--dir", folder, "sheet"]) == 0
    assert prepare_real.main(["--dir", folder, "check"]) == 1                    # row exists but is not filled in
    assert "r001: no label" in capsys.readouterr().out
    with open(os.path.join(folder, "labels.csv"), "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([HEADER, ["r001", "Data Science", "", "fresher", "own", "yes", ""]])
    assert prepare_real.main(["--dir", folder, "check"]) == 0
    assert prepare_real.main(["--dir", folder, "freeze"]) == 1                   # not cleaned yet
    assert prepare_real.main(["--dir", folder, "clean"]) == 0
    assert prepare_real.main(["--dir", folder, "freeze"]) == 0
    assert os.path.exists(os.path.join(folder, "MANIFEST.sha256"))


def test_clean_prints_counts_but_never_resume_text(tmp_path, capsys):
    folder = str(tmp_path / "real")
    make_raw(folder, [("Data Science", "Data Science", 80)])
    with open(os.path.join(folder, "raw", "r001.txt"), "a", encoding="utf-8") as f:
        f.write("Contact: jane@example.com\n")
    prepare_real.main(["--dir", folder, "clean"])
    out = capsys.readouterr().out
    assert "r001" in out and "emails 1" in out
    assert "jane@example.com" not in out and "Pandas" not in out


# ---- evaluate_real ----

def test_a_set_that_was_not_frozen_is_refused_unless_unfrozen_is_given(tmp_path, card, capsys):
    folder = str(tmp_path / "real")
    make_raw(folder, [("Data Science", "Data Science", 80)] * 5)
    prepare_real.main(["--dir", folder, "clean"])
    assert run(folder, card) == 2
    assert "freeze" in capsys.readouterr().out
    assert run(folder, card, "--unfrozen") == 0
    out = capsys.readouterr().out
    assert "PRELIMINARY" in out and "top-1" in out.lower()
    assert open(card, encoding="utf-8").read() == CARD


def test_a_set_changed_after_freeze_is_refused(tmp_path, card, capsys):
    folder = frozen_set(tmp_path, [("Data Science", "Data Science", 80)] * 5)
    with open(os.path.join(folder, "clean", "r001.txt"), "a", encoding="utf-8") as f:
        f.write("one more line\n")
    assert run(folder, card) == 2
    assert "r001" in capsys.readouterr().out


def test_fewer_than_50_resumes_prints_numbers_but_does_not_write_the_model_card(tmp_path, card, capsys):
    folder = frozen_set(tmp_path, [("Data Science", "Data Science", 80)] * 4 + [("Data Science", "Database", 40)])
    assert run(folder, card) == 0
    out = capsys.readouterr().out
    assert "80.0%" in out and "at least 50" in out
    assert open(card, encoding="utf-8").read() == CARD


def test_50_or_more_resumes_write_only_aggregates_into_the_model_card(tmp_path, card, capsys):
    folder = frozen_set(tmp_path, NINETY)
    assert run(folder, card) == 0
    text = open(card, encoding="utf-8").read()
    assert text.count(rs_marker := "<!-- real-set:start -->") == 1 and text.index(rs_marker) < text.index("## Limits")
    assert "| top-1 |" in text and "81.8%" in text and "Data Science" in text      # per-class table
    assert not re.search(r"r\d{3}\b", text) and "Pandas" not in text                # no ids, no resume text
    assert "Not sure" in text and "top-1 below" in text.replace("\n", " ")           # threshold chosen and held-back result
    run(folder, card)                                                                # a second run replaces, not duplicates
    assert open(card, encoding="utf-8").read().count("<!-- real-set:start -->") == 1


def test_the_not_sure_threshold_is_suggested_never_written_to_the_code(tmp_path, card, capsys):
    folder = frozen_set(tmp_path, NINETY)
    before = open(os.path.join("features", "confidence.py"), encoding="utf-8").read()
    run(folder, card)
    assert "NOT_SURE_BELOW" in capsys.readouterr().out
    assert open(os.path.join("features", "confidence.py"), encoding="utf-8").read() == before


def test_a_public_set_is_labelled_and_never_written_to_the_model_card(tmp_path, card, capsys):
    specs = [("Data Science", "Data Science", 90)] * 30 + [("Java Developer", "Java Developer", 85)] * 30
    folder = str(tmp_path / "public")
    make_raw(folder, specs)
    prepare_real.main(["--dir", folder, "clean"])
    assert run(folder, card, "--public") == 0
    assert "public set, not real uploads" in capsys.readouterr().out.lower()
    assert open(card, encoding="utf-8").read() == CARD


def test_evaluation_code_never_trains_or_reads_the_training_data():
    for path in [os.path.join("evaluation", "real", name) for name in ("evaluate_real.py", "real_metrics.py", "real_set.py")]:
        source = open(path, encoding="utf-8").read()
        assert ".fit(" not in source and "parquet" not in source and "train_test_split" not in source


def test_the_real_model_scores_a_real_set(tmp_path, card, capsys):
    """No fake predictor: the app's own ranking on cleaned text. Only checks the plumbing, not accuracy."""
    folder = str(tmp_path / "real")
    make_raw(folder, [("Data Science", "x", 1)] * 5)
    prepare_real.main(["--dir", folder, "clean"])
    assert evaluate_real.main(["--dir", folder, "--card", card, "--unfrozen"]) == 0
    assert "top-1" in capsys.readouterr().out.lower()


# ---- audit F8: a --dir inside the repo must already be git-ignored ----
import subprocess


@pytest.fixture
def fake_repo(tmp_path, monkeypatch):
    """A throwaway git repo that ignores only /resumes_real/, standing in for the project."""
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    (repo / ".gitignore").write_text("/resumes_real/\n", encoding="utf-8")
    monkeypatch.setattr(rs, "PROJECT_DIR", str(repo))
    return repo


@pytest.mark.parametrize("main", [prepare_real.main, lambda argv: evaluate_real.main(argv)])
def test_a_folder_inside_the_repo_that_git_does_not_ignore_is_refused(fake_repo, main, capsys):
    folder = fake_repo / "real_v2"
    argv = ["sheet", "--dir", str(folder)] if main is prepare_real.main else ["--dir", str(folder)]
    assert main(argv) == 2
    assert not folder.exists()                                   # nothing was created there
    assert "git-ignored" in capsys.readouterr().out


def test_a_folder_inside_the_repo_that_git_ignores_is_allowed(fake_repo):
    assert prepare_real.main(["sheet", "--dir", str(fake_repo / "resumes_real")]) == 0


def test_a_folder_outside_the_repo_is_allowed(fake_repo, tmp_path):
    assert prepare_real.main(["sheet", "--dir", str(tmp_path / "elsewhere")]) == 0
