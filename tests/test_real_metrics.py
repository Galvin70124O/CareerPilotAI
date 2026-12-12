"""evaluation/real/real_metrics.py: intervals, scoring, per-class results, the "not sure" threshold, the model-card block."""
import pytest

from evaluation.real import real_metrics as rm


def result(label, predicted, p1=60, top3=None, also_ok=(), kind="classifier", fresher=(), id_="r001"):
    """A scored row as score_rows() makes it."""
    return {"id": id_, "label": label, "also_ok": list(also_ok), "level": "fresher", "kind": kind, "p1": p1,
            "top3": top3 or [predicted, "Zzz One", "Zzz Two"], "fresher": list(fresher)}


# ---- intervals ----

def test_wilson_interval_known_values():
    low, high = rm.wilson(50, 100)
    assert low == pytest.approx(0.404, abs=0.002) and high == pytest.approx(0.596, abs=0.002)
    assert rm.wilson(0, 0) == (0.0, 1.0)
    low, high = rm.wilson(10, 10)
    assert low == pytest.approx(0.722, abs=0.002) and high == pytest.approx(1.0, abs=1e-9)


# ---- scoring ----

def test_score_rows_uses_the_prediction_and_separates_fresher_career_rows():
    rows = [{"id": "r001", "label": "Data Science", "also_ok": ["Database"], "level": "fresher", "text": "a"},
            {"id": "r002", "label": "QA/Test Engineer", "also_ok": ["Testing"], "level": "fresher", "text": "b"}]
    answers = {"a": ([{"career": "Database", "percent": 41}, {"career": "Data Science", "percent": 30}], []),
               "b": ([{"career": "Testing", "percent": 70}], [{"career": "QA/Test Engineer"}])}
    scored = rm.score_rows(rows, lambda text: answers[text])
    assert [r["kind"] for r in scored] == ["classifier", "fresher"]
    assert scored[0]["p1"] == 41 and scored[0]["top3"] == ["Database", "Data Science"]
    assert scored[1]["fresher"] == ["QA/Test Engineer"]


def test_summary_counts_strict_top1_top3_and_lenient_top1_separately():
    scored = [result("A One", "A One"),                                    # top-1 hit
              result("A One", "B Two", top3=["B Two", "A One", "C"]),      # top-3 hit only
              result("A One", "B Two", also_ok=["B Two"]),                 # lenient hit only
              result("A One", "C Three")]                                  # miss
    s = rm.summarize(scored)
    assert (s["top1"]["k"], s["top3"]["k"], s["lenient_top1"]["k"], s["n_scored"]) == (1, 2, 2, 4)
    assert s["top1"]["rate"] == 0.25 and s["top1"]["low"] < 0.25 < s["top1"]["high"]


def test_summary_compares_with_the_dataset_numbers():
    s = rm.summarize([result("A One", "A One")] * 7 + [result("A One", "B Two")] * 3)
    assert s["vs_dataset"]["top1"]["dataset"] == 0.818
    assert s["vs_dataset"]["top1"]["difference_points"] == pytest.approx(-11.8)
    assert s["vs_dataset"]["top1"]["interval_contains_dataset"] is True      # 7/10 is too small a set to say 81.8 is wrong
    big = rm.summarize([result("A One", "A One")] * 400 + [result("A One", "B Two")] * 600)
    assert big["vs_dataset"]["top1"]["interval_contains_dataset"] is False


def test_per_class_results_only_where_the_support_is_at_least_5():
    scored = ([result("A One", "A One")] * 4 + [result("A One", "B Two")] * 2 +
              [result("B Two", "B Two")] * 5 + [result("C Three", "C Three")] * 4)
    s = rm.summarize(scored)
    by_class = {row["label"]: row for row in s["per_class"]}
    assert set(by_class) == {"A One", "B Two"}                      # C Three has 4: not reported
    assert by_class["A One"]["support"] == 6 and by_class["A One"]["recall"] == pytest.approx(4 / 6)
    assert by_class["A One"]["precision"] == 1.0                    # every "A One" prediction was right
    assert by_class["B Two"]["precision"] == pytest.approx(5 / 7) and by_class["B Two"]["recall"] == 1.0
    assert s["small_classes"] == ["C Three"]


def test_top_confusions_are_ordered_and_limited_to_5():
    scored = ([result("A One", "B Two")] * 3 + [result("C Three", "D Four")] * 2 + [result("E Five", "F Six")] +
              [result("G Seven", "H Eight")] + [result("I Nine", "J Ten")] + [result("K Eleven", "L Twelve")])
    confusions = rm.summarize(scored)["confusions"]
    assert len(confusions) == 5
    assert confusions[0] == {"label": "A One", "predicted": "B Two", "count": 3}
    assert confusions[1]["count"] == 2


def test_fresher_career_rows_are_scored_on_the_fresher_line_only():
    scored = [result("QA/Test Engineer", "Testing", kind="fresher", fresher=["QA/Test Engineer"]),
              result("QA/Test Engineer", "Testing", kind="fresher", fresher=[]),
              result("A One", "A One")]
    s = rm.summarize(scored)
    assert s["n_scored"] == 1 and s["top1"]["n"] == 1             # fresher rows are not in the top-1 / top-3 numbers
    assert (s["fresher"]["n"], s["fresher"]["k"]) == (2, 1)


def test_summary_of_nothing_does_not_crash():
    s = rm.summarize([])
    assert s["n_scored"] == 0 and s["top1"]["rate"] is None and s["per_class"] == []


# ---- the "not sure" threshold ----

def table(accuracy_at_or_above):
    """100 rows with p1 = 1..100; a row is right when its p1 >= accuracy_at_or_above."""
    return [result("A One", "A One" if p >= accuracy_at_or_above else "B Two", p1=p) for p in range(1, 101)]


def test_split_half_is_deterministic_stratified_and_disjoint():
    scored = [result("A One", "A One", id_=f"r{i:03d}") for i in range(10)] + \
             [result("B Two", "B Two", id_=f"r{i:03d}") for i in range(10, 17)] + [result("C Three", "C Three", id_="r017")]
    first, second = rm.split_half(scored), rm.split_half(scored)
    assert [r["id"] for r in first[0]] == [r["id"] for r in second[0]]
    calibration, test = first
    assert sorted(r["id"] for r in calibration + test) == sorted(r["id"] for r in scored)
    for label in ("A One", "B Two"):
        assert any(r["label"] == label for r in calibration) and any(r["label"] == label for r in test)
    assert len(calibration) == 9 and len(test) == 9


def test_threshold_is_the_lowest_percent_that_reaches_the_target():
    info = rm.choose_threshold(table(40))
    # at 25: 61 right of 76 sure = 80.3% (target met); at 24: 61 of 77 = 79.2% (not met)
    assert info["status"] == "set" and info["threshold"] == 25
    assert info["coverage"] == pytest.approx(0.76) and info["accuracy"] >= 0.80


def test_no_threshold_when_the_target_is_unreachable():
    info = rm.choose_threshold([result("A One", "A One" if p % 10 == 0 else "B Two", p1=p) for p in range(1, 101)])
    assert info["status"] == "unreachable" and info["threshold"] is None


def test_coverage_floor_blocks_a_threshold_that_leaves_too_few_resumes_sure():
    info = rm.choose_threshold(table(70))          # right only when p1 >= 70 -> only 31% of resumes would be sure
    assert info["status"] == "unreachable"


def test_no_threshold_needed_when_accuracy_already_meets_the_target():
    assert rm.choose_threshold(table(1))["status"] == "not-needed"


def test_too_few_rows_to_choose_a_threshold():
    info = rm.choose_threshold(table(40)[:20])
    assert info["status"] == "too-few" and info["threshold"] is None


def test_apply_threshold_reports_the_held_back_half():
    test = ([result("A One", "A One", p1=80)] * 8 + [result("A One", "B Two", p1=80)] * 2 +
            [result("A One", "B Two", p1=20, top3=["B Two", "A One", "C"])] * 3 + [result("A One", "B Two", p1=20)] * 1)
    report = rm.apply_threshold(test, 50)
    assert report["n"] == 14 and report["coverage"] == pytest.approx(10 / 14)
    assert report["sure"]["n"] == 10 and report["sure"]["accuracy"] == 0.8
    assert report["not_sure"]["n"] == 4 and report["not_sure"]["top1_accuracy"] == 0.0
    assert report["not_sure"]["top3_rate"] == 0.75        # the truth was in the top 3 for 3 of 4


# ---- model card block ----

def make_block():
    scored = [result("A One", "A One", id_=f"r{i:03d}") for i in range(6)] + [result("A One", "B Two", id_="r006")]
    return rm.card_block(rm.summarize(scored), {"status": "unreachable", "threshold": None}, None, 60, "ab" * 32, "2026-12-20")


def test_card_block_has_only_aggregates():
    block = make_block()
    assert block.startswith(rm.MARK_START) and block.rstrip().endswith(rm.MARK_END)
    assert "81.8%" in block and "95.2%" in block and "rule stays off" in block
    assert "r000" not in block and "r006" not in block                # no resume ids
    assert "abababab" in block                                          # the manifest hash is shown


CARD = "# Model card\n\n## Results\nold\n\n## Limits\n- something\n"


def test_write_card_inserts_before_limits_and_replaces_in_place(tmp_path):
    path = tmp_path / "MODEL_CARD.md"
    path.write_text(CARD, encoding="utf-8")
    rm.write_card(str(path), make_block())
    once = path.read_text(encoding="utf-8")
    assert once.index(rm.MARK_START) < once.index("## Limits") and "## Results\nold" in once
    rm.write_card(str(path), make_block().replace("2026-12-20", "2027-01-05"))
    twice = path.read_text(encoding="utf-8")
    assert twice.count(rm.MARK_START) == 1 and "2027-01-05" in twice and "2026-12-20" not in twice


def test_write_card_appends_when_there_is_no_limits_section(tmp_path):
    path = tmp_path / "MODEL_CARD.md"
    path.write_text("# Model card\n", encoding="utf-8")
    rm.write_card(str(path), make_block())
    assert path.read_text(encoding="utf-8").rstrip().endswith(rm.MARK_END)
