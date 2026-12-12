"""
Numbers for the real-resume set: top-1 / top-3 with 95% intervals, per-class results, confusions,
the "not sure" threshold (chosen on one half, reported on the other) and the model-card block.

Pure functions on plain dicts, so they are tested without a model. A scored row looks like:
  {"id", "label", "also_ok", "level", "kind": "classifier" | "fresher", "p1": int percent,
   "top3": [careers], "fresher": [careers shown in "Fresher roles that fit you"]}
Rows whose label is one of the 7 fresher careers (kind "fresher") are scored on the fresher line only:
the classifier has no training resumes for them and cannot output them.
"""
import math
import random
from collections import Counter

from evaluation.real.real_set import MIN_PER_CLASS
from features.ranking import NEW_CAREERS

DATASET_TOP1 = 0.818            # ResumeAtlas held-out numbers (MODEL_CARD.md)
DATASET_TOP3 = 0.952
TOP_CONFUSIONS = 5
TARGET_ACCURACY = 0.80          # when the app says it is sure, it should be right at least this often...
MIN_COVERAGE = 0.50             # ...while still being sure about at least this share of resumes
MIN_FOR_THRESHOLD = 40          # fewer scored resumes than this: do not pick a threshold, it would be noise
SPLIT_SEED = 42
MARK_START = "<!-- real-set:start -->"
MARK_END = "<!-- real-set:end -->"


def wilson(k, n, z=1.96):
    """95% Wilson score interval for k successes out of n (fine for small n, unlike the +/- formula)."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - spread), min(1.0, centre + spread)


def rate(k, n):
    low, high = wilson(k, n)
    return {"k": k, "n": n, "rate": k / n if n else None, "low": low, "high": high}


# ---------------------------------------------------------------- scoring

def score_rows(rows, predict):
    """predict(text) -> (top careers [{"career", "percent"}], fresher roles [{"career"}]). It is the app's own
    ranking in evaluate_real.py, a fake in the tests. Nothing here fits or trains anything."""
    scored = []
    for row in rows:
        top, fresher = predict(row["text"])
        scored.append({"id": row["id"], "label": row["label"], "also_ok": row["also_ok"], "level": row["level"],
                       "kind": "fresher" if row["label"] in NEW_CAREERS else "classifier",
                       "p1": top[0]["percent"], "top3": [item["career"] for item in top],
                       "fresher": [item["career"] for item in fresher]})
    return scored


def per_class(scored):
    labels = Counter(r["label"] for r in scored)
    predicted = Counter(r["top3"][0] for r in scored)
    rows = []
    for label in sorted(labels):
        if labels[label] < MIN_PER_CLASS:
            continue
        right = sum(1 for r in scored if r["label"] == label and r["top3"][0] == label)
        rows.append({"label": label, "support": labels[label], "recall": right / labels[label],
                     "precision": right / predicted[label] if predicted[label] else None})
    return rows, sorted(label for label, n in labels.items() if n < MIN_PER_CLASS)


def compare(result, dataset):
    low, high = result["low"], result["high"]
    if result["rate"] is None:
        return {"dataset": dataset, "difference_points": None, "interval_contains_dataset": None}
    return {"dataset": dataset, "difference_points": (result["rate"] - dataset) * 100,
            "interval_contains_dataset": low <= dataset <= high}


def summarize(results):
    """Everything the report prints, from scored rows."""
    scored = [r for r in results if r["kind"] == "classifier"]
    fresher = [r for r in results if r["kind"] == "fresher"]
    top1 = rate(sum(r["top3"][0] == r["label"] for r in scored), len(scored))
    top3 = rate(sum(r["label"] in r["top3"] for r in scored), len(scored))
    classes, small = per_class(scored)
    wrong = Counter((r["label"], r["top3"][0]) for r in scored if r["top3"][0] != r["label"])
    ordered = sorted(wrong.items(), key=lambda item: (-item[1], item[0]))[:TOP_CONFUSIONS]
    return {
        "n_total": len(results), "n_scored": len(scored), "top1": top1, "top3": top3,
        "lenient_top1": rate(sum(r["top3"][0] in [r["label"]] + r["also_ok"] for r in scored), len(scored)),
        "per_class": classes, "small_classes": small,
        "confusions": [{"label": a, "predicted": b, "count": count} for (a, b), count in ordered],
        "fresher": rate(sum(r["label"] in r["fresher"] for r in fresher), len(fresher)),
        "vs_dataset": {"top1": compare(top1, DATASET_TOP1), "top3": compare(top3, DATASET_TOP3)},
    }


# ---------------------------------------------------------------- the "not sure" threshold

def split_half(results, seed=SPLIT_SEED):
    """(calibration half, test half) of the classifier-scored rows: stratified by label, deterministic.
    The odd extra resume of a class goes to alternate halves, so the two halves stay the same size."""
    groups = {}
    for r in sorted((r for r in results if r["kind"] == "classifier"), key=lambda r: r["id"]):
        groups.setdefault(r["label"], []).append(r)
    rng, calibration, test, extra_to_calibration = random.Random(seed), [], [], True
    for label in sorted(groups):
        members = groups[label][:]
        rng.shuffle(members)
        half = len(members) // 2
        if len(members) % 2:
            half += 1 if extra_to_calibration else 0
            extra_to_calibration = not extra_to_calibration
        calibration += members[:half]
        test += members[half:]
    return calibration, test


def choose_threshold(calibration, target=TARGET_ACCURACY, min_coverage=MIN_COVERAGE, min_rows=MIN_FOR_THRESHOLD):
    """The lowest whole percent t such that resumes with top-1 >= t are right at least `target` of the time
    while at least `min_coverage` of all resumes are still that sure. status: set | not-needed | unreachable | too-few."""
    n = len(calibration)
    if n < min_rows:
        return {"status": "too-few", "threshold": None, "n": n}
    for t in range(0, 101):
        sure = [r for r in calibration if r["p1"] >= t]
        if len(sure) / n < min_coverage:
            break                                  # a higher t can only make coverage smaller
        accuracy = sum(r["top3"][0] == r["label"] for r in sure) / len(sure)
        if accuracy >= target:
            status = "not-needed" if t == 0 else "set"        # t == 0: already accurate everywhere, nothing to filter
            return {"status": status, "threshold": None if t == 0 else t, "accuracy": accuracy,
                    "coverage": len(sure) / n, "n": n}
    return {"status": "unreachable", "threshold": None, "n": n}


def apply_threshold(test, threshold):
    """How the threshold does on the half it was NOT chosen on."""
    sure = [r for r in test if r["p1"] >= threshold]
    unsure = [r for r in test if r["p1"] < threshold]

    def accuracy(rows):
        return sum(r["top3"][0] == r["label"] for r in rows) / len(rows) if rows else None

    return {"n": len(test), "threshold": threshold, "coverage": len(sure) / len(test) if test else None,
            "sure": {"n": len(sure), "accuracy": accuracy(sure), **{k: v for k, v in
                     zip(("low", "high"), wilson(sum(r["top3"][0] == r["label"] for r in sure), len(sure)))}},
            "not_sure": {"n": len(unsure), "top1_accuracy": accuracy(unsure),
                         "top3_rate": sum(r["label"] in r["top3"] for r in unsure) / len(unsure) if unsure else None}}


# ---------------------------------------------------------------- model card

def pct(value):
    return "n/a" if value is None else f"{value * 100:.1f}%"


def interval_text(result):
    return f"{pct(result['rate'])} ({pct(result['low'])} to {pct(result['high'])}, n={result['n']})"


def threshold_lines(info, held_back):
    if info is None:
        return ["- Not run."]
    status = info["status"]
    if status == "set" and held_back:
        sure = held_back["sure"]
        return [f"- Threshold chosen on one half of the set: **top-1 below {info['threshold']}% = \"not sure\"** "
                f"(calibration half: {pct(info['accuracy'])} right when sure, {pct(info['coverage'])} of resumes sure).",
                f"- On the other half ({held_back['n']} resumes): sure for {pct(held_back['coverage'])}; right {pct(sure['accuracy'])} "
                f"of the time when sure ({pct(sure['low'])} to {pct(sure['high'])}); when not sure the right career was in the "
                f"top 3 {pct(held_back['not_sure']['top3_rate'])} of the time (n={held_back['not_sure']['n']})."]
    meaning = {"unreachable": f"no threshold reaches {pct(TARGET_ACCURACY)} accuracy with at least {pct(MIN_COVERAGE)} coverage: **rule stays off**",
               "not-needed": f"top-1 is already at least {pct(TARGET_ACCURACY)} right at every confidence level: rule not needed",
               "too-few": f"fewer than {MIN_FOR_THRESHOLD} resumes in the calibration half (about {2 * MIN_FOR_THRESHOLD} "
                          "classifier-scored resumes in total are needed): no threshold chosen"}
    return [f"- Threshold: {meaning.get(status, status)}."]


def card_block(summary, threshold_info, held_back, n_total, digest, today):
    """The model-card section: aggregate numbers only, no ids and no text from any resume."""
    t1, t3, vs = summary["top1"], summary["top3"], summary["vs_dataset"]
    lines = [MARK_START, "## Real-resume evaluation", "",
             f"Run on {today} by `evaluation/real/evaluate_real.py`. **Aggregate numbers only**; the resumes are personal data and are not in the repo.",
             f"The set is frozen: {n_total} resumes ({summary['n_scored']} scored by the classifier, {summary['fresher']['n']} for the fresher careers), "
             f"manifest sha256 `{digest[:16]}...`. The model was never trained or tuned on it.", "",
             "| | Real resumes (95% interval) | ResumeAtlas held-out |", "|---|---|---|",
             f"| top-1 | {interval_text(t1)} | {pct(DATASET_TOP1)} |",
             f"| top-3 | {interval_text(t3)} | {pct(DATASET_TOP3)} |", "",
             f"Top-1 is {vs['top1']['difference_points']:+.1f} points and top-3 {vs['top3']['difference_points']:+.1f} points from the "
             "dataset numbers." if t1["n"] else "No classifier-scored resumes yet.",
             f"Lenient top-1 (an \"also acceptable\" career counts): {interval_text(summary['lenient_top1'])}.",
             f"Fresher careers: the right role was in \"Fresher roles that fit you\" for {summary['fresher']['k']} of {summary['fresher']['n']}.", ""]
    if summary["per_class"]:
        lines += [f"Per class (only classes with at least {MIN_PER_CLASS} resumes):", "", "| Class | Resumes | Precision | Recall |", "|---|---|---|---|"]
        lines += [f"| {c['label']} | {c['support']} | {pct(c['precision'])} | {pct(c['recall'])} |" for c in summary["per_class"]]
        lines.append("")
    if summary["confusions"]:
        lines += ["Most common confusions (true -> predicted): " +
                  "; ".join(f"{c['label']} -> {c['predicted']} ({c['count']})" for c in summary["confusions"]) + ".", ""]
    lines += ["**\"Not sure\" rule**", ""] + threshold_lines(threshold_info, held_back) + ["", MARK_END, ""]
    return "\n".join(lines)


def write_card(path, block):
    """Replace the block between the markers, or insert it before "## Limits", or append it."""
    with open(path, encoding="utf-8", newline="") as f:
        text = f.read()
    newline = "\r\n" if "\r\n" in text else "\n"
    block = block.replace("\n", newline)
    if MARK_START in text and MARK_END in text:
        start, end = text.index(MARK_START), text.index(MARK_END) + len(MARK_END)
        text = text[:start] + block.rstrip() + text[end:]
    elif f"{newline}## Limits" in text:
        at = text.index(f"{newline}## Limits") + len(newline)
        text = text[:at] + block + newline + text[at:]
    else:
        text = text.rstrip() + newline + newline + block
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)
