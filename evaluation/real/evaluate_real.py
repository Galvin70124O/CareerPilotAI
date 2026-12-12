"""
Score model.pkl on the real-resume test set. Reads the CLEANED text only; never trains, never touches the training data.

    python evaluation/real/evaluate_real.py                 # the frozen set in resumes_real/
    python evaluation/real/evaluate_real.py --unfrozen      # preliminary run on a set not frozen yet (marked PRELIMINARY)
    python evaluation/real/evaluate_real.py --public --dir resumes_real/public/<name>   # a public supplement, never written to the model card
    python evaluation/real/evaluate_real.py --no-card       # print only

It prints top-1 and top-3 with 95% intervals, per-class results (classes with at least 5 resumes), the top confusions
and a comparison with ResumeAtlas (81.8% / 95.2%). With at least 50 frozen resumes it also writes those aggregate numbers
into MODEL_CARD.md between <!-- real-set:start --> and <!-- real-set:end -->. It SUGGESTS a "not sure" threshold
(chosen on one half of the set, reported on the other) but never edits features/confidence.py: you do that by hand.
Exit code 0 = ran, 2 = refused (set changed or not frozen, or not cleaned).
"""
import argparse
import datetime
import os
import sys

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)
from evaluation.real import real_metrics, real_set  # noqa: E402  (needs the project folder on the path)

MIN_RESUMES_FOR_CARD = 50
DEFAULT_CARD = os.path.join(PROJECT_DIR, "MODEL_CARD.md")


def app_predict(text):
    """The app's own ranking, exactly what the page shows: (top 3, fresher roles)."""
    import app                                                    # loads model.pkl (read-only)
    from features.ranking import fresher_roles
    top = app.predict_top_careers(text)
    return top, fresher_roles(text, top)


def refuse(problems):
    for problem in problems[:10]:
        print("REFUSED:", problem)
    return 2


def print_report(summary, label):
    print(f"\n=== {label} ===")
    t1, t3, vs = summary["top1"], summary["top3"], summary["vs_dataset"]
    print(f"Resumes: {summary['n_total']} ({summary['n_scored']} scored by the classifier, {summary['fresher']['n']} fresher-career rows)")
    if not summary["n_scored"]:
        print("No classifier-scored resumes yet.")
        return
    print(f"top-1: {real_metrics.interval_text(t1)}   dataset {real_metrics.pct(real_metrics.DATASET_TOP1)}   "
          f"difference {vs['top1']['difference_points']:+.1f} points")
    print(f"top-3: {real_metrics.interval_text(t3)}   dataset {real_metrics.pct(real_metrics.DATASET_TOP3)}   "
          f"difference {vs['top3']['difference_points']:+.1f} points")
    print(f"lenient top-1 (also acceptable counts): {real_metrics.interval_text(summary['lenient_top1'])}")
    print(f"fresher careers: right role in 'Fresher roles that fit you' for {summary['fresher']['k']} of {summary['fresher']['n']}")
    print(f"\nPer class (at least {real_set.MIN_PER_CLASS} resumes):")
    for row in summary["per_class"]:
        print(f"  {row['label']:<28} n={row['support']:<3} precision {real_metrics.pct(row['precision']):>6}  recall {real_metrics.pct(row['recall']):>6}")
    if summary["small_classes"]:
        print(f"  not reported (fewer than {real_set.MIN_PER_CLASS}): {', '.join(summary['small_classes'])}")
    print("\nTop confusions (true -> predicted):")
    for c in summary["confusions"]:
        print(f"  {c['label']} -> {c['predicted']}  x{c['count']}")


def print_threshold(info, held_back):
    print("\n=== 'Not sure' threshold ===")
    for line in real_metrics.threshold_lines(info, held_back):
        print(line.lstrip("- ").replace("**", ""))
    if info["status"] == "set":
        print(f"To turn the rule on, set NOT_SURE_BELOW = {info['threshold']} in features/confidence.py BY HAND "
              "after you have read these numbers (this script never edits code).")


def main(argv=None, predict=None):
    parser = argparse.ArgumentParser(description="Score the model on the real-resume test set (cleaned text only).")
    parser.add_argument("--dir", default=real_set.DEFAULT_DIR)
    parser.add_argument("--card", default=DEFAULT_CARD, help="the model card to write (default: MODEL_CARD.md)")
    parser.add_argument("--unfrozen", action="store_true", help="allow a set with no (or a stale) manifest; output is PRELIMINARY")
    parser.add_argument("--public", action="store_true", help="a public supplement set: labelled as such, never written to the model card")
    parser.add_argument("--no-card", action="store_true")
    args = parser.parse_args(argv)
    predict = predict or app_predict
    folder, preliminary = args.dir, args.unfrozen
    problem = real_set.folder_problem(folder)
    if problem:
        return refuse([problem])

    problems = real_set.check_set(folder)["problems"]
    if problems:
        return refuse(problems)
    if not (args.unfrozen or args.public):
        problems = real_set.verify_manifest(folder)
        if problems:
            return refuse(problems)
    missing = [r["id"] for r in real_set.read_labels(folder) if not os.path.exists(real_set.path_in(folder, "clean", r["id"] + ".txt"))]
    if missing:
        return refuse([f"{id_}: not cleaned yet (run prepare_real.py clean)" for id_ in missing])

    scored = real_metrics.score_rows(real_set.load_rows(folder), predict)
    summary = real_metrics.summarize(scored)
    label = ("PUBLIC SET, NOT REAL UPLOADS: do not quote as real-world accuracy" if args.public else
             "PRELIMINARY (set not frozen)" if preliminary else "Real-resume set (frozen)")
    print_report(summary, label)

    calibration, test = real_metrics.split_half(scored)
    info = real_metrics.choose_threshold(calibration)
    held_back = real_metrics.apply_threshold(test, info["threshold"]) if info["status"] == "set" else None
    print_threshold(info, held_back)

    if args.public or preliminary or args.no_card:
        print("\nModel card not written" + (" (public set)." if args.public else " (preliminary run)." if preliminary else "."))
    elif summary["n_total"] < MIN_RESUMES_FOR_CARD:
        print(f"\nModel card not written: the section needs at least {MIN_RESUMES_FOR_CARD} resumes, this set has {summary['n_total']}.")
    else:
        digest = real_set.digest_of(real_set.read_manifest(folder))
        block = real_metrics.card_block(summary, info, held_back, summary["n_total"], digest, datetime.date.today().isoformat())
        real_metrics.write_card(args.card, block)
        print(f"\nModel card section written to {args.card} (aggregate numbers only).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
