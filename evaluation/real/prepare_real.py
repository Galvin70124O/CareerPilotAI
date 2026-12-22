"""
Prepare the real-resume test set (resumes_real/, git-ignored).

    python evaluation/real/prepare_real.py sheet     # make the folders, labels_allowed.txt, redact_names.txt and a blank row per raw file
    python evaluation/real/prepare_real.py check     # every raw file has exactly one valid label row (and the reverse)
    python evaluation/real/prepare_real.py clean     # raw/ -> clean/: the app's own reader, then personal details removed
    python evaluation/real/prepare_real.py freeze    # write MANIFEST.sha256; the evaluation refuses a changed set

Add --dir <folder> to work somewhere else. Output lists ids and counts only, never resume text.
Exit code 0 = fine, 1 = problems to fix.
"""
import argparse
import os
import sys

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)
from evaluation.real import real_set  # noqa: E402  (needs the project folder on the path)


def run_sheet(folder):
    result = real_set.make_sheet(folder)
    added = result["added"]
    print(f"Folders ready in {folder}")
    if result["renamed"]:
        print(f"Gave {result['renamed']} file(s) in raw/ an id; the original names are only in _id_map.csv (private, never printed).")
    print(f"Added {len(added)} blank row(s) to labels.csv: {', '.join(added) or 'none'}")
    print("Next: put resumes in raw/ (any file name; `sheet` renames them r001, r002 ...), fill labels.csv, list names in redact_names.txt, then `check`.")
    return 0


def run_check(folder):
    result = real_set.check_set(folder)
    for problem in result["problems"]:
        print("PROBLEM:", problem)
    for warning in result["warnings"]:
        print("warning:", warning)
    print("Resumes per label:", ", ".join(f"{label} {n}" for label, n in sorted(result["counts"].items())) or "none")
    print("OK" if not result["problems"] else f"{len(result['problems'])} problem(s) to fix")
    return 1 if result["problems"] else 0


def run_clean(folder):
    report = real_set.clean_set(folder)
    for id_, removed in report["removed"].items():
        print(f"{id_}: removed " + ", ".join(f"{kind.replace('_', ' ')} {n}" for kind, n in removed.items()))
    for id_, lines in report["leftovers"].items():
        print(f"{id_}: line(s) {', '.join(map(str, lines))} near the top still look like a name: open clean/{id_}.txt and check")
    for problem in report["problems"]:
        print("PROBLEM:", problem)
    print(f"Cleaned {report['cleaned']} file(s). Automatic removal misses things: skim every file in clean/ before `freeze`.")
    return 1 if report["problems"] else 0


def run_freeze(folder):
    try:
        digest = real_set.freeze(folder)
    except ValueError as error:
        print(error)
        return 1
    print(f"Frozen. Manifest sha256 {digest}")
    print("Do not edit labels.csv or clean/ from now on. A new or changed set needs a new freeze.")
    return 0


COMMANDS = {"sheet": run_sheet, "check": run_check, "clean": run_clean, "freeze": run_freeze}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Prepare the real-resume test set.")
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--dir", default=real_set.DEFAULT_DIR, help="the resumes_real folder (default: ./resumes_real)")
    args = parser.parse_args(argv)
    problem = real_set.folder_problem(args.dir)
    if problem:
        print("Refused:", problem)
        return 2
    return COMMANDS[args.command](args.dir)


if __name__ == "__main__":
    sys.exit(main())
