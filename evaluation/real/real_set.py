"""
The real-resume test set (folder resumes_real/, git-ignored: it holds personal data).

    resumes_real/
      raw/                 r001.pdf r002.docx r003.txt   originals, never edited
      clean/               r001.txt ...                   text from the app's own reader, personal details removed
      labels.csv           id,label,also_ok,level,source,consent,notes   (you fill it in)
      _id_map.csv          id,original file name: the ONLY place the original names are kept (never printed)
      labels_allowed.txt   the 49 labels you may use (copy from it, no typos)
      redact_names.txt     one name per line to remove: your own, friends', college, city
      MANIFEST.sha256      written by `freeze`; the evaluation refuses a set that no longer matches it

Used by prepare_real.py (sheet / check / clean / freeze) and evaluate_real.py. Nothing here ever trains a model.
"""
import csv
import datetime
import hashlib
import os
import re
import subprocess

from features.evidence import heading_of
from features.ranking import PROFILES
from features.skills import extract_skills_from_text

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_DIR = os.path.join(PROJECT_DIR, "resumes_real")
HEADER = ["id", "label", "also_ok", "level", "source", "consent", "notes"]
LEVELS = ("fresher", "experienced")
EXTENSIONS = (".txt", ".pdf", ".docx")          # the same types the app accepts
ID_PATTERN = re.compile(r"^r\d{3,}$")
MAX_ALSO_OK = 2
MIN_PER_CLASS = 5                               # per-class results need at least this many resumes
MANIFEST = "MANIFEST.sha256"
ID_MAP = "_id_map.csv"
FORMULA_STARTS = ("=", "+", "-", "@", "\t", "\r")   # a spreadsheet would run a cell that starts like this
PHONE_MIN_DIGITS = 10                           # fewer digits than a mobile number: probably a year range or a mark
FIRST_LINE_MAX_WORDS = 4                        # a name line is short

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
URL = re.compile(r"(?:https?://|www\.)\S+|\b(?:[a-z0-9-]+\.)?(?:linkedin|github)\.com\S*", re.I)
PHONE_CANDIDATE = re.compile(r"(?<!\w)\+?\d[\d \t().-]{6,}\d(?!\w)")
PII_LABELS = (r"address|dob|d\.o\.b\.?|date of birth|father'?s?\s*name|mother'?s?\s*name|aadhaar|aadhar|"
              r"pan(?:\s*(?:no|number|card))?|passport(?:\s*(?:no|number))?|marital status|nationality|gender|sex|religion")
PII_LINE = re.compile(rf"^\s*(?:(?:permanent|current|present|residential|postal|home|communication)\s+)?(?:{PII_LABELS})\s*[:\-–]",
                      re.I)
NAME_LINE = re.compile(r"^[A-Z][a-z]+(?:\s+[A-Z][a-z.]+){1,2}$")
# words that make a capitalised two-word line a section heading ("Career Objective"), not a name
HEADING_WORDS = {"summary", "objective", "profile", "skills", "projects", "education", "experience", "certifications",
                 "achievements", "details", "career", "professional", "technical", "personal", "contact", "declaration"}


def folder_problem(folder):
    """Why this folder must not hold resumes, or "". A folder inside the repo is only allowed when git already
    ignores it: otherwise `git add -A` would commit personal data. Folders outside the repo are fine."""
    inside = os.path.realpath(folder)
    root = os.path.realpath(PROJECT_DIR)
    if os.path.commonpath([inside, root]) != root:
        return ""
    probe = os.path.join(inside, "labels.csv")               # a file in the folder is ignored iff the folder is
    try:
        ignored = subprocess.run(["git", "check-ignore", "-q", probe], cwd=root, capture_output=True).returncode == 0
    except OSError:
        return "this folder is inside the repo and git is not available to check that it is git-ignored"
    if ignored:
        return ""
    return ("this folder is inside the repo but NOT git-ignored, so its resumes could be committed. "
            "Use the default resumes_real/, add the folder to .gitignore, or pick a folder outside the repo")


def path_in(real_dir, *parts):
    return os.path.join(real_dir, *parts)


def allowed_labels():
    """The 42 classifier careers + the 7 fresher careers."""
    return sorted(PROFILES)


# ---------------------------------------------------------------- sheet and labels

def make_sheet(real_dir):
    """Create the folders and helper files, and add a blank labels.csv row for every raw file not listed yet.
    Existing rows are never changed."""
    for folder in ("raw", "clean"):
        os.makedirs(path_in(real_dir, folder), exist_ok=True)
    with open(path_in(real_dir, "labels_allowed.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(allowed_labels()) + "\n")
    names_path = path_in(real_dir, "redact_names.txt")
    if not os.path.exists(names_path):
        with open(names_path, "w", encoding="utf-8") as f:
            f.write("# One name per line, removed from every resume (whole words, any case).\n"
                    "# List each form you want gone: full name AND first name AND college AND city.\n")
    labels_path = path_in(real_dir, "labels.csv")
    if not os.path.exists(labels_path):
        with open(labels_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(HEADER)
    renamed = give_ids(real_dir)
    known = {row["id"] for row in read_labels(real_dir)}
    added = [stem for stem in sorted(raw_files(real_dir)) if stem not in known]
    with open(labels_path, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([[stem] + [""] * (len(HEADER) - 1) for stem in added])
    return {"added": added, "renamed": renamed}


def safe_cell(value):
    """A cell a spreadsheet will show as text, never run as a formula (the OWASP 'CSV injection' fix)."""
    return "'" + value if value.startswith(FORMULA_STARTS) else value


def unnamed_raw(real_dir):
    """File names in raw/ that are not ids yet. Callers print their COUNT, never the names."""
    folder = path_in(real_dir, "raw")
    if not os.path.isdir(folder):
        return []
    return [n for n in sorted(os.listdir(folder)) if os.path.isfile(path_in(folder, n))
            and not ID_PATTERN.match(os.path.splitext(n)[0])]


def give_ids(real_dir):
    """Rename every raw file whose name is not an id (r001, r002 ...) and note old -> new in _id_map.csv, which
    stays inside this folder. A person's file name is personal data: after this it appears nowhere else."""
    todo = unnamed_raw(real_dir)
    if not todo:
        return 0
    used = [int(i[1:]) for i in list(raw_files(real_dir)) + [r["id"] for r in read_labels(real_dir)] if ID_PATTERN.match(i)]
    number = max(used, default=0)
    map_path = path_in(real_dir, ID_MAP)
    fresh = not os.path.exists(map_path)
    with open(map_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if fresh:
            writer.writerow(["id", "original_file"])
        for name in todo:
            number += 1
            new_name = f"r{number:03d}" + os.path.splitext(name)[1].lower()
            os.rename(path_in(real_dir, "raw", name), path_in(real_dir, "raw", new_name))
            writer.writerow([f"r{number:03d}", safe_cell(name)])
    return len(todo)


def raw_files(real_dir):
    """{id: file name} for the files in raw/ that already have an id."""
    folder = path_in(real_dir, "raw")
    if not os.path.isdir(folder):
        return {}
    return {os.path.splitext(name)[0]: name for name in sorted(os.listdir(folder))
            if ID_PATTERN.match(os.path.splitext(name)[0])}


def read_labels(real_dir):
    """labels.csv as a list of dicts; also_ok becomes a list. Blank lines are skipped."""
    path = path_in(real_dir, "labels.csv")
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8-sig") as f:      # utf-8-sig: Excel adds a BOM
        rows = [{k: (v or "").strip() for k, v in record.items() if k} for record in csv.DictReader(f)]
    rows = [row for row in rows if any(row.values())]
    for row in rows:
        row["also_ok"] = [part.strip() for part in row.get("also_ok", "").split("|") if part.strip()]
    return rows


def row_problems(row, allowed):
    """What is wrong with one labels.csv row (empty list = fine)."""
    id_, label, also_ok = row.get("id", ""), row.get("label", ""), row.get("also_ok", [])
    found = []
    if not ID_PATTERN.match(id_):
        found.append(f"{id_}: id must look like r001")
    if not label:
        found.append(f"{id_}: no label")
    elif label not in allowed:
        found.append(f"{id_}: unknown label '{label}' (copy one from labels_allowed.txt)")
    found += [f"{id_}: unknown also_ok '{x}'" for x in also_ok if x not in allowed]
    if len(also_ok) > MAX_ALSO_OK:
        found.append(f"{id_}: at most {MAX_ALSO_OK} also_ok labels")
    if label and label in also_ok:
        found.append(f"{id_}: also_ok repeats the label")
    if row.get("level") not in LEVELS:
        found.append(f"{id_}: level must be fresher or experienced")
    if row.get("consent", "").lower() != "yes":
        found.append(f"{id_}: consent must be yes")
    return found


def check_set(real_dir):
    """{"problems", "warnings", "counts"}: every raw file has exactly one valid label row, and the reverse."""
    allowed = set(allowed_labels())
    rows, files = read_labels(real_dir), raw_files(real_dir)
    problems, seen = [], set()
    if not os.path.exists(path_in(real_dir, "labels.csv")):
        problems.append("labels.csv is missing: run `sheet` first")
    for row in rows:
        if row["id"] in seen:
            problems.append(f"{row['id']}: duplicate id")
        seen.add(row["id"])
        problems += row_problems(row, allowed)
        if row["id"] not in files:
            problems.append(f"{row['id']}: no file in raw/")
    if unnamed_raw(real_dir):
        problems.append(f"{len(unnamed_raw(real_dir))} file(s) in raw/ have no id yet: run `sheet` to rename them r001, r002 ...")
    for stem, name in files.items():
        if stem not in {row["id"] for row in rows}:
            problems.append(f"{stem}: file has no row in labels.csv")
        if not name.lower().endswith(EXTENSIONS):
            problems.append(f"{stem}: unsupported file type ({name})")
    counts = {}
    for row in rows:
        if row["label"] in allowed:
            counts[row["label"]] = counts.get(row["label"], 0) + 1
    warnings = [f"{label}: only {n} resume(s), per-class results need at least {MIN_PER_CLASS}"
                for label, n in sorted(counts.items()) if n < MIN_PER_CLASS]
    if not read_names(real_dir):
        warnings.append("redact_names.txt has no names: only emails, phones, links, address lines and the first line are removed")
    return {"problems": problems, "warnings": warnings, "counts": counts}


def load_rows(real_dir):
    """Rows ready for scoring: id, label, also_ok, level and the CLEAN text. Never reads raw/."""
    loaded = []
    for row in read_labels(real_dir):
        with open(path_in(real_dir, "clean", row["id"] + ".txt"), encoding="utf-8") as f:
            loaded.append({"id": row["id"], "label": row["label"], "also_ok": row["also_ok"],
                           "level": row["level"], "text": f.read()})
    return loaded


# ---------------------------------------------------------------- redaction and clean

def read_names(real_dir):
    path = path_in(real_dir, "redact_names.txt")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip() and not line.lstrip().startswith("#")]


def redact_text(text, names):
    """(clean text, what was removed). Personal details are deleted, not replaced by a token the model never saw.
    Automatic redaction misses things: skim every clean/ file before `freeze`."""
    counts = {"emails": 0, "phones": 0, "urls": 0, "pii_lines": 0, "names": 0, "first_line": 0}
    text, counts["first_line"] = drop_name_line(text)
    text, counts["emails"] = EMAIL.subn("", text)
    text, counts["urls"] = URL.subn("", text)
    removed_phones = []

    def phone(match):
        if sum(c.isdigit() for c in match.group()) >= PHONE_MIN_DIGITS:
            removed_phones.append(1)
            return ""
        return match.group()

    text = PHONE_CANDIDATE.sub(phone, text)
    counts["phones"] = len(removed_phones)
    kept = [line for line in text.splitlines() if not PII_LINE.match(line)]
    counts["pii_lines"] = len(text.splitlines()) - len(kept)
    text = "\n".join(kept)
    for name in sorted(names, key=len, reverse=True):          # "Anna Rao" before "Anna"
        text, n = re.subn(rf"(?<!\w){re.escape(name)}(?!\w)", "", text, flags=re.I)
        counts["names"] += n
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip() + "\n", counts


def drop_name_line(text):
    """Remove the first non-empty line when it looks like a name: 1-4 words, no digits, no known skill, not a heading."""
    lines = text.splitlines()
    first = next((i for i, line in enumerate(lines) if line.strip()), None)
    if first is None:
        return text, 0
    line = lines[first].strip()
    looks_like_name = (len(line.split()) <= FIRST_LINE_MAX_WORDS and not any(c.isdigit() for c in line)
                       and heading_of(line) is None and not extract_skills_from_text(line))
    if not looks_like_name:
        return text, 0
    return "\n".join(lines[:first] + lines[first + 1:]), 1


def possible_leftovers(text):
    """Line numbers (1-based) near the top that still look like a name (two or three capitalised words).
    Numbers, not the text, so resume text never reaches a terminal log: open the file and look."""
    top = [(number, line.strip()) for number, line in enumerate(text.splitlines(), start=1) if line.strip()][:5]
    return [number for number, line in top if NAME_LINE.match(line) and heading_of(line) is None
            and not HEADING_WORDS & set(line.lower().split())]


def read_with_app(path):
    """(text, error) from the app's own upload reader, so PDF/DOCX problems show up exactly as for a real user."""
    import app                                              # loads the model: only when we really clean
    from werkzeug.datastructures import FileStorage
    with open(path, "rb") as f:
        return app.read_upload(FileStorage(stream=f, filename=os.path.basename(path)))


def clean_set(real_dir, reader=read_with_app):
    """Write clean/<id>.txt for every raw file. Returns what was removed per file and any problems."""
    names, report = read_names(real_dir), {"cleaned": 0, "problems": [], "removed": {}, "leftovers": {}}
    os.makedirs(path_in(real_dir, "clean"), exist_ok=True)
    for stem, name in raw_files(real_dir).items():
        text, error = reader(path_in(real_dir, "raw", name))
        if error:
            report["problems"].append(f"{stem}: {error}")
            continue
        clean, removed = redact_text(text, names)
        if not clean.strip():
            report["problems"].append(f"{stem}: nothing left after redaction")
            continue
        with open(path_in(real_dir, "clean", stem + ".txt"), "w", encoding="utf-8", newline="\n") as f:
            f.write(clean)
        report["cleaned"] += 1
        report["removed"][stem] = removed
        if possible_leftovers(clean):
            report["leftovers"][stem] = possible_leftovers(clean)
    return report


# ---------------------------------------------------------------- freeze

def file_hash(path):
    """sha256 with line endings normalised, so an editor that rewrites CRLF/LF does not 'change' the set."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()


def manifest_entries(real_dir):
    """{relative path: hash} for labels.csv and every clean/*.txt as they are now."""
    entries = {"labels.csv": file_hash(path_in(real_dir, "labels.csv"))}
    folder = path_in(real_dir, "clean")
    for name in sorted(os.listdir(folder)):
        if name.endswith(".txt"):
            entries[f"clean/{name}"] = file_hash(path_in(folder, name))
    return entries


def digest_of(entries):
    return hashlib.sha256("\n".join(f"{h}  {p}" for p, h in sorted(entries.items())).encode()).hexdigest()


def freeze(real_dir):
    """Write MANIFEST.sha256 and return the set's digest. Refuses a set that fails the check or is not cleaned."""
    problems = check_set(real_dir)["problems"]
    problems += [f"{row['id']}: not cleaned yet (run `clean`)" for row in read_labels(real_dir)
                 if not os.path.exists(path_in(real_dir, "clean", row["id"] + ".txt"))]
    if problems:
        raise ValueError("cannot freeze: " + "; ".join(problems[:5]))
    entries = manifest_entries(real_dir)
    with open(path_in(real_dir, MANIFEST), "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# frozen {datetime.date.today().isoformat()}. Do not edit labels.csv or clean/ after this.\n")
        f.writelines(f"{h}  {p}\n" for p, h in sorted(entries.items()))
    return digest_of(entries)


def read_manifest(real_dir):
    """{path: hash} from MANIFEST.sha256, or None when the set is not frozen."""
    path = path_in(real_dir, MANIFEST)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        pairs = [line.rstrip("\n").split("  ", 1) for line in f if line.strip() and not line.startswith("#")]
    return {p: h for h, p in pairs}


def verify_manifest(real_dir):
    """What no longer matches the frozen manifest (empty list = the set is exactly as frozen)."""
    frozen = read_manifest(real_dir)
    if frozen is None:
        return [f"no {MANIFEST}: run `freeze` first (or use --unfrozen for a preliminary run)"]
    now = manifest_entries(real_dir)
    problems = [f"{p}: changed since freeze" for p in frozen if p in now and now[p] != frozen[p]]
    problems += [f"{p}: missing since freeze" for p in frozen if p not in now]
    problems += [f"{p}: added after freeze" for p in now if p not in frozen]
    return problems
