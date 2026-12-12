# Real-resume test set: collect, label, run

Why: the 81.8% / 95.2% in MODEL_CARD.md come from ResumeAtlas (cleaned, punctuation-free text). This set measures the
model on resumes that look like what people really upload. Everything under `resumes_real/` is personal data: it is
git-ignored and must never be committed, pasted into a chat or shared.

## 1. Collect (100 to 150 resumes, never fewer than 50)
- Only resumes whose owner said yes. Put `yes` in the `consent` column; rows without it are rejected.
- Real uploads: PDF, DOCX or TXT, as people have them. Do not retype or "fix" them, the PDF/DOCX extraction is part of what is measured.
- Mirror your users: mostly students and freshers, some 1-3 years experience, the usual college/Indian layouts (tables, two columns).
- Aim for at least 5 resumes in each class you care about (per-class numbers are shown only from 5), and at least 8 classes with 8+ each. Classes with fewer are still counted in the totals.
- Not from ResumeAtlas / LiveCareer, and not resumes you already used to build or tune the app.
- Decide the label BEFORE you run the model on the file, and never relabel after you have seen the model's answer.

## 2. Name and place the files
Drop the files into `resumes_real/raw/` under any name. `prepare_real.py sheet` renames each one to `r001.pdf`, `r002.docx` ... (an `r` plus 3 digits, in order of arrival) and writes old name -> id into `resumes_real/_id_map.csv`. That map is the only place the original names live: it is never printed, and it is inside the git-ignored folder. Every message and `labels.csv` use ids only.

## 3. Label (`resumes_real/labels.csv`, open in Excel or a text editor)
| column | what to put |
|---|---|
| id | `r001` (filled in by `sheet`) |
| label | ONE career copied from `labels_allowed.txt`: the role this person is clearly aiming for, judged from the headline, projects and skills |
| also_ok | optional, up to 2 other labels separated by `\|` that a fair reviewer would also accept (e.g. `SQL Developer\|Database`). Reported separately as "lenient"; the headline number counts only `label` |
| level | `fresher` or `experienced` |
| source | `friend`, `classmate`, `own` or `public` |
| consent | `yes` |
| notes | anything, no personal details |

Fresher careers (QA/Test Engineer, Data Analyst, SDE (Fresher), Technical Support Engineer, Graduate Engineer Trainee x3)
are valid labels, but the classifier cannot output them: those rows are scored on the "Fresher roles that fit you" line only.

## 4. Run
```
python evaluation/real/prepare_real.py sheet     # folders, labels_allowed.txt, redact_names.txt, blank label rows
#  put files in raw/, fill labels.csv, list every name to remove in redact_names.txt
#  (one per line: full name AND first name AND college AND city; each line is removed as a whole phrase)
python evaluation/real/prepare_real.py check     # every file has exactly one valid label (and the reverse)
python evaluation/real/prepare_real.py clean     # app's own reader, then emails, phones, links, address/DOB lines, names removed
#  OPEN EVERY FILE IN clean/ AND READ IT. Automatic removal misses things (a name inside a sentence, a street).
python evaluation/real/prepare_real.py freeze    # writes MANIFEST.sha256; after this do not edit labels.csv or clean/
python evaluation/real/evaluate_real.py          # top-1 / top-3 with 95% intervals, per class (5+), confusions, vs 81.8 / 95.2
```
- With at least 50 frozen resumes the aggregate numbers are written into MODEL_CARD.md between `<!-- real-set:start -->` and `<!-- real-set:end -->` (no ids, no text). Use `--no-card` to only print.
- A "not sure" threshold is suggested only with about 80+ classifier-scored resumes (40 per half). The script never edits code: if it says to, set `NOT_SURE_BELOW` in `features/confidence.py` by hand. If no threshold reaches 80% accuracy with at least 50% coverage, leave it `None`.
- `--unfrozen` runs a preliminary check on a set that is not frozen yet (marked PRELIMINARY, never writes the card).
- `--public --dir <folder>` scores a public supplement set: labelled "public set, not real uploads", never written to the model card.

## 5. Rules
- Never train on this set. `train.py` and `data/prepare_data.py` must not mention it (a test checks).
- Never tune on it. Run the final evaluation once per release; a changed or enlarged set gets a new `freeze` and is a new set.
- With n around 100 the interval is about 9 points either side: read the interval, not just the percentage.
