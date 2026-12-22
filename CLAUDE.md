# CareerPilotAI

A Flask web app that suggests a career path from resume text. Built by a CSE student as a first project. **The goal is to learn while improving it, not just to end up with rewritten code.**

## What it does

1. The user uploads a resume (.txt / .pdf / .docx, max 2 MB) or types/dictates skills.
2. An uploaded resume is analyzed in one step: skills found, Resume Score (ATS-style /100), one "Do this first" action with a short summary, the route from resume to career (skills found, then missing), Fix first (roadmap step + free courses per missing skill), top-3 careers, notes on the resume's own lines, then closed Tools sections: Try a skill, Match a job ad, Compare versions, Practice interviews, Remote jobs (Remotive API).
3. Typed text + **Send** gives the same (minus the Resume Score, the notes and Compare versions) for typed skills.

## Files

| File | Purpose |
|---|---|
| `app.py` | Flask app: loads `model.pkl`, reads uploads (pypdf, python-docx), top-3 prediction; routes `/`, `/report`, `/health`, `/api/simulate`, `/api/jd-match`, `/api/compare`. Upload limits: 2 MB file, `MAX_PDF_PAGES` 20, `MAX_SIMULATE_TEXT` 100,000 characters, DOCX zip `MAX_DOCX_ENTRIES` 500 / `MAX_DOCX_UNZIPPED` 25 MB (`ResumeTooLong` -> `TOO_LONG` message); DOCX text is read in document order incl. tables (`docx_lines`). `add_security_headers` sets the CSP and the other headers on every response (`SECURITY_HEADERS`) and `Cache-Control: no-store` on everything except `/static` |
| `static/js/theme-init.js` | Sets `data-theme` before the first paint. A file, not inline, because the CSP is `script-src 'self'`: **never add an inline `<script>` or inline handler** (`<script type="application/json">` data blocks are fine) |
| `features/confidence.py` | The "not sure" rule: `NOT_SURE_BELOW` (percent, `None` = off, the committed value). For UPLOADED RESUMES only, a top-1 below it shows a "best guess" banner (`data-not-sure` in `careers.html`, a line in the PDF); every card stays. Set by hand from `evaluate_real.py` output, never by a script |
| `evaluation/real/` (`real_set.py`, `real_metrics.py`, `prepare_real.py`, `evaluate_real.py`, `README.md`) | Real-resume test set tooling. `resumes_real/` (git-ignored, personal data: never commit, paste or train on it) holds `raw/`, `clean/`, `labels.csv`, `labels_allowed.txt`, `redact_names.txt`, `MANIFEST.sha256`. `prepare_real.py sheet/check/clean/freeze`; `evaluate_real.py` scores `model.pkl` on the frozen clean text only (top-1/top-3 with 95% intervals, per class from 5 resumes, confusions, vs 81.8/95.2) and writes aggregates into MODEL_CARD.md between `real-set` markers at 50+ resumes; `--public` = supplement set, never written to the card. How-to: `evaluation/real/README.md` |
| `.github/workflows/tests.yml` | GitHub Actions: `python -m pytest -q` on Python 3.12.6 for pushes to `main` and pull requests; every action pinned to a commit SHA (`tests/test_workflows.py`) |
| `tests/test_uploads.py`, `tests/test_security_headers.py` | PDF/DOCX limits and table reading; security headers, CSP rules, no inline script |
| `features/` | One module per feature: `text_cleaning`, `skills`, `resume_score` (weights in `SCORE_WEIGHTS`), `roadmap`, `courses`, `simulator`, `jobs` (Remotive: one shared feed, 4 s timeout, 6-hour cache (Remotive terms: max ~4 calls/day), `None` = API failed; shows only titles that match `job_keywords`, never filler; page must credit Remotive), `careers` (display names, `is_career_name`: a skill that is also a career is left out of "Other skills found") |
| `features/route.py` | The route: `build_route` orders the stops (proven, coursework, claimed, missing, career) and gives each a level (height); `fix_steps` lists what "Fix first" shows. Used by `route.html`, `fix_first.html` and the PDF |
| `features/notes.py` | Notes on the resume's own lines (`proven`, `weak`, `number`, `missing`), from `evidence.py`, the score checks and `jd_match.suggest_lines`. `highlighted()` splits a line into parts so the template can put `<mark>` around the exact skill and still escape every part. `fix` tells "Fix these" from "Already working". Uploaded resumes only |
| `features/readiness.py` | `first_step()` (the one action under "Do this first": text, link, target) and `summary()` (match, strongest skills, missing skills), the top of the page and the PDF. `readiness()` is the level used by Compare versions. States what was found: **never write "Ready to apply" or any advice to apply**, on the page or in the PDF. The rule's thresholds are design choices |
| `roadmaps.json` | 3 stages x 3 steps per career; each step has a `skill` keyword used to tick it |
| `interview.json` + `features/interview.py` | 10 practice questions per career (`question`, `skill` = a `career_profiles.json` skill name, one-line `tip`), written for the app; plain ASCII (PDF core font). Shown for the top career (`interview.html` partial + PDF) |
| `features/compare.py` | "Compare versions": `snapshot()` runs the page's analysis on one version against version 1's top career, `compare_versions()` turns two snapshots into before/after/change rows + a finding. Route `POST /api/compare` (shared `read_upload()` checks, rate-limited, nothing stored); it returns `after_text` so `/report` can redo the comparison for the PDF. Changes carry a `direction` (better/worse/None) shown in green / red next to the sign |
| `features/jd_match.py` | Job description match (`POST /api/jd-match`): half TF-IDF word overlap, half JD skills found; gaps in the order the ad names them (`skills.skill_position`), "not yet proven in a project", line suggestions |
| `features/resume_check.py` | Not-a-resume check in `read_upload` (home + compare uploads): blocked only when ALL three fail: fewer than 2 resume sections (`evidence.heading_of`), fewer than 2 known skills, under 80 words (a headingless CV passes on skills or length) -> "This doesn't look like a resume" instead of a report |
| `features/rate_limit.py` | In-memory per-IP limit (20 / 60 s) on `/api/*` and `/report`. `client_ip()` trusts the `True-Client-IP` header (set by Cloudflare) ONLY when `RENDER=true` (Render sets it); anywhere else a client can send that header itself, so the socket address (`request.remote_addr`) is used |
| `courses.json` | Free resources per skill; only URLs verified with HTTP 200 (2026-10-20). Never add unverified links |
| `templates/partials/` | One Jinja partial per section/card; `macros.html` has `icon()` (Lucide SVGs), `mark()` (route markers, one shape per kind) and `tool_summary()` |
| `static/css/theme.css` | Design tokens ("your career as a flight plan": neutral page, sage route panel, magenta route, blue gaps): CSS variables for colors, type, spacing, radius, light + dark (`data-theme` + `prefers-color-scheme`). The only file with colour values |
| `static/css/app.css` | Component and layout styles; uses only the variables from `theme.css` |
| `DESIGN.md` | The design system in words: tokens, what each colour means, the route, report order, components, wording, do's and don'ts. Keep it in sync with `theme.css` |
| `static/img/` + `tools/make_brand_assets.py` | Logo, favicons, OG image (rebuild with the script, don't hand-edit the PNGs) |
| `features/report.py` | PDF report (fpdf2, core Helvetica: text goes through `latin1()`), in the page's order and wording; route `POST /report` in app.py. The page and the PDF both use `app.analyze()` |
| `data/sample_resume.txt` | Fictional sample resume for "Try with a sample resume" (`sample=1` form value) |
| `static/js/app.js` | All page JS: theme toggle (localStorage), ARIA tabs, drop zone, loading steps, mic, smooth scroll, simulator fetch |
| `train.py` | Honest evaluation (held-out test + CV inside a Pipeline), trains final model, saves `model.pkl`. `--quick` skips evaluation |
| `data/prepare_data.py` | Downloads + cleans ResumeAtlas, saves `data/resumes.parquet` (~20 MB, git-ignored; `train.py` rebuilds it if missing) |
| `data/fetch_sources.py` | Downloads O*NET 31.0 + ESCO v1.2.1 (API, occupations pinned by URI) into `data/raw/` (git-ignored); caches each ESCO response, retries 2/4/8 s, writes `data/raw/esco/fetch_log.json` |
| `data/build_synonyms.py` + `skill_synonyms.json` | Synonyms per skill, kept by source (`esco`, `onet`, `india`). Rebuild with the script, never hand-edit the JSON. `has_skill` accepts them; R, Go and B.E./B.Tech use context rules in `SPECIAL_SKILL_PATTERNS` instead |
| `data/build_profiles.py` + `career_profiles.json` | Weighted key skills for all 49 careers, each with its evidence. New careers: ESCO essential 1.0 / optional 0.6 + O*NET hot 0.5 / listed 0.25 (else India-list 0.5; DSA for SDE (Fresher) 1.0, source `india-hiring`, approved by the owner), plus `parents` (the classifier careers they grow out of). Existing: share of TRAINING-split resumes + O*NET bonus. Rebuild with the script; it stops on a made-up ESCO citation |
| `features/ranking.py` | Career ranking. Top 3 = the classifier alone (its own probability as the percent, strong/moderate/weak band, "Matched on" = top weighted matched key skills). "Fresher roles that fit you" (`fresher_roles`, max 2, no band): a new career whose parent is in the top 3 and whose skill score (share of its key-skill weight matched) beats that parent's. Kept apart because mixing them cost 6.6 points of held-out top-1. `app.predict_top_careers` calls it |
| `evaluation/validation_set.jsonl` + `evaluation/check_ranking.py` | Synthetic 60-resume VALIDATION set (same career mix as the India set). `python evaluation/check_ranking.py`: top-1/top-3 for existing careers, and how often a new career shows in "Fresher roles that fit you" |
| `MODEL_CARD.md` + `evaluation/final/` | Final evaluation (run once per release): main vs branch on the ResumeAtlas held-out 20% and the India set, load time and memory, rejected ranking designs, limits. The scripts in `evaluation/final/` reproduce it |
| `evaluation/india_test_set.jsonl` | FROZEN 60-resume India test set (sha256 in MODEL_CARD.md). Never edit, never tune on it |
| `evaluation/india_test_set_v2.jsonl` + `evaluation/check_fresher_rule.py` | FROZEN 64-resume set v2 (8 per new career, sha256 in MODEL_CARD.md), used once for the Phase 5 fresher-line rule check (old rule vs "within 0.04 of the parent", rejected). Never edit, never tune on it; a new rule needs a new set |
| `model.pkl` | Committed trained model (10 MB). Retrain locally and commit it; Render doesn't train |
| `skills.json` | Per career: `skills` (8 key skills; the 42 classifier careers: chosen by how often that category's resumes mention them; the 7 new careers: the top 8 by weight in `career_profiles.json`) and `job_keywords` (job-title words). Loaded only by `features/skills.py` (`CAREER_SKILLS`, `JOB_KEYWORDS`) |
| `templates/index.html` | Page layout (head, top bar, hero, results/preview, footer) |
| `tests/` | pytest (`pytest.ini` sets the path) |
| `chatbot.py` | CLI demo, loads `model.pkl` |
| `render.yaml` | Render blueprint: build is only `pip install`, start runs gunicorn on `$PORT`; Python pinned to 3.12.6 (also `.python-version`) to match the training machine |

## How to run

```
pip install -r requirements.txt
python train.py        # full evaluation (~5 min) + create model.pkl
python app.py          # http://localhost:10000
python -m pytest
```

## Model

- `TfidfVectorizer(preprocessor=normalize_text, stop_words='english', ngram_range=(1, 1), sublinear_tf=True, min_df=2, max_features=50000)`
- `CalibratedClassifierCV(LinearSVC(C=0.5, class_weight='balanced'), cv=3, ensemble=False)`
- Unigrams only because bigrams needed ~930 MB RAM to train. Training peaks at ~434 MB (local only now).
- `train.py` stores `model.trained_with_sklearn`; `app.py` logs it vs the installed version at startup.
- Held-out test (42 careers, after label fixes): 81.8% accuracy, macro F1 0.81, top-3 95.2%.

## Dataset facts (checked)

- ResumeAtlas (MIT), 13,389 rows, 43 categories → 10,337 resumes, 42 categories after cleaning + label fixes (Blockchain 35 … Education 449).
- Text is pre-cleaned by the authors: lowercase, punctuation **deleted** ("asp.net" → "aspnet"). `features/text_cleaning.normalize_text` makes user text match.
- The name placeholder "claire" appeared in ~60% of resumes and sometimes replaced letters ("wiclaireh"); removed in `prepare_data.py`.
- Label fixes in `prepare_data.fix_labels`: Data Science science teachers without data tools -> Education (86); "Management" dropped.
- "Advocate" keeps its label but is shown as "Advocate, Legal & Social Services" via `features/careers.display_name`. Use `display_name()` / the `display_name` Jinja filter for anything user-facing; keep the model label for lookups and job search.
- "Testing" is software testing.

## Rules for working on this project

- **Explain first.** Before each change, say in 2–3 sentences what is changing and why.
- **Keep it simple.** Code should be easy for a beginner to read. No big refactors unless the user asks.
- **Feature logic goes in `features/`**, with pytest tests; keep all tests passing.
- UI: use the tokens in `static/css/theme.css` (flight-plan style, see `DESIGN.md`: neutral page, B612; green ONLY for the route panel, magenta ONLY for the route and proven markers (in dark mode also the main button; in light mode that button is ink), blue ONLY for what is missing or to fix; text, links, bars and focus are ink; green/red only for better/worse; never colour alone; corners from the tokens: 8px controls, 14px cards and the route panel; no shadows, gradients, pills or icon tiles; no brackets in headings and labels). No inline styles, no inline JS handlers, no emoji icons (use `icon()`), no Bootstrap. Bars are `<progress>`; must work at 390, 820 and 1366 px, light and dark. `tests/test_ui.py` checks these rules.
- **After each step/part:** say exactly how to test it, and commit (or suggest a commit message, if not asked to commit). Don't push unless asked.
- Teach as we go: when a change touches an ML or web concept, briefly explain the idea.
