# CareerPilot AI

A Flask web app that reads your resume (or the skills you type), predicts the career it fits best, scores the resume like an ATS would, and shows what to learn next, with free resources and a "what if" simulator.

**Live:** https://careerpilotai-1.onrender.com

## Screenshots

Screenshots use the sample resume `tests/fixtures/good_resume.txt` and **sample job data** (the live jobs list changes every day). The design reads like a printed career report: warm paper, black ink, Newsreader headings, and one blue accent kept for the score, the confidence figure and the career-match bars.

| Career report, desktop, light (sample job data) | Career report, desktop, dark (sample job data) |
|---|---|
| ![Career report in light mode, with sample job data](docs/screenshots/after-result-desktop-light.png) | ![Career report in dark mode, with sample job data](docs/screenshots/after-result-desktop-dark.png) |

| Career report, phone 390 px, light | Career report, phone 390 px, dark | Before the redesign |
|---|---|---|
| <img src="docs/screenshots/after-result-mobile-light.png" alt="Career report on a phone in light mode, with sample job data" width="240"> | <img src="docs/screenshots/after-result-mobile-dark.png" alt="Career report on a phone in dark mode, with sample job data" width="240"> | <img src="docs/screenshots/before-result-mobile-dark.png" alt="The old single-column design, with sample job data" width="240"> |

| Home, desktop, light | Home, desktop, dark |
|---|---|
| ![Home page in light mode: headline beside the upload card](docs/screenshots/after-home-desktop-light.png) | ![Home page in dark mode](docs/screenshots/after-home-desktop-dark.png) |

| Home, phone 390 px, light | Home, phone 390 px, dark | Loading steps | Link preview (1200 x 630) |
|---|---|---|---|
| <img src="docs/screenshots/after-home-mobile-light.png" alt="Home page on a phone in light mode" width="200"> | <img src="docs/screenshots/after-home-mobile-dark.png" alt="Home page on a phone in dark mode" width="200"> | ![Loading state with steps](docs/screenshots/after-loading-desktop-light.png) | ![Link preview card](docs/screenshots/og-image.png) |

All screenshots (before/after, 1440 px and 390 px, light and dark) are in [`docs/screenshots/`](docs/screenshots/). The design rules (colours, type, radius, components) are in [`DESIGN.md`](DESIGN.md).

## Features

| Feature | What it does |
|---|---|
| **One-click resume analysis** | Upload a `.txt`, `.pdf` or `.docx` (max 2 MB). Skills, prediction, score and everything below appear right away. |
| **Try with a sample resume** | One click analyzes a built-in, fictional resume (`data/sample_resume.txt`), so visitors can see everything without uploading. |
| **Download report (PDF)** | A clean 1-2 page PDF of the results (career matches, score + tips, skill gap, roadmap, courses), built with fpdf2 at `POST /report`. |
| **Top 3 careers** | 42 career categories, with confidence percentages. Works for uploaded resumes and for typed or spoken skills (🎤, Chrome). |
| **Resume Score** | ATS-style score out of 100 with a breakdown (sections, length & readability, action verbs, measurable impact, skill match, red flags), a ✓/✗ checklist and 3–5 tips that quote your resume. Weights live in `SCORE_WEIGHTS` in `features/resume_score.py`. |
| **Skill Gap Analyzer** | The 8 key skills of your top career (`skills.json`), split into "you have" and "to learn next". |
| **Career Roadmap** | Beginner → Intermediate → Job-ready steps for your top career (`roadmaps.json`). Steps you already cover are ticked; missing ones come first. |
| **Course Recommender** | 1–2 free resources per missing skill (official docs, Kaggle Learn, freeCodeCamp, Microsoft Learn, NPTEL, Khan Academy…). Every link in `courses.json` was checked to return HTTP 200 on 2026-10-20; skills without one get a YouTube search link. |
| **What-If Simulator** | Tick missing skills, click Simulate, and see before → after for the top 3 careers, confidence, skill gap and resume score. |
| **Live remote jobs** | Jobs for your top career from the [Remotive API](https://remotive.com/api/remote-jobs) (4 s timeout, feed cached for 6 hours, i.e. at most 4 calls a day as Remotive's terms advise). Jobs whose title contains one of the career's `job_keywords` (`skills.json`) come first; if fewer than 3 match, other jobs fill the list marked **Related**. If the API fails, the page says "Live jobs are unavailable right now". Note: Remotive's free API currently returns the same ~10 jobs whatever you search for, so many careers only get Related jobs. |

## Dataset

**ResumeAtlas** by Heakl et al. ([Hugging Face](https://huggingface.co/datasets/ahmedheakl/resume-atlas), [paper](https://arxiv.org/abs/2406.18125), [code](https://github.com/noran-mohamed/Resume-Classification-Dataset)), licensed **MIT** according to its dataset card. All credit for the data goes to the authors.

`data/prepare_data.py` downloads a pinned revision and cleans it:

| Step | Resumes left |
|---|---|
| Downloaded | 13,389 (43 categories) |
| Drop resumes with >5% words broken by the "claire" name placeholder | 13,332 |
| Drop resumes under 50 words | 13,312 |
| Drop texts that appear with two different categories | 12,933 |
| Drop exact duplicates | 11,847 |
| Drop near-duplicates (cosine similarity > 0.9) | 10,646 |
| Label fixes: move 86 "Data Science" science-teacher resumes (no data tools) to Education; drop "Management" (309) | **10,337** (42 categories) |

Smallest category: Blockchain (35). Largest: Education (449). The result is saved as `data/resumes.parquet` (20 MB, not committed: `train.py` rebuilds it automatically when it's missing).

## Model and honest accuracy

TF-IDF on single words + a calibrated LinearSVC, in one scikit-learn `Pipeline`. The same `normalize_text()` cleans both the training data and your resume, so they look alike to the model.

Evaluation (`python train.py`): 20% of resumes are locked away as a test set. Models are compared with 3-fold stratified cross-validation on the other 80%, with the whole Pipeline re-fit inside every fold (no leakage).

| Model (after label fixes, 42 careers) | CV accuracy | CV macro F1 | CV top-3 accuracy |
|---|---|---|---|
| TF-IDF + LogisticRegression | 79.5% | 0.794 | 93.1% |
| **TF-IDF + calibrated LinearSVC** | **80.5%** | **0.805** | **94.2%** |

Chosen model on the held-out test set: **81.8% accuracy, macro F1 0.810, top-3 accuracy 95.2%**.

Weakest categories (test F1): Blockchain 0.67, React Developer 0.69, Consultant 0.69, BPO 0.70, Web Designing 0.72.

Before the label fixes (43 careers) the same model scored 80.2% / 0.799 / 93.6% on its test set, with Management (F1 0.35) as the weakest category. The two test sets are not identical (labels changed and Management was removed), so the comparison is indicative, not exact.

**Limitations**
- **Label noise we fixed** (rules in `data/prepare_data.py`, `fix_labels`):
  - "Data Science" contained many school science teachers. A Data Science resume that mentions teaching (teacher, classroom, grade, lesson, students) and **none** of the data tools (python, sql, statistics, R programming, tableau, power bi, data analysis, spark, pandas, machine learning, …) is moved to Education. 86 moved; a random sample of 10 was checked by hand and all were teachers/instructors.
  - "Management" was dropped: it's a job level found in every industry, not a career path, and the model only got 26% of them right.
  - "Advocate" mixes lawyers (~28%) and victim/patient/customer advocates (~46%). The labels are kept (the model gets 88% right), but the page shows it as **"Advocate (Legal & Social Services)"** (`features/careers.py`).
- Using word pairs (bigrams) was about 1–2 points more accurate, but training needed ~930 MB RAM, more than Render's free tier allows.
- The old version claimed 99.5% on a small dataset where every resume appeared ~6 times. That was data leakage.

## Run it locally (Windows PowerShell)

```powershell
git clone <your-repo-url>
cd CareerPilotAI
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# model.pkl is already in the repo, so you can skip training.
# To retrain (downloads the dataset the first time):
python train.py           # full evaluation (~4 min) + creates model.pkl
# or: python train.py --quick   (no evaluation, ~1 min)
python app.py             # open http://localhost:10000
python -m pytest          # run the tests
python chatbot.py         # command-line version
```

Debug mode is off by default. To turn it on locally: `$env:FLASK_DEBUG="1"; python app.py`

To rebuild the dataset from Hugging Face: `python data/prepare_data.py`

## Deploy to Render

`render.yaml` is a Render Blueprint. Step-by-step instructions: [DEPLOY.md](DEPLOY.md). Short version: **New → Blueprint → pick this repo**.

- Build: `pip install -r requirements.txt` only. Render does **not** train; it uses the committed `model.pkl` (10 MB).
- Start: `gunicorn app:app --bind 0.0.0.0:$PORT`
- Python is pinned to 3.12.6 (`PYTHON_VERSION` in `render.yaml` and `.python-version`), and `requirements.txt` pins scikit-learn 1.5.1, the same versions that trained `model.pkl`. At startup the app logs `Model trained with scikit-learn X, installed scikit-learn Y` and warns if they differ.
- After retraining locally, commit the new `model.pkl`.

## Post-deploy checks

### Is a spoofed `True-Client-IP` header ignored? (Cloudflare in front of Render)

On Render the app trusts `True-Client-IP` to tell visitors apart for the rate limit (20 requests per 60 s on `/api/*` and `/report`). That is only safe if Cloudflare overwrites or drops a copy sent by the client. This cannot be checked from the code, so check the live site once after each change to the Cloudflare setup. (Cloudflare adds `True-Client-IP` itself only on some plans, or through a Transform Rule that sets it from `CF-Connecting-IP`.)

Send 25 requests, each claiming a different fake IP, from one machine. Replace the URL with yours. In PowerShell use `curl.exe`, not `curl`:

```
for i in $(seq 1 25); do curl -s -o /dev/null -w "%{http_code} " -X POST -H "Content-Type: application/json" -H "True-Client-IP: 203.0.113.$i" -d "{}" https://YOUR-SITE/api/simulate; done; echo
```

`/api/simulate` answers `400` to an empty body and `429` once you pass the limit, so the status codes show which IP the app counted.

- **Pass:** `400` about 20 times, then `429` for the rest. Your real IP was counted, so the fake headers were ignored or overwritten.
- **Fail:** `400` all 25 times. Each fake IP got its own allowance, so anyone can dodge the rate limit. Fix the Cloudflare rule so it overwrites `True-Client-IP`, or set `RENDER` to something other than `true` so the app uses the socket address (behind a proxy that would then count every visitor as one IP, so fix the Cloudflare rule instead).

Wait 60 seconds before running it again, because the limit is per minute.

## Project files

| Path | Purpose |
|---|---|
| `app.py` | Flask routes: `/` (the page) and `/api/simulate` (What-If Simulator) |
| `features/` | One module per feature: `text_cleaning`, `skills`, `resume_score`, `roadmap`, `courses`, `simulator`, `jobs`, `careers` |
| `train.py` | Evaluation + training, saves `model.pkl` |
| `data/prepare_data.py` | Downloads and cleans ResumeAtlas |
| `skills.json`, `roadmaps.json`, `courses.json` | Per career: key `skills` + `job_keywords`; roadmaps; free courses per skill |
| `templates/` | `index.html` (layout) + `partials/` (one file per section/card, `macros.html` for icons and the score ring) |
| `static/css/theme.css` | Design tokens: colours, type, spacing, radius, light + dark (see `DESIGN.md`) |
| `static/css/app.css` | Components and layout, using only the tokens from `theme.css` |
| `static/img/` | Logo (`logo.svg`, `logo-dark.svg`), favicons (`favicon.svg`, 32 px PNG, 180 px apple-touch-icon) and the 1200 x 630 link preview `og-image.png` |
| `tools/` | `make_brand_assets.py` rebuilds everything in `static/img/` (dev only, needs Pillow); `og-image.html` is the source of the link preview |
| `static/js/app.js` | Theme toggle, tabs, drag-and-drop upload, loading state, microphone, What-If Simulator |
| `tests/` | pytest tests |
| `chatbot.py` | Command-line version |
| `render.yaml` | Render deployment |
