"""Tests for the redesigned page: structure, accessibility hooks and design-system rules."""
import io
import re

import pytest

import app
from features.skills import CAREER_SKILLS

SAMPLE_JOBS = [
    {"title": "Data Scientist", "company": "Acme", "url": "https://example.com/1", "location": "EU"},
    {"title": "Senior Data Scientist", "company": "Beta", "url": "https://example.com/2", "location": "EU"},
]


def page(monkeypatch, data=None, jobs=SAMPLE_JOBS):
    monkeypatch.setattr(app, "fetch_job_listings", lambda title, limit=5: jobs)
    client = app.app.test_client()
    if data is None:
        return client.get("/").get_data(as_text=True)
    return client.post("/", data=data, content_type="multipart/form-data").get_data(as_text=True)


def resume_page(monkeypatch, jobs=SAMPLE_JOBS):
    with open("tests/fixtures/good_resume.txt", "rb") as f:
        return page(monkeypatch, {"resume_file": (io.BytesIO(f.read()), "cv.txt")}, jobs)


def card_order(html):
    return re.findall(r'data-card="(\w+)"', html)


def section(html, name):
    """The HTML of one report section, up to the next one."""
    return re.split(r'data-card="', html.split(f'data-card="{name}"')[1])[0]


# --- layout ------------------------------------------------------------------------

def test_the_report_is_in_reading_order(monkeypatch):
    # one column in this order at every width: no grid areas that reorder it
    assert card_order(resume_page(monkeypatch)) == [
        "route", "fix", "careers", "notes", "score", "whatif", "jd", "compare", "interview", "jobs"]


def test_typed_skills_have_no_notes_score_or_compare_but_keep_the_order(monkeypatch):
    html = page(monkeypatch, {"input_text": "linux, aws, a little git"})
    assert card_order(html) == ["route", "fix", "careers", "whatif", "jd", "interview", "jobs"]
    assert "Upload a resume to see which skills it proves, notes on your own lines and a score." in html


def test_the_report_opens_with_one_action_and_then_the_facts(monkeypatch):
    html = resume_page(monkeypatch)
    assert '<h1 class="results-title" id="results-title">Your route to Data Science</h1>' in html
    top = html.split('id="results-title"')[1].split('class="jump"')[0]
    assert top.index("Do this first") < top.index("data-summary") and top.count("data-first-step") == 1
    assert '<a class="btn btn-primary" href="#fix-first">See the steps</a>' in top
    assert re.findall(r"<dt>([^<]+)</dt><dd>([^<]+)</dd>", top) == [
        ("60% match, strong", "7 of 8 key skills found"), ("Strongest skills", "Python, SQL, Tableau"),
        ("Missing skills", "R")]
    assert '<p class="score-figure"><span>92</span> out of 100</p>' in section(html, "score")


def test_the_main_sections_are_open_and_the_tools_are_closed(monkeypatch):
    html = resume_page(monkeypatch)
    for name in ["whatif", "jd", "compare", "interview", "jobs"]:
        assert re.search(rf'<details class="tool" data-card="{name}"(?! open)', html), name
    for name in ["route", "fix", "careers", "notes", "score"]:
        assert re.search(rf'<section [^>]*data-card="{name}"', html), name


def jump_menu(html):
    nav = html.split('<nav class="jump" aria-label="Jump to a section">')[1].split("</nav>")[0]
    return re.findall(r'<a href="#([\w-]+)">([^<]+)</a>', nav)


def test_the_jump_menu_lists_the_sections_in_order_and_every_link_lands(monkeypatch):
    html = resume_page(monkeypatch)
    links = jump_menu(html)
    assert [name for _, name in links] == ["Route", "Fix first", "Careers", "Notes", "Score", "Tools"]
    places = [html.index(f'<section class="container" id="{target}"') for target, _ in links]
    assert places == sorted(places)
    # a sticky element only sticks inside its parent, so the menu must be a child of the whole report
    report = html.split('<section class="report"')[1].split('<nav class="jump"')[0]
    assert len(re.findall(r"<(?:section|div|header)\b", report)) == len(re.findall(r"</(?:section|div|header)>", report))


def test_a_new_analysis_does_not_keep_the_section_the_reader_jumped_to(monkeypatch):
    # without an action the form posts to the current address, "#fix-first" included, and the new report opens there
    for html in (resume_page(monkeypatch), app.app.test_client().get("/").get_data(as_text=True)):
        assert '<form method="POST" action="/" enctype="multipart/form-data" id="analyze-form" novalidate>' in html


def test_the_jump_menu_leaves_out_notes_and_score_for_typed_skills(monkeypatch):
    html = page(monkeypatch, {"input_text": "linux, aws"})
    assert [name for _, name in jump_menu(html)] == ["Route", "Fix first", "Careers", "Tools"]
    assert 'id="notes"' not in html and 'id="score"' not in html


def test_the_jump_menu_is_sticky_from_tablets_up_and_scrolls_on_phones():
    css = app.app.test_client().get("/static/css/app.css").get_data(as_text=True)
    assert "@media (min-width: 700px) { .jump { position: sticky;" in css
    assert "overflow-x: auto;" in css.split(".jump ul {")[1].split("}")[0]
    assert "outline-offset: -3px;" in css.split(".jump a:focus-visible {")[1].split("}")[0]    # not cut off by the scrolling row
    assert "--sticky-top: calc(var(--header-h) + var(--jump-h));" in css                       # links land below it


def test_the_page_has_no_brackets_around_the_match_band(monkeypatch):
    for html in (resume_page(monkeypatch), page(monkeypatch, {"input_text": "python, sql"})):
        assert not re.search(r"\((strong|moderate|weak|claimed|coursework)\)", html)


def test_home_page_shows_the_preview_not_results(monkeypatch):
    html = page(monkeypatch)
    assert 'class="preview"' in html
    assert 'id="results"' not in html


# --- top bar, input, footer --------------------------------------------------------

def test_top_bar_has_brand_dark_mode_toggle_and_github(monkeypatch):
    html = page(monkeypatch)
    assert 'id="theme-toggle"' in html and 'aria-label="Toggle dark mode"' in html
    assert 'href="https://github.com/Galvin70124O/CareerPilotAI"' in html
    assert "CareerPilot <span>AI</span>" in html


def test_theme_is_set_before_paint_from_saved_choice_or_system(monkeypatch):
    head = page(monkeypatch).split("</head>")[0]
    # a plain (not defer/async) script in <head> runs before the first paint; it is a file because the CSP forbids inline scripts
    assert re.search(r'<script src="/static/js/theme-init\.js"></script>', head)
    with open("static/js/theme-init.js", encoding="utf-8") as f:
        script = f.read()
    assert 'localStorage.getItem("theme")' in script
    assert "prefers-color-scheme: dark" in script


def test_upload_zone(monkeypatch):
    html = page(monkeypatch)
    assert 'class="dropzone" for="resume_file" data-dropzone' in html
    file_input = re.search(r'<input[^>]*id="resume_file"[^>]*>', html, re.S).group(0)
    assert 'name="resume_file"' in file_input and 'type="file"' in file_input
    for extension in [".pdf", ".docx", ".txt"]:
        assert extension in file_input
    assert "data-file-name" in html and "data-file-size" in html


def test_tabs_are_accessible(monkeypatch):
    html = page(monkeypatch)
    assert 'role="tablist"' in html
    assert html.count('role="tab"') == 2 and html.count('role="tabpanel"') == 2
    assert 'aria-controls="panel-upload"' in html and 'aria-controls="panel-text"' in html


def test_text_tab_is_open_after_typed_skills(monkeypatch):
    html = page(monkeypatch, {"input_text": "python, sql"})
    assert re.search(r'id="tab-text"[^>]*aria-selected="true"', html, re.S)
    assert re.search(r'id="panel-upload"[^>]*hidden', html, re.S)


def test_form_fields_have_labels(monkeypatch):
    html = page(monkeypatch)
    assert '<label class="field-label" for="input_text">' in html
    assert 'id="mic-button"' in html and 'aria-pressed="false"' in html


def test_loading_state_is_ready_but_hidden(monkeypatch):
    html = page(monkeypatch)
    assert re.search(r'<section class="loading" id="loading" hidden', html)
    assert 'role="status" data-loading-status' in html


def test_results_are_announced_and_can_be_restarted(monkeypatch):
    html = resume_page(monkeypatch)
    # focus moves to the report, so a screen reader reads its title (a live region would read the whole page)
    assert '<section class="report" id="results" tabindex="-1" aria-labelledby="results-title">' in html
    js = app.app.test_client().get("/static/js/app.js").get_data(as_text=True)
    assert "results.focus(" in js
    assert "data-analyze-another" in html and "Analyze another" in html


def test_footer_credits(monkeypatch):
    footer = page(monkeypatch).split('<footer class="footer">')[1]
    assert "ResumeAtlas" in footer and "MIT" in footer and "Remotive" in footer and "GitHub" in footer


# --- states ------------------------------------------------------------------------

def test_unreadable_file_shows_a_designed_alert(monkeypatch):
    html = page(monkeypatch, {"resume_file": (io.BytesIO(b"x"), "photo.png")})
    assert '<div class="alert" role="alert">' in html
    assert "We couldn't analyze that" in html


def test_no_jobs_is_one_line_not_a_section_to_open(monkeypatch):
    for result, line in [(None, "Live jobs are unavailable right now."), ([], "No Data Science jobs in the Remotive feed right now.")]:
        html = resume_page(monkeypatch, jobs=result)
        assert '<div class="tool tool-line" data-card="jobs">' in html
        assert line in section(html, "jobs")


def test_job_list_shows_every_job_and_the_credit(monkeypatch):
    html = resume_page(monkeypatch)
    assert html.count('class="job"') == 2 and "2 openings for Data Science" in html
    assert "Jobs from <a href=\"https://remotive.com\"" in html


# --- design-system rules -----------------------------------------------------------

@pytest.mark.parametrize("data", [
    None,
    {"input_text": "python, sql"},
    {"resume_file": (io.BytesIO(b"x"), "photo.png")},
])
def test_no_inline_styles_no_bootstrap_no_inline_handlers(monkeypatch, data):
    html = page(monkeypatch, data)
    assert not re.search(r'\sstyle="', html)
    assert "bootstrap" not in html.lower()
    assert not re.search(r'\son(click|change|load)=', html)


def test_resume_page_has_no_inline_styles_or_emoji(monkeypatch):
    html = resume_page(monkeypatch)
    assert not re.search(r'\sstyle="', html)
    assert not re.search("[\U0001F300-\U0001FAFF☀-⛿]", html)   # icons are SVG, not emoji


def test_css_and_js_are_linked_and_served(monkeypatch):
    html = page(monkeypatch)
    assert 'href="/static/css/app.css"' in html and 'src="/static/js/app.js"' in html
    assert html.index('href="/static/css/theme.css"') < html.index('href="/static/css/app.css"')   # tokens load first
    client = app.app.test_client()
    assert client.get("/static/css/app.css").status_code == 200
    theme = client.get("/static/css/theme.css")
    assert theme.status_code == 200
    text = theme.get_data(as_text=True)
    assert ':root[data-theme="dark"]' in text and "prefers-color-scheme: dark" in text
    for token in ["--route:", "--gap:", "--field:", "--board:", "--radius-lg:", "--space-4:"]:
        assert token in text, token
    assert client.get("/static/js/app.js").status_code == 200


def test_bars_are_progress_elements(monkeypatch):
    html = resume_page(monkeypatch)
    assert html.count('<progress class="bar') == 2            # one per check that lost marks


# --- title bar, skill names, score, fix first ------------------------------------------

def test_results_page_has_a_title_bar_instead_of_the_hero(monkeypatch):
    html = resume_page(monkeypatch)
    bar = html.split("data-compact-bar")[1].split('id="analyze-panel"')[0]
    assert re.search(r'data-compact-value title="cv\.txt">cv\.txt</p>', bar)
    assert 'id="edit-skills" aria-expanded="false" aria-controls="analyze-panel"' in bar
    assert "data-analyze-another" in bar and "Analyze another" in bar
    assert 'class="hero"' not in html and 'id="hero-title"' not in html   # (the tagline is still in the og: meta tags)
    assert re.search(r'id="analyze-panel" hidden', html)                  # editor closed until asked
    assert html.index("data-compact-bar") < html.index('data-card="route"')


def test_compact_bar_for_typed_skills(monkeypatch):
    html = page(monkeypatch, {"input_text": "linux, aws"})
    bar = html.split("data-compact-bar")[1].split('id="analyze-panel"')[0]
    assert "Typed skills" in bar and "linux, aws" in bar


def test_edit_skills_panel_is_prefilled_with_found_skills(monkeypatch):
    html = resume_page(monkeypatch)
    textarea = re.search(r'<textarea[^>]*id="input_text"[^>]*>(.*?)</textarea>', html, re.S).group(1)
    assert "python" in textarea and "sql" in textarea


def test_full_hero_only_without_results(monkeypatch):
    html = page(monkeypatch)
    assert 'class="hero"' in html and "data-compact-bar" not in html


def stops(html):
    """[(name, state)] of the route, as a screen reader hears it."""
    return re.findall(r'<span class="stop-name">([^<]+)</span><span class="sr-only">: </span><span class="stop-state">([^<]+)</span>',
                      section(html, "route"))


def test_the_route_is_an_ordered_list_with_a_word_for_every_stop(monkeypatch):
    html = resume_page(monkeypatch)
    route = stops(html)
    assert route[0] == ("Your resume", "Start") and route[-1] == ("Data Science", "Top match")
    assert ("Python", "Proven") in route and ("SQL", "Proven") in route
    assert route[-2] == ("R", "Missing")                                    # "R", not "r"; missing comes last
    assert '<ol class="route" role="list" aria-label="Route to Data Science, in order">' in html


def test_the_simulator_shows_display_names_and_sends_internal_ones(monkeypatch):
    whatif = section(resume_page(monkeypatch), "whatif")
    assert '<input type="checkbox" value="r">' in whatif                   # the value stays the internal name
    assert "</svg>R</span>" in whatif


def score_rows(html):
    rows = re.findall(r'<h3>([^<]+)</h3>\s*<span class="check-value">(\d+) / (\d+)</span>\s*'
                      r'<progress class="bar" max="(\d+)" value="(\d+)"[^>]*></progress>\s*<p>([^<]+)</p>',
                      section(html, "score"))
    assert all((value, top) == (shown, shown_top) for _, shown, shown_top, top, value, _ in rows)   # bar = printed figure
    assert all(reason for *_, reason in rows)
    return [(label, int(value), int(top)) for label, value, top, *_ in rows]


def test_the_score_shows_only_the_checks_that_lost_marks_with_figure_bar_and_reason(monkeypatch):
    assert score_rows(resume_page(monkeypatch)) == [("Length &amp; readability", 10, 15), ("Skill match", 22, 25)]


def test_full_mark_checks_are_closed_behind_their_count(monkeypatch):
    full = section(resume_page(monkeypatch), "score").split('<details class="disclosure full-checks">')[1]
    assert "<span>4 checks with full marks</span>" in full
    assert re.findall(r"<dt>([^<]+)</dt>", full) == [
        "Sections, 20 / 20", "Action verbs, 15 / 15", "Measurable impact, 15 / 15", "Red flags, 10 / 10"]


def test_a_weak_resume_shows_its_low_checks(monkeypatch):
    # weak_resume.txt has no headings and no known skill, so it would get the not-a-resume message
    monkeypatch.setattr(app, "looks_like_resume", lambda text: True)
    with open("tests/fixtures/weak_resume.txt", "rb") as f:
        html = page(monkeypatch, {"resume_file": (io.BytesIO(f.read()), "weak.txt")})
    assert [value for _, value, _ in score_rows(html)] == [0] * 6
    assert "with full marks" not in html                      # nothing to put behind it


def test_bars_are_ink_in_every_browser():
    # the figure is printed beside each bar, so a bar needs no level colour
    css = app.app.test_client().get("/static/css/app.css").get_data(as_text=True)
    assert ".bar::-webkit-progress-value { background: var(--ink); }" in css
    assert ".bar::-moz-progress-bar { background: var(--ink); }" in css


def test_single_letter_chips_have_a_min_width():
    css = app.app.test_client().get("/static/css/app.css").get_data(as_text=True)
    chip = css.split("\n.option-chip span {")[1].split("}")[0]
    assert "min-width: 48px;" in chip and "min-height: var(--tap);" in chip


def test_each_missing_skill_has_one_row_with_its_step_and_courses(monkeypatch):
    fix = section(resume_page(monkeypatch), "fix")                        # only "r" is missing
    assert re.findall(r"<h3>([^<]+)</h3>", fix) == ["R", "Not proven yet", "Before you apply"]
    assert "<p>Learn R (useful in many analytics teams).</p>" in fix
    assert 'target="_blank" rel="noopener">R for Data Science (free book)' in fix


def test_the_skills_to_prove_are_the_ones_the_route_calls_coursework_or_claimed(monkeypatch):
    html = resume_page(monkeypatch)
    unproven = [name for name, state in stops(html) if state in ("Coursework", "Claimed")]
    assert unproven and f"<p>{', '.join(unproven)}. Name the skill on the line of any project or job that used it.</p>" in html


def test_several_missing_skills_match_the_route_one_to_one(monkeypatch):
    html = page(monkeypatch, {"input_text": "linux, aws"})
    missing = [name for name, state in stops(html) if state == "Missing"]
    rows = re.findall(r"<h3>([^<]+)</h3>", section(html, "fix"))
    assert len(missing) > 1 and rows[:len(missing)] == missing


def test_other_skills_found_never_lists_a_career_name(monkeypatch):
    # good_resume.txt says "data science"; so does the sample. A skill on the route is not repeated either.
    other = section(resume_page(monkeypatch), "route").split('<details class="disclosure other-skills">')[1].split("</details>")[0]
    assert re.search(r"Other skills found, \d+</span>", other)
    assert "Git" in other and "Data Science" not in other and "Python" not in other


def test_readme_screenshot_captions_say_sample_job_data():
    with open("README.md", encoding="utf-8") as f:
        readme = f.read()
    screenshots = readme.split("## Screenshots")[1].split("## Features")[0]
    assert screenshots.count("sample job data") >= 2


# --- long note lists: first 10, then "Show all N" in a <details> -----------------------

def render_notes(count, working=0):
    def note(line, fix, kind):
        return {"line": line, "parts": [{"text": line, "hit": False}], "section": "Projects", "fix": fix,
                "notes": [{"kind": kind, "text": "A note."}]}
    notes = [note(f"Good {i:02d}", False, "proven") for i in range(working)] + [note(f"Line {i:02d}", True, "number") for i in range(count)]
    with app.app.test_request_context("/"):
        return app.render_template("partials/notes.html", notes=notes)


def test_long_note_lists_show_ten_then_a_show_all_details():
    shown, hidden = render_notes(40).split('<details class="show-all" data-show-all>')
    assert shown.count('class="notes-row"') == 10 and hidden.count('class="notes-row"') == 30
    assert "Line 00" in shown and "Line 09" in shown and "Line 10" in hidden    # order kept
    assert '<summary class="show-all-toggle">' in hidden and "Show all 40" in hidden
    assert "Projects" not in hidden                                             # the heading is not repeated


def test_short_note_lists_have_no_show_all():
    assert "<details" not in render_notes(10)


def test_lines_to_fix_are_open_and_the_ones_that_work_are_closed_with_a_count():
    html = render_notes(2, working=3)
    shown, closed = html.split('<details class="disclosure notes-working">')
    assert "Fix these" in shown and shown.count('class="notes-row"') == 2 and "Good" not in shown
    assert "<span>Already working, 3 lines</span>" in closed and closed.count('class="notes-row"') == 3
    assert "Already working, 1 line<" in render_notes(0, working=1) and "No line needs a fix." in render_notes(0, working=1)


def test_no_career_has_enough_key_skills_to_need_a_show_all():
    # the route, "Fix first" and "Try a skill" list every key skill, so they rely on this
    assert max(len(skills) for skills in CAREER_SKILLS.values()) == 8


def test_show_all_toggle_is_a_44px_target():
    css = app.app.test_client().get("/static/css/app.css").get_data(as_text=True)
    assert "min-height: var(--tap);" in css.split(".show-all-toggle {")[1].split("}")[0]
    assert "--tap: 44px;" in app.app.test_client().get("/static/css/theme.css").get_data(as_text=True)


def test_compare_changes_use_the_score_level_colours_next_to_the_sign():
    css = app.app.test_client().get("/static/css/app.css").get_data(as_text=True)
    assert ".compare-result .is-better { color: var(--success); }" in css
    assert ".compare-result .is-worse { color: var(--danger); }" in css
    js = app.app.test_client().get("/static/js/app.js").get_data(as_text=True)
    # the class is added to the cell that still shows the sign or word
    assert '"compare-change" + (row.changed ? "" : " is-same") + directionClass(row)' in js


def test_has_and_grid_table_layouts_sit_behind_supports_so_old_browsers_stack():
    css = app.app.test_client().get("/static/css/app.css").get_data(as_text=True)
    supports_has = css.index("@supports selector(:has(+ *))")
    # every :has() rule comes after the @supports line (inside its block), none in the plain base styles
    rules_with_has = [m.start() for m in re.finditer(r"^\s*[^/@\n]*:has\(", css, re.M)]
    assert rules_with_has and all(pos > supports_has for pos in rules_with_has)
    # without :has the comparison is one stacked column, not two
    assert ".compare-result:has(.compare-table) { display: grid;" in css[supports_has:]
    assert ".compare-result { display: grid" not in css
    # the phone table rows are blocks first, grid only inside @supports (display: grid)
    supports_grid = css.index("@supports (display: grid)")
    assert ".compare-table tr { display: block;" in css[:supports_grid]
    assert ".compare-table tr { display: grid;" in css[supports_grid:]


def test_the_route_is_a_vertical_list_on_narrow_screens():
    css = app.app.test_client().get("/static/css/app.css").get_data(as_text=True)
    narrow = css.split("@media (max-width: 1100px)")[1]
    assert ".route { display: block; margin: 0; }" in narrow
    assert ".stop.is-dashed .plot::before { border-left: 4px dashed var(--gap); }" in narrow   # still dashed there


def test_the_route_runs_in_two_columns_on_tablets():
    css = app.app.test_client().get("/static/css/app.css").get_data(as_text=True)
    tablet = css.split("@media (min-width: 700px) and (max-width: 1100px) {")[1].split("\n}")[0]
    assert ".route { columns: 2;" in tablet and ".stop { break-inside: avoid; }" in tablet


def test_corners_come_from_the_tokens_and_nothing_is_a_pill():
    client = app.app.test_client()
    theme, css = (client.get(f"/static/css/{name}.css").get_data(as_text=True) for name in ("theme", "app"))
    assert "--radius: 8px;" in theme and "--radius-lg: 14px;" in theme
    for rule, token in [(".btn {", "--radius"), (".textarea {", "--radius"), (".dropzone {", "--radius"),
                        (".option-chip span {", "--radius"), (".card {", "--radius-lg"), (".field {", "--radius-lg"),
                        (".board {", "--radius-lg"), (".first-step {", "--radius-lg")]:
        assert f"border-radius: var({token});" in css.split("\n" + rule)[1].split("}")[0], rule
    assert set(re.findall(r"border-radius: ([^;]+);", css)) <= {"var(--radius)", "var(--radius-sm)", "var(--radius-lg)"}
    assert "border-radius" not in css.split("\n.bar {")[1].split("}")[0]      # 8px on an 8px bar would be a pill


def test_magenta_is_only_the_route_and_proven_markers_in_light_mode():
    client = app.app.test_client()
    theme, css = (client.get(f"/static/css/{name}.css").get_data(as_text=True) for name in ("theme", "app"))
    light = theme.split(":root {")[1].split("\n}")[0]
    assert "--bg: #fbfbf9;" in light and "--field: #e6ecdf;" in light and "--board: #ffffff;" in light
    assert re.search(r"--primary: #17201a;", light) and light.count("#9c0f5a") == 1
    assert {line.split("{")[0].strip() for line in css.splitlines() if "var(--route)" in line} == {
        ".mark-proven", ".leg line", ".stop:not(.stop-start) .plot::before"}


def test_touch_screens_keep_no_hover_colour_after_a_tap():
    css = app.app.test_client().get("/static/css/app.css").get_data(as_text=True)
    touch = css.split("@media (hover: none) {")[1].split("\n}")[0]
    for control in [".btn-primary:hover", ".btn-secondary:hover", ".btn-ghost:hover", ".dropzone:hover", ".option-chip span:hover"]:
        assert control in touch, control


def test_result_tables_have_no_empty_header_cell_and_the_status_bar_follows_the_theme():
    js = app.app.test_client().get("/static/js/app.js").get_data(as_text=True)
    assert js.count('el("span", "sr-only", "Measure")') == 2      # what-if and compare
    assert """meta[name="theme-color"]""" in js
