---
name: CareerPilot AI, your career as a flight plan
description: A near-white neutral page with the colours of a sectional aeronautical chart. The report opens with a route from the resume to the career, solid through the skills found and dashed through the missing ones.
source_of_truth: static/css/theme.css (tokens) and static/css/app.css (components)

colors:
  light:
    bg: "#fafafa"             # page, near-white and neutral
    panel: "#ffffff"          # input card, buttons, form fields
    panel-2: "#f1f2f1"        # one tone step down: drop zone, quoted lines
    fill: "#d9dcda"           # bar tracks
    border: "#d9dcda"         # hairline rules
    border-control: "#737c76" # outlines of form controls and buttons, 4.1:1
    ink: "#17201a"            # text, bars, focus, 16:1 on the page
    ink-2: "#4b554e"          # secondary text, 7.4:1 on the page, 5.4:1 on the route band
    field: "#cfe2c5"          # the route band
    route: "#9c0f5a"          # solid line, proven markers, main button
    on-route: "#ffffff"
    gap: "#1b4a8a"            # dashed line, missing markers, notes on what to add
    board: "#14211a"          # the top 3 careers block
    board-ink: "#ffffff"
    board-ink-2: "#b7c8bd"
    board-line: "#35483d"
    pos: "#2d6a3e"            # better
    neg: "#b0281f"            # worse, errors
  dark:
    bg: "#121413"
    panel: "#1b1e1c"
    panel-2: "#1b1e1c"
    fill: "#313733"
    border: "#313733"
    border-control: "#7e8882"
    ink: "#ecefec"
    ink-2: "#b5bdb7"
    field: "#1f3524"
    route: "#f78fc2"
    on-route: "#17201a"
    gap: "#92bdf2"
    board: "#0a140e"
    board-ink: "#ffffff"
    board-ink-2: "#b7c8bd"
    board-line: "#2f4136"
    pos: "#7cc08c"
    neg: "#ef8a7f"

typography:
  family: "B612 (Google Fonts, OFL), then Verdana. Drawn for cockpit screens. Weights 400 and 700 only."
  brackets: "B612 draws ( and ) almost square, so those two characters come from a system font"
  scale:              # rem, so the browser text-size setting applies; px at the default 16px
    score: "4.5rem (72px)"
    hero: { desktop: "3.5rem (56px)", narrow: "2.125rem (34px)" }
    h1: { desktop: "3rem (48px)", narrow: "2rem (32px)" }
    h2: { desktop: "1.625rem (26px)", narrow: "1.375rem (22px)" }
    h3: "1.0625rem (17px)"
    base: "1rem (16px), line-height 1.55"
    sm: "0.875rem (14px)"
    xs: "0.8125rem (13px)"

rounded:
  "0": "buttons, fields, bars, sections, tables"
  lg: "2px: the input card, alerts and badges"

spacing: "4px grid: 4, 8, 12, 16, 20, 24, 32, 40, 48, 64, 80"
sizes: { tap-target: 44px, control-height: 44px, header: 64px, page-max: 1240px }
motion: { fast: 120ms, sheet: 180ms, ease-out: "cubic-bezier(0.22, 1, 0.36, 1)", press: "scale(0.98)" }
breakpoints: { route-turns-vertical: 1100px, compare-table-stacks: 640px, phone-tweaks: 560px }
---

# CareerPilot AI design

The report is a flight plan: it starts at your resume, passes the skills you have and the ones you're missing, and ends at the career. The tokens live in `static/css/theme.css`. `app.css` uses only those variables.

## What each colour means

| Colour | Used for | Never for |
|---|---|---|
| Green band (`field`) | The background of the route | The page or any other section |
| Magenta (`route`) | The solid line, proven markers, the main button | Headings, links, bars |
| Blue (`gap`) | The dashed line, missing markers, notes on what to add or fix | Links or decoration |
| Green-black (`board`) | The top 3 careers block | Other sections |
| Green and red (`pos`, `neg`) | Better and worse in the comparisons, errors | Scores or bars |

Everything else is ink: text, links, bars, tabs and the focus ring.

Colour is never the only cue. Each kind of skill has its own marker shape and a printed word, a change keeps its sign (+3, −2) or its word (up, weaker), and every bar has its figure beside it. Text contrast is at least 4.5:1 in both themes.

## The route

- **Height is evidence.** Proven skills sit highest, then coursework, then claimed. Missing skills are at the bottom. The career is back on the top line, so the last leg reads as "learn these to get there".
- **Solid line** between skills found, **dashed line** through missing ones and up to the career.
- **Markers** (`mark()` in `macros.html`): filled triangle for proven, triangle with a dot for coursework, open triangle for claimed or typed, crossed circle for missing, solid dot for the start, compass circle for the career.
- At 1100px and below it becomes a vertical list with the same markers and line.
- It is an ordered list in the HTML, and the drawing is hidden from screen readers. They read each stop's name and state.
- `features/route.py` decides the order and the levels. `.y0` to `.y3` in `app.css` and the lines in `route.html` use the same percentages (10, 36, 62, 88).

## Report order

1. Title, the match line ("49% match (moderate). 6 of 8 key skills found, 3 proven, 2 missing.") and the actions
2. Your route
3. What closes the gap: one row per missing skill, with the readiness line beside it
4. Top 3 careers
5. Notes on your resume (uploaded resumes only)
6. Resume score (uploaded resumes only)
7. Prepare and apply: Try a skill, Match a job ad, Compare versions, Practice interviews and Remote jobs, closed until opened

The PDF uses the same order and wording.

## Components

| Component | Rules |
|---|---|
| Buttons | Square, 44px tall, bold. Main: magenta fill, one per form. Secondary: panel fill with a `border-control` outline. No shadow. |
| Input card | The one card: `panel` fill, hairline border, 2px corners. |
| Drop zone | Dashed `border-control` outline on `panel-2`. |
| Tabs | Underlined. The selected tab has an ink rule. |
| Focus | A 3px ink ring with a 2px gap in the page colour, on every control. White on the careers board. |
| Closing rows | A dashed blue rule above each missing skill, a solid ink rule above the last row. |
| Careers board | A table with ruled rows: career, match, status, the skills it matched on. No animation. |
| Notes | The resume's own line on the left, its notes on the right. On narrow screens the notes go below the line. |
| Bars | Native `<progress>`, always ink, square ends. |
| Closed sections | Native `<details>` with a 60px row: the name, what opening it gives you, a chevron. They work without JavaScript. |
| Long lists | Ten items, then "Show all N" / "Show fewer". |
| Tooltip | Inverted ink, square, no shadow. |
| Logo | A compass needle in `currentColor`, no tile. Rebuild the image files with `tools/make_brand_assets.py`. |

## Wording

- State what was found. Never tell the reader they are ready or should apply: a resume alone can't show that.
- No brackets in headings or labels: "Sample resume: Alex Morgan", "Advocate, Legal & Social Services". Running text may use them.
- Say "found", "proven", "coursework", "claimed" and "missing" the same way on the page and in the PDF.

## Do

- Use the tokens. Never write a colour in `app.css`.
- Wrap long names; never cut them off.
- Put hover styles for touch screens under `@media (hover: none)`, so a tapped button doesn't stay coloured.
- Check light and dark at 390px and 1280px before calling a change done.

## Don't

- No gradients, glow, shadows, pills, icon tiles or plane clip-art.
- No emoji or Unicode symbols as icons. Use `icon()` (Lucide) from `macros.html`.
- No inline styles, scripts or handlers: the Content-Security-Policy blocks them, and `tests/test_ui.py` checks.
