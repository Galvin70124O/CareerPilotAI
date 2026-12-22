---
name: CareerPilot AI, your career as a flight plan
description: A near-white neutral page with the colours of a sectional aeronautical chart. The report opens with one action, then draws a route from the resume to the career, solid through the skills found and dashed through the missing ones.
source_of_truth: static/css/theme.css (tokens) and static/css/app.css (components)

colors:
  light:
    bg: "#fbfbf9"             # page, near-white and neutral
    panel: "#ffffff"          # input card, buttons, form fields
    panel-2: "#f1f2ef"        # one tone step down: drop zone, quoted lines
    fill: "#d9dcda"           # bar tracks
    border: "#d9dcda"         # hairline rules
    border-control: "#737c76" # outlines of form controls and buttons, 4.1:1
    ink: "#17201a"            # text, bars, focus, 16:1 on the page
    ink-2: "#4b554e"          # secondary text, 7.4:1 on the page, 6.4:1 on the route panel
    highlight: "#dfe2dd"      # behind a skill in one of the resume's own lines
    primary: "#17201a"        # main button
    on-primary: "#ffffff"
    field: "#e6ecdf"          # the route panel, pale sage
    route: "#9c0f5a"          # solid line, proven markers
    gap: "#1b4a8a"            # dashed line, missing markers, notes on what to fix
    gap-soft: "#e5ecf6"       # "Do this first" and the missing-number notes
    board: "#ffffff"          # the top 3 careers card
    board-ink: "#17201a"
    board-ink-2: "#4b554e"
    board-line: "#d9dcda"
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
    highlight: "#3a423d"
    primary: "#f78fc2"        # the main button stays pink in dark mode
    on-primary: "#17201a"
    field: "#1f3524"
    route: "#f78fc2"
    gap: "#92bdf2"
    gap-soft: "#1a2738"
    board: "#0a140e"
    board-ink: "#ffffff"
    board-ink-2: "#b7c8bd"
    board-line: "#2f4136"
    pos: "#7cc08c"
    neg: "#ef8a7f"

typography:
  family: "B612 (Google Fonts, OFL), then Verdana. Drawn for cockpit screens. Weights 400 and 700 only."
  brackets: "B612 draws ( and ) almost square, so those two characters come from Arial"
  scale:              # rem, so the browser text-size setting applies; px at the default 16px
    score: "4.5rem (72px)"
    hero: { desktop: "3.5rem (56px)", narrow: "2.125rem (34px)" }
    h1: { desktop: "3rem (48px)", narrow: "2rem (32px)" }
    h2: { desktop: "2rem (32px)", narrow: "1.625rem (26px)" }
    row: { desktop: "1.375rem (22px)", narrow: "1.25rem (20px)" }   # careers on the board
    h3: "1.125rem (18px)"
    base: "1rem (16px), line-height 1.55"
    sm: "0.875rem (14px)"
    xs: "0.8125rem (13px)"

rounded:
  sm: "4px: small labels, marked skills, the skip link"
  md: "8px: buttons, inputs, the drop zone"
  lg: "14px: cards and the route panel"
  "0": "bars and rules. No pills."

spacing: "4px grid: 4, 8, 12, 16, 20, 24, 32, 40, 48, 64, 80"
section-gap: { desktop: 104px, narrow: 72px }
sizes: { tap-target: 44px, control-height: 44px, header: 64px, page-max: 1240px }
motion: { fast: 120ms, sheet: 180ms, ease-out: "cubic-bezier(0.22, 1, 0.36, 1)", press: "scale(0.98)" }
breakpoints: { route-turns-vertical: 1100px, one-column-route-and-jump-row: 699px, compare-table-stacks: 640px, phone-tweaks: 560px }
---

# CareerPilot AI design

The report is a flight plan: it starts at your resume, passes the skills you have and the ones you're missing, and ends at the career. The tokens live in `static/css/theme.css`. `app.css` uses only those variables.

## What each colour means

| Colour | Used for | Never for |
|---|---|---|
| Sage (`field`) | The background of the route | The page or any other section |
| Magenta (`route`) | The solid line and proven markers. In dark mode also the main button (`primary`) | Headings, links, bars |
| Blue (`gap`, `gap-soft`) | The dashed line, missing markers, "Do this first", notes on what to add or fix | Links or decoration |
| Grey (`highlight`) | A skill marked in one of the resume's own lines | Anything else |
| Green and red (`pos`, `neg`) | Better and worse in the comparisons, errors | Scores or bars |

Everything else is ink: text, links, bars, tabs, the focus ring and, in light mode, the main button.

Colour is never the only cue. Each kind of skill has its own marker shape and a printed word, a change keeps its sign (+3, −2) or its word (up, weaker), and every bar has its figure beside it. Text contrast is at least 4.5:1 in both themes.

## The route

- **Height is evidence.** Proven skills sit highest, then coursework, then claimed. Missing skills are at the bottom. The career is back on the top line, so the last leg reads as "learn these to get there".
- **Solid line** between skills found, **dashed line** through missing ones and up to the career.
- **Markers** (`mark()` in `macros.html`): filled triangle for proven, triangle with a dot for coursework, open triangle for claimed or typed, crossed circle for missing, solid dot for the start, compass circle for the career.
- It sits in a rounded panel as wide as the page column.
- At 1100px and below it becomes a vertical list with the same markers and line. From 700px to 1100px the list runs in two columns, so the panel has no empty half.
- It is an ordered list in the HTML, and the drawing is hidden from screen readers. They read each stop's name and state.
- `features/route.py` decides the order and the levels. `.y0` to `.y3` in `app.css` and the lines in `route.html` use the same percentages (10, 36, 62, 88).

## Report order

1. Title and the actions: Download report, Edit skills, Analyze another
2. Do this first: one action, then the match ("49% match, moderate"), strongest skills and missing skills
3. The jump menu: Route, Fix first, Careers, Notes, Score, Tools
4. Route
5. Fix first: one row per missing skill, then the skills no project shows yet. When "Do this first" is about proving a skill, that row is on top
6. Top 3 careers
7. Notes on your resume (uploaded resumes only): lines to fix are open, lines that work are closed behind their count
8. Resume score (uploaded resumes only): the checks that lost marks are open, full marks are closed behind their count
9. Tools: Try a skill, Match a job ad, Compare versions, Practice interviews and Remote jobs, closed until opened
10. Download report again

The PDF uses the same order and wording, without the jump menu. It prints at 11pt so a phone can show it.

## Components

| Component | Rules |
|---|---|
| Buttons | 44px tall, 8px corners, bold. Main: `primary` fill, one per form and one in the report. Secondary: panel fill with a `border-control` outline. No shadow. |
| Cards | The input card and the careers board: `panel` fill, hairline border, 14px corners. |
| Do this first | A `gap-soft` card with one sentence and the one main button. It appears once per report. |
| Jump menu | A row of links. Sticky under the header from 700px up; on phones it scrolls sideways and stays in place. Links to sections the report leaves out are left out too. |
| Drop zone | Dashed `border-control` outline on `panel-2`, 8px corners. |
| Tabs | Underlined. The selected tab has an ink rule. |
| Focus | A 3px ink ring with a 2px gap in the page colour, on every control. Inside the jump menu, so the scrolling row doesn't cut it off. |
| Fix first rows | A dashed blue rule above each missing skill, a solid ink rule above the last row. |
| Careers board | A table with ruled rows: career, match, status, the skills it matched on. No animation. |
| Notes | The resume's own line on the left with its skills in `<mark>`, its notes on the right. A missing-number note has a `gap-soft` background. On narrow screens the notes go below the line. |
| Score checks | Name, figure, bar and the reasons it lost marks. |
| Bars | Native `<progress>`, always ink, square ends: a rounded 8px bar would be a pill. |
| Closed sections | Native `<details>` with a 60px row: the name, what opening it gives you, a chevron. They work without JavaScript. |
| Long lists | Ten items, then "Show all N" / "Show fewer". |
| Tooltip | Inverted ink, 4px corners, no shadow. |
| Logo | A compass needle in `currentColor`, no tile. Rebuild the image files with `tools/make_brand_assets.py`. |

## Wording

- State what was found. Never tell the reader they are ready or should apply: a resume alone can't show that.
- No brackets in headings or labels: "Sample resume: Alex Morgan", "Advocate, Legal & Social Services". Running text may use them. The match is "49% match, moderate".
- Say each thing once. If a section already lists it, link to that section.
- Say "found", "proven", "coursework", "claimed" and "missing" the same way on the page and in the PDF.

## Do

- Use the tokens. Never write a colour in `app.css`.
- Wrap long names; never cut them off.
- Put hover styles for touch screens under `@media (hover: none)`, so a tapped button doesn't stay coloured.
- Check light and dark at 390px, 820px and 1366px before calling a change done.

## Don't

- No gradients, glow, shadows, pills, icon tiles or plane clip-art.
- No emoji or Unicode symbols as icons. Use `icon()` (Lucide) from `macros.html`.
- No inline styles, scripts or handlers: the Content-Security-Policy blocks them, and `tests/test_ui.py` checks.
