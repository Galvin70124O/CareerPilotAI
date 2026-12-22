# Decisions

## 2026-12-22: clearer report

- Corners are chosen per project. Here they are 8px on buttons, inputs and the drop zone, and 14px on cards and the route panel. No pills, and the thin bars stay square.
- Light mode: page `#fbfbf9`, a pale sage route panel, a light careers board and an ink main button. Magenta is only the route and the proven markers. Dark mode keeps its colours, including the pink main button.
- The report opens with one action, then the match, strongest skills and missing skills. This replaces the match line and the readiness line, which said the same things again further down.
- The readiness rule didn't change. Its level is only named in Compare versions now, so the rule is explained there.
- "What closes the gap" is now "Fix first".
- Notes and score checks that need work are open. The ones that are fine are closed behind a count.
- The match is written "49% match, moderate", without brackets.

## 2026-12-22: flight-plan redesign

- Look: palette B, "Sectional". Neutral page, green only on the route band, dark careers board, magenta for the route and the main button. Details are in `DESIGN.md`.
- The skill gap, roadmap and courses are one section, "What closes the gap", so nothing is shown twice.
- Readiness keeps its old rule but states facts. The page and the PDF never say "Ready to apply": a resume alone can't show that.
- Jobs: only titles that match the career are shown. No match means one line saying so.
- Career names are shown without brackets, because B612 draws them like square ones.
- The page and the PDF share `app.analyze()`, so their order and wording stay the same.
