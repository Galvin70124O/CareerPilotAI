"""
"Download PDF": the report as a short PDF, made with fpdf2. Same order and wording as the page.

build_report_pdf(report) takes a dict with the same pieces the page shows
(see report_data in app.py) and returns the PDF as bytes.

fpdf2's built-in Helvetica font only knows Latin-1 characters, so text goes through
latin1() first: curly quotes, "…", "→" and bullets become plain characters.
"""
import datetime
import os

from fpdf import FPDF, FontFace
from fpdf.enums import XPos, YPos

from features.skills import display_skill

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGO_PATH = os.path.join(PROJECT_DIR, "static", "img", "logo-512.png")

# Colours (RGB), the light theme in static/css/theme.css
INK = (23, 32, 26)
MUTED = (75, 85, 78)
RULE = (217, 220, 218)      # hairlines and bar tracks
FIELD = (207, 226, 197)     # the route band
ROUTE = (156, 15, 90)       # solid line and proven markers
GAP = (27, 74, 138)         # dashed line and missing markers
GREEN = (45, 106, 62)       # better / worse in the comparison
RED = (176, 40, 31)

ROUTE_ROW = 5.8             # mm per stop
MAX_NOTES = 20              # a very long resume can have hundreds; the page shows them all

REPLACEMENTS = {"“": '"', "”": '"', "‘": "'", "’": "'", "…": "...", "→": "->",
                "•": "-", "–": "-", "—": "-", "−": "-", "✓": "v", " ": " "}


def latin1(text):
    text = "".join(REPLACEMENTS.get(ch, ch) for ch in str(text))
    return text.encode("latin-1", "replace").decode("latin-1")


class ReportPDF(FPDF):
    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", size=8)
        self.set_text_color(*MUTED)
        self.cell(0, 5, latin1(f"CareerPilot AI  ·  Career data: ResumeAtlas (MIT)  ·  Page {self.page_no()}"), align="C")

    # --- small building blocks -------------------------------------------------------
    def ensure_space(self, height):
        if self.get_y() + height > self.page_break_trigger:
            self.add_page()

    def heading(self, text, keep_with=12):
        # Room for the heading AND the start of its section, so a heading never ends a page alone
        self.ensure_space(16 + keep_with)
        self.ln(4)
        self.paragraph(text, size=13, color=INK, style="B", line=6)
        self.ln(1)

    def rule(self):
        self.set_draw_color(*RULE)
        self.set_line_width(0.2)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(1.2)

    def paragraph(self, text, size=9.5, color=MUTED, style="", line=4.8):
        self.set_font("Helvetica", style, size)
        self.set_text_color(*color)
        self.multi_cell(0, line, latin1(text), align="L", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    def bar_row(self, label, value_text, ratio, label_width=62):
        """One labelled progress bar, like the bars on the page."""
        self.ensure_space(8)
        y = self.get_y()
        self.set_font("Helvetica", size=9.5)
        self.set_text_color(*INK)
        self.cell(label_width, 5.4, latin1(label))
        bar_x, bar_w = self.l_margin + label_width, self.w - self.l_margin - self.r_margin - label_width - 22
        self.set_fill_color(*RULE)
        self.rect(bar_x, y + 1.7, bar_w, 2, style="F")
        if ratio > 0:       # a zero-width rectangle still prints a hairline
            self.set_fill_color(*INK)
            self.rect(bar_x, y + 1.7, bar_w * min(ratio, 1.0), 2, style="F")
        self.set_xy(bar_x + bar_w, y)
        self.cell(22, 5.4, latin1(value_text), align="R", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    def marker(self, kind, x, y):
        """The page's marker for a stop, centred on (x, y): the SHAPE says what it is, not only the colour."""
        color = {"proven": ROUTE, "missing": GAP}.get(kind, INK)
        self.set_draw_color(*color)
        self.set_line_width(0.45)
        triangle = [(x, y - 1.9), (x + 2, y + 1.5), (x - 2, y + 1.5)]
        self.set_fill_color(*(color if kind in ("proven", "start") else FIELD))
        if kind in ("proven", "coursework", "claimed", "typed"):
            self.polygon(triangle, style="DF")
        else:
            self.ellipse(x - 1.8, y - 1.8, 3.6, 3.6, style="DF")
        if kind in ("coursework", "end"):
            self.set_fill_color(*color)
            self.ellipse(x - 0.6, y - 0.3 if kind == "coursework" else y - 0.6, 1.2, 1.2, style="F")
        if kind == "missing":
            self.line(x - 0.8, y - 0.8, x + 0.8, y + 0.8)
            self.line(x - 0.8, y + 0.8, x + 0.8, y - 0.8)

    def route(self, points):
        """The phone version of the route: one row per stop, solid line = found, dashed = missing."""
        top, x = self.get_y(), self.l_margin + 6
        self.set_fill_color(*FIELD)
        self.rect(0, top, self.w, ROUTE_ROW * len(points) + 5, style="F")
        centres = [top + 2.5 + ROUTE_ROW * (i + 0.5) for i in range(len(points))]
        for i, point in enumerate(points[1:], 1):
            self.set_draw_color(*(GAP if point["dashed"] else ROUTE))
            self.set_line_width(0.9)
            if point["dashed"]:
                self.set_dash_pattern(dash=0.1, gap=1.4)     # square line ends add 0.9 to each dash
            self.line(x, centres[i - 1], x, centres[i])
            self.set_dash_pattern()
        for point, y in zip(points, centres):
            self.marker(point["kind"], x, y)
            self.set_xy(x + 6, y - ROUTE_ROW / 2)
            self.set_font("Helvetica", "B", 9.5)
            self.set_text_color(*INK)
            self.cell(118, ROUTE_ROW, latin1(point["name"]))
            self.set_font("Helvetica", size=9)
            self.cell(0, ROUTE_ROW, latin1(point["state"]), align="R")
        self.set_xy(self.l_margin, top + ROUTE_ROW * len(points) + 5)


def build_report_pdf(report):
    pdf = ReportPDF(format="A4")
    pdf.set_margins(18, 14, 18)
    pdf.set_auto_page_break(True, margin=16)
    pdf.set_title("CareerPilot AI report")
    pdf.set_author("CareerPilot AI")
    pdf.add_page()
    # Same order as the page (templates/partials/results.html)
    header_section(pdf, report)
    pdf.route(report["route"]["points"])
    closing_section(pdf, report)
    careers_section(pdf, report)
    if report["insights"]:                  # typed skills have no resume lines and no score
        notes_section(pdf, report["notes"])
        score_section(pdf, report["resume_score"], report["score_tips"])
    if report["jd_match"]:                  # only when the user checked a job ad on the page
        jd_section(pdf, report["jd_match"])
    if report["compare"]:                   # only when the user compared a version on the page
        compare_section(pdf, report["compare"])
    if report["interview"]:
        interview_section(pdf, report["top_careers"][0]["label"], report["interview"])
    if report["fresher_interview"]:
        interview_section(pdf, report["fresher_roles"][0]["label"], report["fresher_interview"])
    return bytes(pdf.output())


def header_section(pdf, report):
    if os.path.exists(LOGO_PATH):
        pdf.image(LOGO_PATH, x=18, y=13.5, w=6)
    pdf.set_xy(26, 14)
    today = datetime.date.today().strftime("%d %B %Y")
    pdf.set_font("Helvetica", size=9)
    pdf.set_text_color(*MUTED)
    pdf.cell(0, 5, latin1(f"CareerPilot AI report  ·  {today}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(3)
    pdf.paragraph(f"Your route to {report['top_careers'][0]['label']}", size=20, color=INK, style="B", line=8.5)
    pdf.paragraph(report["match_line"], size=11, color=INK, line=6)
    pdf.paragraph(report["source_label"], size=9)
    pdf.ln(3)


def closing_section(pdf, report):
    """What closes the gap: a row per missing skill, then readiness and the other skills found."""
    closing, insights = report["closing"], report["insights"]
    pdf.heading("What closes the gap" if closing["learn"] else "Every key skill is in place")
    for item in closing["learn"]:
        pdf.ensure_space(12 + 4.8 * len(item["resources"]))     # keep a skill, its step and its links together
        pdf.rule()
        pdf.paragraph(display_skill(item["skill"]), size=10, color=INK, style="B")
        if item["step"]:
            pdf.paragraph(f"{item['step']}.")
        for resource in item["resources"]:
            pdf.set_font("Helvetica", "U", 9)
            pdf.set_text_color(*INK)
            pdf.cell(0, 4.8, latin1(resource["title"]), link=resource["url"], new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(1)
    blocks = [("Before you apply", f"{closing['last']}." if closing["last"] else "")]
    if insights:
        ready = insights["readiness"]
        unproven = ", ".join(p["name"] for p in report["route"]["points"] if p["kind"] in ("coursework", "claimed"))
        blocks += [("Readiness", ready["facts"]), ("Next step", ready["next_step"]),
                   ("In your resume, not proven yet", unproven and not ready["next_step"] and
                    f"{unproven}. If a project or job used one of these, name it on that line."),
                   ("Other skills found", ", ".join(display_skill(s) for s in report["other_skills"]))]
    for title, text in blocks:
        if text:
            pdf.ensure_space(14)
            pdf.rule()
            pdf.paragraph(title, size=10, color=INK, style="B")
            pdf.paragraph(text)
            pdf.ln(1)


def careers_section(pdf, report):
    insights, best = report["insights"], report["top_careers"][0]
    pdf.heading("Top 3 careers", keep_with=36)
    if report["not_sure"]:      # features/confidence.py
        pdf.paragraph(f"Best guess, not a sure match. {best['label']} came first at {best['percent']}%, below the "
                      "confidence we need to call it. The rest of this report follows the best guess.")
        pdf.ln(1)
    elif insights and insights["low_info"]:
        pdf.paragraph(insights["low_info"]["message"])
        pdf.ln(1)
    pdf.set_font("Helvetica", size=9.5)
    pdf.set_draw_color(*RULE)
    pdf.set_line_width(0.2)
    pdf.set_fill_color(255, 255, 255)
    with pdf.table(col_widths=(38, 12, 20, 30), text_align="LEFT", borders_layout="HORIZONTAL_LINES", line_height=4.8,
                   padding=(1.3, 1, 1.3, 0), headings_style=FontFace(emphasis="", color=MUTED)) as table:
        table.row(["Career", "Match", "Status", "Matched on"])
        for item in report["top_careers"]:
            cells = table.row()
            cells.cell(latin1(item["label"]), style=FontFace(emphasis="BOLD", color=INK))
            cells.cell(f"{item['percent']}%", style=FontFace(emphasis="BOLD", color=INK))
            cells.cell(f"{item['band'].capitalize()} match", style=FontFace(color=INK))
            cells.cell(latin1(", ".join(item["matched_because"]) or "None of its key skills yet"), style=FontFace(color=MUTED))
    pdf.ln(1.5)
    if report["why_terms"]:
        words = ", ".join(display_skill(term) for term in report["why_terms"])
        pdf.paragraph(f"Words that pushed {best['label']} the most: {words}.", size=9)
    for role in report["fresher_roles"]:
        pdf.paragraph(f"Fresher role that fits you: {role['label']}. Matched on {', '.join(role['matched_because'])}.", size=9)


def notes_section(pdf, notes):
    pdf.heading("Notes on your resume")
    if not notes:
        pdf.paragraph("No line needed a note. Lines under Projects or Experience give us the most to work with.")
    for note in notes[:MAX_NOTES]:
        pdf.ensure_space(12 + 4.6 * len(note["notes"]))
        pdf.rule()
        pdf.paragraph(note["line"], color=INK)
        for item in note["notes"]:
            pdf.paragraph(item["text"], size=9, color=ROUTE if item["kind"] == "proven" else GAP, line=4.6)
        pdf.ln(0.6)
    if len(notes) > MAX_NOTES:
        pdf.paragraph(f"{len(notes) - MAX_NOTES} more notes are on the page.")


def score_section(pdf, score, tips):
    pdf.heading("Resume score", keep_with=40)
    pdf.paragraph(f"{score['total']} out of 100", size=16, color=INK, style="B", line=8)
    for check in score["categories"]:
        pdf.bar_row(check["label"], f"{check['score']} / {check['max']}", check["score"] / check["max"])
    pdf.ln(1.5)
    pdf.ensure_space(14)
    pdf.paragraph("Fix first", size=10, color=INK, style="B")
    for tip in tips:
        pdf.ensure_space(10)
        pdf.paragraph(tip)
        pdf.ln(0.6)


def jd_section(pdf, jd):
    pdf.heading("Match a job ad")
    if jd["skills_percent"] is None:
        pdf.paragraph(f"The job description names no skill we know, so there is no skill match. "
                      f"Its words overlap {jd['words_percent']}% with yours.")
    else:
        pdf.bar_row("Match", f"{jd['percent']}%", jd["percent"] / 100)
        pdf.paragraph(f"Half word overlap ({jd['words_percent']}%), half skills found "
                      f"({jd['skills_in_resume']} of {jd['skills_total']}, {jd['skills_percent']}%).", size=9)
    if jd["gaps"]:
        pdf.ln(1)
        pdf.paragraph("Skills to work on, in the order the ad names them", size=10, color=INK, style="B")
        pdf.paragraph(", ".join(jd["gaps"]))
    if jd["unproven"]:
        pdf.paragraph(f"Not yet proven in a project: {', '.join(jd['unproven'])} (add a project to prove them)")
    for pick in jd["suggestions"]:
        pdf.ensure_space(12)
        pdf.paragraph(f"If this work used {pick['label']}, name it here: \"{pick['line']}\"")


def interview_section(pdf, career_label, questions):
    pdf.heading(f"Practice interviews: {career_label}", keep_with=20)
    for item in questions:
        pdf.ensure_space(18)   # keep a question with its skill and tip
        pdf.paragraph(item["question"], size=9.5, color=INK, style="B")
        pdf.paragraph(f"Skill: {display_skill(item['skill'])}. Tip: {item['tip']}", size=9)
        pdf.ln(1)


CHANGE_COLOR = {"better": GREEN, "worse": RED}   # the page's rule: colour next to the sign, never alone


def compare_section(pdf, result):
    """Before / after / change rows, like the table on the page."""
    pdf.heading("Compare versions", keep_with=30)
    pdf.paragraph(f"Compared with: {result['after_name']}. Every row is measured against {result['career']}.", size=9)
    pdf.paragraph(result["finding"], size=10, color=INK, style="B")
    if result["note"]:
        pdf.paragraph(result["note"], size=9)
    if result["unchanged"]:
        return
    pdf.ln(2)
    pdf.set_font("Helvetica", size=9)
    pdf.set_draw_color(*RULE)
    pdf.set_fill_color(255, 255, 255)   # the table would otherwise reuse the last bar's fill colour
    with pdf.table(col_widths=(32, 28, 28, 12), text_align=("LEFT", "LEFT", "LEFT", "RIGHT"),
                   borders_layout="HORIZONTAL_LINES", line_height=4.6, padding=(1.2, 1, 1.2, 0),
                   headings_style=FontFace(emphasis="", color=MUTED)) as table:
        table.row(["", "Before", "After", "Change"])
        for section in result["sections"]:
            heading = table.row()
            heading.cell(latin1(section["title"]), colspan=4, style=FontFace(emphasis="BOLD", color=INK))
            for item in section["rows"]:
                cells = table.row()
                cells.cell(latin1(item["label"]), style=FontFace(color=INK))
                cells.cell(latin1(item["before"]), style=FontFace(color=MUTED))
                cells.cell(latin1(item["after"]), style=FontFace(color=MUTED))
                if item["changed"]:
                    cells.cell(latin1(item["change"]), style=FontFace(color=CHANGE_COLOR.get(item["direction"], INK)))
                else:
                    cells.cell("Same", style=FontFace(color=MUTED))
