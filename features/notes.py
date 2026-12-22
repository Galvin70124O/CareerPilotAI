"""
Notes on the resume's own lines: what a line proves, and what would make it stronger.

    proven    the first Projects / Experience line that shows a key skill of the top career
    weak      the line opens weakly ("Responsible for", "Worked on"), same check as the Resume Score
    number    a Projects / Experience bullet with no number in it
    missing   the line most like a missing skill's roadmap step, IF the work really used that skill

Only lines with a note are returned, in resume order. Uploaded resumes only: typed skills have no lines.
"""
import re

from features.evidence import PROVEN, heading_of, line_tags
from features.jd_match import BULLETS, MIN_LINE_WORDS, suggest_lines
from features.readiness import join_words
from features.resume_score import BULLET, EMAIL, WEAK_STARTS, short_quote
from features.skills import display_skill, has_skill

MAX_LINE_CHARS = 240    # a PDF can put a whole paragraph on one line


def missing_hints(vectorizer, text, missing, roadmap):
    """{resume line: [missing skills it could name]}, using each skill's roadmap step to find the line."""
    steps = {step["skill"]: step["step"] for stage in roadmap["stages"] for step in stage["steps"]} if roadmap else {}
    hints = {}
    for skill in missing:
        for pick in suggest_lines(vectorizer, text, steps.get(skill, skill), [skill]):
            hints.setdefault(pick["line"], []).append(pick["label"])
    return hints


def resume_notes(vectorizer, text, skill_gap, tags, roadmap):
    """[{"section", "line", "notes": [{"kind", "text"}]}]. section is the resume's own heading, or None."""
    hints = missing_hints(vectorizer, text, skill_gap["missing"], roadmap)
    unseen = [skill for skill in skill_gap["have"] if tags.get(skill) == PROVEN]
    result, section = [], None
    for line, tag in line_tags(text):
        if heading_of(line):
            section = short_quote(line).rstrip(":")
            continue
        if re.search(EMAIL, line):      # a contact line with a GitHub link counts as proven: don't quote it
            continue
        notes = []
        proves = [skill for skill in unseen if tag == PROVEN and has_skill(skill, line)]
        if proves:
            unseen = [skill for skill in unseen if skill not in proves]
            notes.append({"kind": "proven", "text": f"Proves {join_words([display_skill(s) for s in proves])}."})
        if re.match(r"^\W*" + WEAK_STARTS, line, re.I):
            notes.append({"kind": "weak", "text": "Weak opening. Start with what you did: built, led, reduced."})
        if (tag == PROVEN and re.match(BULLET, line) and len(line.split()) > MIN_LINE_WORDS
                and not re.search(r"\d", line)):
            notes.append({"kind": "number", "text": "No number. How many, how often, or what changed?"})
        for name in hints.pop(line.lstrip(BULLETS), []):
            notes.append({"kind": "missing", "text": f"{name} is missing. If this work used it, name it here."})
        if notes:
            result.append({"section": section, "line": short_quote(line, MAX_LINE_CHARS), "notes": notes})
    return result
