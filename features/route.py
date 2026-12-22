"""
The route at the top of the report: resume -> skills found -> missing skills -> career.

Each point has a level, drawn as height: the stronger the evidence, the higher the point. Missing
skills are at the bottom, and the career is back at the top, so the last leg reads as
"learn these to get there". The template draws a leg from each point's from_level to its level:
solid between skills you have, dashed through the missing ones.
"""
from features.evidence import CLAIMED, COURSEWORK, PROVEN
from features.skills import display_skill

TOP, BOTTOM = 0, 3
LEVELS = {PROVEN: TOP, COURSEWORK: 1, CLAIMED: 2, "typed": 2, "missing": BOTTOM}   # "typed" = no resume, no evidence


def build_route(skill_gap, tags, career_label):
    """{"points": [{"name", "state", "kind", "level", "from_level", "dashed"}], "lanes": [{"name", "level"}]}.
    tags is evidence_tags() for an uploaded resume, or None for typed skills."""
    kinds = {skill: "typed" if tags is None else tags.get(skill, CLAIMED) for skill in skill_gap["have"]}
    found = sorted(skill_gap["have"], key=lambda skill: LEVELS[kinds[skill]])    # stable: keeps the importance order
    missing = skill_gap["missing"]

    stops = [("Your skills" if tags is None else "Your resume", "Start", "start", BOTTOM, False)]
    stops += [(display_skill(s), kinds[s].capitalize(), kinds[s], LEVELS[kinds[s]], False) for s in found]
    stops += [(display_skill(s), "Missing", "missing", BOTTOM, True) for s in missing]
    stops += [(career_label, "Top match", "end", TOP, bool(missing))]

    points, previous = [], None
    for name, state, kind, level, dashed in stops:
        points.append({"name": name, "state": state, "kind": kind, "level": level,
                       "from_level": previous, "dashed": dashed})
        previous = level
    lane_kinds = ["typed", "missing"] if tags is None else [PROVEN, COURSEWORK, CLAIMED, "missing"]
    return {"points": points, "lanes": [{"name": kind.capitalize(), "level": LEVELS[kind]} for kind in lane_kinds]}


def fix_steps(skill_gap, roadmap, courses, tags):
    """"Fix first": {"learn": [{"skill", "step", "resources"}], "prove": [names], "last": step or None}.
    learn is one row per missing skill: its roadmap step and free courses. prove names the skills the resume
    has but no project or job shows (none for typed skills, tags None). last is the roadmap's step
    that is not about a key skill (a portfolio, a certificate), unless the resume already shows it."""
    steps = {step["skill"]: step for stage in roadmap["stages"] for step in stage["steps"]} if roadmap else {}
    resources = {course["skill"]: course["resources"] for course in courses}
    key_skills = skill_gap["have"] + skill_gap["missing"]
    learn = [{"skill": skill, "step": steps.get(skill, {}).get("step"), "resources": resources.get(skill, [])}
             for skill in skill_gap["missing"]]
    extra = [step["step"] for skill, step in steps.items() if skill not in key_skills and not step["done"]]
    unproven = [skill for skill in skill_gap["have"] if tags and tags.get(skill) != PROVEN]
    prove = [display_skill(s) for s in sorted(unproven, key=lambda s: LEVELS[tags.get(s, CLAIMED)])]
    return {"learn": learn, "prove": prove, "last": extra[0] if extra else None}
