"""
The top of the report: "Do this first" (first_step) and the summary under it, plus a warning when the
resume can't separate the top two careers.

Both state what was found. They never tell the reader to apply: a resume alone can't show that.
"Do this first" follows a readiness level, which uses two things the page already shows: the match band
of the top career (strong / moderate / weak, from features/ranking.py) and the evidence tag of each of
the career's key skills (features/evidence.py). The thresholds below are DESIGN CHOICES, not measured from data.
"""
from features.evidence import CLAIMED, PROVEN, STRENGTH, evidence_tags, heading_of
from features.resume_score import lines_of
from features.skills import CAREER_SKILLS, KNOWN_SKILLS, display_skill

# Design choice: about what one or two solid projects can show. Not measured.
SKILLS_NEEDED = 3
# Design choice: two matches closer than this many percentage points are "too close to call". Not measured.
CLOSE_GAP = 10
SECTIONS_THAT_HELP = ["Projects", "Experience", "Skills", "Education"]

# The three levels, named by what was found. "Compare versions" shows them as before and after.
READY = f"{SKILLS_NEEDED} or more key skills proven"
ONE_PROJECT = f"{SKILLS_NEEDED} or more key skills found"
NOT_READY = f"Weak match, or fewer than {SKILLS_NEEDED} key skills found"
NAMED = 3   # name this many skills in the summary, then "and N more" (the route lists them all)
RULE = [
    (READY, f"A strong or moderate match, and at least {SKILLS_NEEDED} of the career's key skills are "
            "proven in a project, internship or job."),
    (ONE_PROJECT, f"A strong or moderate match, and at least {SKILLS_NEEDED} key skills appear, "
                  f"but fewer than {SKILLS_NEEDED} are proven."),
    (NOT_READY, f"A weak match, or fewer than {SKILLS_NEEDED} key skills appear in the resume."),
]


def join_words(words):
    """["A"] -> "A", ["A", "B"] -> "A and B", ["A", "B", "C"] -> "A, B and C"."""
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def named(skills):
    """"Machine Learning, R", or the first three "and 2 more"."""
    rest = len(skills) - NAMED
    return ", ".join(display_skill(s) for s in skills[:NAMED]) + (f" and {rest} more" if rest > 0 else "")


def summary(top_career, skill_gap, insights):
    """The facts under "Do this first": [(title, text)], on the page and in the PDF. insights is None for typed skills."""
    have, missing = skill_gap["have"], skill_gap["missing"]
    if insights is None:
        strongest = ("Skills found", named(have) or "None found yet")
    else:
        tags = insights["evidence"]
        proven = [s for s in have if tags.get(s) == PROVEN]
        by_strength = sorted(have, key=lambda s: -STRENGTH[tags.get(s, CLAIMED)])
        strongest = ("Strongest skills", named(proven) or (f"{named(by_strength)}. None proven yet." if have else "None found yet"))
    return [(f"{top_career['percent']}% match, {top_career['band']}", f"{len(have)} of {skill_gap['total']} key skills found"),
            strongest, ("Missing skills", named(missing) or "None")]


def learn(skill, career_label, source):
    return f"Learn {display_skill(skill)}. It is a key skill for {career_label} and missing from your {source}."


def is_prove_first(level, missing):
    """True when the next step is to prove skills the resume already has, False when it is to learn a missing one.
    "Fix first" puts the matching row on top."""
    return level == ONE_PROJECT or not missing


def is_only_match_weak(level, have):
    """Enough key skills, but the match itself is weak."""
    return level == NOT_READY and len(have) >= SKILLS_NEEDED


def next_step(level, career_label, have, proven, missing, tags):
    """The one thing to do first, in a sentence. None when every key skill is proven."""
    if is_only_match_weak(level, have):
        return (f"Build one project that uses {join_words([display_skill(s) for s in have[:SKILLS_NEEDED]])}, "
                f"then list it under Projects so the resume reads clearly as {career_label}.")
    if not is_prove_first(level, missing):
        return learn(missing[0], career_label, "resume")
    # coursework skills first: they are closest to proven
    unproven = sorted((s for s in have if s not in proven), key=lambda s: -STRENGTH[tags[s]])
    picks = [display_skill(s) for s in unproven[:max(SKILLS_NEEDED - len(proven), 1)]]
    return f"Use {join_words(picks)} in one project, so {'it is' if len(picks) == 1 else 'they are'} proven." if picks else None


def first_step(top_career, skill_gap, insights, score):
    """"Do this first": {"text", "link", "target"}, one action and the section that shows how
    (target None = the home page). insights and score are None for typed skills."""
    if insights:
        text = insights["readiness"]["next_step"]
    else:
        text = learn(skill_gap["missing"][0], top_career["label"], "list") if skill_gap["missing"] else None
    if insights and is_only_match_weak(insights["readiness"]["level"], skill_gap["have"]):
        return {"text": text, "link": "See your matches", "target": "careers"}
    if text:
        return {"text": text, "link": "See the steps", "target": "fix-first"}
    if insights:        # every key skill is proven: the tip that wins back the most marks, or the one about job ads
        link, target = ("See your score", "score") if score["total"] < 100 else ("Match a job ad", "tools")
        return {"text": score["tips"][0], "link": link, "target": target}
    return {"text": "Upload your resume, so we can check which of these skills it proves.",
            "link": "Upload a resume", "target": None}


def readiness(top_career, tags):
    """{"level", "career", "proven", "have", "total", "next_step", "prove_first"} for the top career.
    top_career is the first item of rank_careers; tags come from evidence_tags."""
    key_skills = CAREER_SKILLS.get(top_career["career"], [])
    have = [s for s in key_skills if s in tags]
    proven = [s for s in have if tags[s] == PROVEN]
    missing = [s for s in key_skills if s not in tags]
    if top_career["band"] != "weak" and len(proven) >= SKILLS_NEEDED:
        level = READY
    elif top_career["band"] != "weak" and len(have) >= SKILLS_NEEDED:
        level = ONE_PROJECT
    else:
        level = NOT_READY
    return {
        "level": level,
        "career": top_career["label"],
        "proven": len(proven),
        "have": len(have),
        "total": len(key_skills),
        "next_step": next_step(level, top_career["label"], have, proven, missing, tags),
        "prove_first": is_prove_first(level, missing),
    }


def low_information(top_careers, text):
    """A warning when the top two careers are under CLOSE_GAP points apart, else None."""
    if len(top_careers) < 2:
        return None
    first, second = top_careers[0], top_careers[1]
    if first["percent"] - second["percent"] >= CLOSE_GAP:
        return None
    # same heading test as the evidence tags, so a "Skills: Excel, Tally" line counts as a Skills section
    present = {heading_of(line) for line in lines_of(text)}
    missing = [name for name in SECTIONS_THAT_HELP if name not in present]
    if missing:
        hint = f"Add {'a ' if len(missing) == 1 else ''}{join_words(missing)} section{'s' if len(missing) > 1 else ''} with specific details."
    else:
        hint = "Add specific details to your projects and experience: tools used, what you built, results."
    return {
        "first": first["label"], "first_percent": first["percent"],
        "second": second["label"], "second_percent": second["percent"],
        "missing_sections": missing,
        "message": (f"Your top two matches are close: {first['label']} at {first['percent']}%, "
                    f"{second['label']} at {second['percent']}%. This resume doesn't separate them yet. {hint}"),
    }


def resume_insights(text, top_careers, skill_gap):
    """Evidence tags, readiness and low-information warning for an UPLOADED resume
    (the page and the PDF both call this, so they always agree)."""
    tags = evidence_tags(text, set(KNOWN_SKILLS) | set(skill_gap["have"]))
    return {"evidence": tags, "readiness": readiness(top_careers[0], tags),
            "low_info": low_information(top_careers, text)}
