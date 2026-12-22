"""
Names shown to the user for each career.

The model and the data keep the original category names (e.g. "Advocate"). Some names are
misleading on their own, so we show a clearer name on the page. Add more here if needed.
"""
DISPLAY_NAMES = {
    # The "Advocate" resumes are lawyers AND victim/patient/customer advocates
    "Advocate": "Advocate, Legal & Social Services",
}


def is_career_name(skill, careers):
    """True for a skill that is also a career's name, such as "data science" or "blockchain"."""
    return skill.lower() in {name.lower() for career in careers for name in (career, display_name(career))}


def display_name(career):
    # "SDE (Fresher)" -> "SDE, Fresher": round brackets look square in the page font (B612)
    return DISPLAY_NAMES.get(career, career).replace(" (", ", ").replace(")", "")
