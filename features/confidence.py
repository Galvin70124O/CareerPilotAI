"""
The "not sure" rule: when the classifier's top-1 percent for an UPLOADED RESUME is below NOT_SURE_BELOW,
the page says "best guess" and shows the top 3, instead of presenting the top career as an answer.

NOT_SURE_BELOW is a percent (the same whole number the page shows). None = the rule is off.
It is set BY HAND from evaluation/real/evaluate_real.py, which picks it on one half of the real-resume set
and reports it on the other half (target: 80% accuracy when sure, at least 50% of resumes sure).
If no threshold reaches that target, it stays None. Typed skill lists never trigger it: the threshold
was measured on resumes only.
"""
NOT_SURE_BELOW = None


def is_not_sure(top_careers, is_resume):
    """True when this resume's best match is below the confidence threshold."""
    if NOT_SURE_BELOW is None or not is_resume or not top_careers:
        return False
    return top_careers[0]["percent"] < NOT_SURE_BELOW
