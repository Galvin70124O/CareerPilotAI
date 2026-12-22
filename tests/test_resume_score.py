import os

from features.resume_score import SCORE_WEIGHTS, has_phone, score_resume, split_checks

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")


def read(name):
    with open(os.path.join(FIXTURES, name), encoding="utf-8") as f:
        return f.read()


def checklist_ok(result, starts_with):
    return next(item["ok"] for item in result["checklist"] if item["text"].startswith(starts_with))


def test_weights_add_up_to_100():
    assert sum(SCORE_WEIGHTS.values()) == 100


def test_breakdown_adds_up_to_about_the_total():
    result = score_resume(read("good_resume.txt"), "Data Science")
    assert abs(sum(c["score"] for c in result["categories"]) - result["total"]) <= 3
    assert all(0 <= c["score"] <= c["max"] for c in result["categories"])


def test_good_resume_scores_high():
    assert score_resume(read("good_resume.txt"), "Data Science")["total"] >= 80


def test_weak_resume_scores_low():
    assert score_resume(read("weak_resume.txt"), "Web Designing")["total"] <= 30


def test_sections_and_links_found():
    result = score_resume(read("good_resume.txt"), "Data Science")
    for name in ["Education", "Skills", "Projects", "Experience", "Contact info", "GitHub/LinkedIn"]:
        assert checklist_ok(result, name), name


def test_missing_email_and_phone_are_red_flags():
    result = score_resume("Education\nB.Tech\nSkills\nPython", "Python Developer")
    assert not checklist_ok(result, "Email")
    assert not checklist_ok(result, "Phone")


def test_phone_needs_10_digits_not_a_date_range():
    assert has_phone("+91 98765 43210")
    assert not has_phone("2021 - 2025")


def test_tips_quote_the_resume():
    tips = " ".join(score_resume(read("weak_resume.txt"), "Web Designing")["tips"])
    assert "Responsible for maintaining" in tips   # weak bullet start is quoted


def test_three_to_five_tips():
    for name in ["good_resume.txt", "weak_resume.txt"]:
        assert 3 <= len(score_resume(read(name), "Data Science")["tips"]) <= 5


def test_too_much_i_is_flagged():
    result = score_resume(read("weak_resume.txt"), "Web Designing")
    assert not checklist_ok(result, 'Not overusing "I')


# --- what the page shows: only the checks that lost marks, each with its reason ------------

def test_checks_split_into_lost_and_full_marks():
    score = score_resume(read("good_resume.txt"), "Data Science")
    checks = split_checks(score)
    assert [c["key"] for c in checks["lost"]] == ["length", "skill_match"]
    assert [c["key"] for c in checks["full"]] == ["sections", "action_verbs", "impact", "red_flags"]
    assert "words, too short: add projects and results." in checks["lost"][0]["why"][0]
    assert checks["lost"][1]["why"] == ["Key skills for Data Science: 7 of 8"]


def test_every_cause_of_a_lost_mark_is_named_and_none_reads_like_a_pass():
    # one long paragraph is dense AND a very long line, with no bullets and no phone number
    text = "Asha\nasha@example.com\nSkills\nPython\nExperience\n" + "Handled the monthly stock report for the regional team " * 8
    why = {check["key"]: check["why"] for check in split_checks(score_resume(text, "Data Science"))["lost"]}
    assert [reason.split(" ")[0] for reason in why["length"]] == ["Split", "Use", "Your"]
    assert why["red_flags"][0] == "Add your phone number at the top, so a recruiter can contact you."
    assert why["red_flags"][1].startswith("Shorten this very long line:") and len(why["red_flags"]) == 2
    assert not any(reason.startswith("No ") for reasons in why.values() for reason in reasons)


def test_every_check_that_lost_marks_says_why():
    for name in ["good_resume.txt", "weak_resume.txt"]:
        for career in ["Data Science", "Web Designing"]:
            for check in split_checks(score_resume(read(name), career))["lost"]:
                assert check["why"] and all(check["why"]), check["label"]


def test_all_or_no_full_marks_leaves_one_list_empty():
    assert split_checks(score_resume(read("weak_resume.txt"), "Web Designing"))["full"] == []
    perfect = {"categories": [{"key": "length", "label": "Length", "score": 15, "max": 15, "fixes": []}],
               "checklist": [{"text": "Bullet points: 9, aim for 5+", "ok": True, "check": "length"}]}
    assert split_checks(perfect) == {"lost": [], "full": [{"key": "length", "label": "Length", "score": 15, "max": 15,
                                                           "why": ["Bullet points: 9, aim for 5+"]}]}


def test_the_checklist_has_no_brackets():
    for name in ["good_resume.txt", "weak_resume.txt"]:
        assert not any("(" in item["text"] for item in score_resume(read(name), "Data Science")["checklist"])
