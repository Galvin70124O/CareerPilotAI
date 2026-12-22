"""The route at the top of the report (features/route.py)."""
from features.route import BOTTOM, TOP, build_route, fix_steps


def gap(have, missing):
    return {"have": have, "missing": missing, "total": len(have) + len(missing)}


def states(route):
    return [(p["name"], p["state"]) for p in route["points"]]


def test_points_go_from_proven_to_claimed_to_missing_to_the_career():
    route = build_route(gap(["git", "sql", "statistics"], ["r"]),
                        {"git": "claimed", "sql": "proven", "statistics": "coursework"}, "Data Science")
    assert states(route) == [("Your resume", "Start"), ("SQL", "Proven"), ("Statistics", "Coursework"),
                             ("Git", "Claimed"), ("R", "Missing"), ("Data Science", "Top match")]


def test_missing_is_the_lowest_level_and_the_career_is_the_highest():
    points = build_route(gap(["sql"], ["r"]), {"sql": "claimed"}, "Data Science")["points"]
    by_name = {p["name"]: p for p in points}
    assert by_name["R"]["level"] == BOTTOM == max(p["level"] for p in points)
    assert by_name["Data Science"]["level"] == TOP == min(p["level"] for p in points)


def test_only_the_legs_through_missing_skills_are_dashed():
    points = build_route(gap(["sql"], ["r"]), {"sql": "proven"}, "Data Science")["points"]
    assert [p["dashed"] for p in points] == [False, False, True, True]     # down to R, then up to the career


def test_nothing_missing_is_solid_all_the_way():
    points = build_route(gap(["sql", "git"], []), {"sql": "proven", "git": "claimed"}, "Data Science")["points"]
    assert not any(p["dashed"] for p in points)


def test_no_skills_found_is_dashed_from_the_start():
    points = build_route(gap([], ["sql", "r"]), {}, "Data Science")["points"]
    assert [p["dashed"] for p in points] == [False, True, True, True]


def test_typed_skills_have_no_evidence_levels():
    route = build_route(gap(["sql"], ["r"]), None, "Data Science")
    assert states(route)[:2] == [("Your skills", "Start"), ("SQL", "Typed")]
    assert [lane["name"] for lane in route["lanes"]] == ["Typed", "Missing"]


def test_each_leg_starts_where_the_last_one_ended():
    points = build_route(gap(["sql", "git"], ["r"]), {"sql": "proven", "git": "claimed"}, "X")["points"]
    assert points[0]["from_level"] is None
    assert [p["from_level"] for p in points[1:]] == [p["level"] for p in points[:-1]]


def test_fix_steps_pair_each_missing_skill_with_its_step_and_courses():
    gap = {"have": ["python"], "missing": ["r"]}
    steps = [{"skill": "python", "step": "Learn Python", "done": True}, {"skill": "r", "step": "Learn R", "done": False},
             {"skill": "portfolio", "step": "Build a portfolio", "done": False}]
    fix = fix_steps(gap, {"stages": [{"steps": steps}]}, [{"skill": "r", "resources": ["link"]}], None)
    assert fix == {"learn": [{"skill": "r", "step": "Learn R", "resources": ["link"]}], "prove": [], "last": "Build a portfolio"}


def test_fix_steps_ask_for_proof_of_the_skills_no_project_shows():
    tags = {"python": "proven", "sql": "claimed", "statistics": "coursework"}
    assert fix_steps(gap(["python", "sql", "statistics"], []), None, [], tags)["prove"] == ["Statistics", "SQL"]


def test_fix_steps_leave_out_a_last_step_that_is_already_done():
    steps = [{"skill": "portfolio", "step": "Build a portfolio", "done": True}]
    assert fix_steps(gap([], []), {"stages": [{"steps": steps}]}, [], {}) == {"learn": [], "prove": [], "last": None}
