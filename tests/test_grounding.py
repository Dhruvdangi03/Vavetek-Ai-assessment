import pytest

from nav_agent.grounding import UngroundedChange, check_grounded

BRIEF_A = "Find three routes and recommend the shortest."
BRIEF_B = "Use case B obstacles and limit altitude to 4 m."
BRIEF_B2 = "Now find the route with the greatest clearance among the feasible routes."


@pytest.mark.parametrize("request_text, changes", [
    (BRIEF_A, {"preference": "shortest"}),
    (BRIEF_B, {"obstacles_from_case": "B", "max_altitude": 4}),
    (BRIEF_B, {"obstacles_from_case": "case_b.json"}),
    (BRIEF_B2, {"preference": "clearance"}),
    ("Remove the wall and fly to the goal", {"remove_obstacle_ids": ["wall"]}),
    ("Keep a clearance of 1.2 m", {"clearance": 1.2}),
    ("Add an obstacle box from 2 2 0 to 3 3 4",
     {"add_obstacles": [{"id": "N1", "min": [2, 2, 0], "max": [3, 3, 4]}]}),
])
def test_changes_stated_in_the_request_are_accepted(request_text, changes):
    check_grounded(changes, request_text)


@pytest.mark.parametrize("request_text, changes, field", [
    # the real failure seen with a live model on case C:
    (BRIEF_A, {"remove_obstacle_ids": ["wall"]}, "remove_obstacle_ids"),
    (BRIEF_A, {"add_obstacles": [{"id": "block1", "min": [4.5, 5.5, 1.5], "max": [5.5, 6.5, 2.5]}]},
     "add_obstacles"),
    (BRIEF_A, {"preference": "clearance"}, "preference"),
    (BRIEF_B, {"max_altitude": 9}, "max_altitude"),            # wrong number
    (BRIEF_B, {"obstacles_from_case": "C"}, "obstacles_from_case"),
    (BRIEF_B, {"max_distance": 50}, "max_distance"),           # not mentioned at all
])
def test_invented_changes_are_refused(request_text, changes, field):
    with pytest.raises(UngroundedChange, match=field):
        check_grounded(changes, request_text)
