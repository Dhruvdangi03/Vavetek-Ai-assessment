import pytest

from nav_agent.constraints import apply_changes, case_file
from nav_agent.planners import Candidate
from nav_agent.scene import MalformedInput
from nav_agent.task_state import TaskState, carry_over_routes, load_session, save_session
from tests.conftest import DATASETS

START, GOAL = (1.0, 5.0, 2.0), (9.0, 5.0, 2.0)
OVER_THE_TOP = Candidate("detour +z", (START, (3.2, 5, 5.8), (6.8, 5, 5.8), GOAL))
AROUND_PLUS_Y = Candidate("detour +y", (START, (3.2, 7.8, 2), (6.8, 7.8, 2), GOAL))


def test_use_case_b_obstacles_and_limit_altitude_keeps_the_rest(scene_a):
    scene, notes = apply_changes(scene_a, {"obstacles_from_case": "B", "max_altitude": 4}, DATASETS)
    assert [o.id for o in scene.obstacles] == ["O1", "O2"]
    assert scene.max_altitude == 4
    # unchanged constraints are kept
    assert (scene.start, scene.goal, scene.max_distance, scene.clearance) == \
           (scene_a.start, scene_a.goal, scene_a.max_distance, scene_a.clearance)
    assert len(notes) == 2


@pytest.mark.parametrize("name", ["B", "case B", "case_b", "Case_B.json"])
def test_case_names_resolve_next_to_the_scene(name):
    assert case_file(name, DATASETS) == DATASETS / "case_b.json"


def test_unknown_case_and_bad_changes(scene_a):
    with pytest.raises(MalformedInput, match="not found"):
        apply_changes(scene_a, {"obstacles_from_case": "Z"}, DATASETS)
    with pytest.raises(MalformedInput):
        apply_changes(scene_a, {"max_altitude": "low"}, DATASETS)
    with pytest.raises(MalformedInput):
        apply_changes(scene_a, {"teleport": True}, DATASETS)


def test_add_and_remove_obstacles(scene_a):
    scene, _ = apply_changes(scene_a, {"add_obstacles": [{"id": "N", "min": [0, 0, 0], "max": [1, 1, 1]}],
                                       "remove_obstacle_ids": ["O1"]}, DATASETS)
    assert [o.id for o in scene.obstacles] == ["N"]


def test_record_candidate_sorts_valid_and_rejected(scene_b):
    state = TaskState(scene_b, DATASETS, "test")
    assert state.record_candidate(AROUND_PLUS_Y).id == "C1"
    rejected = state.record_candidate(OVER_THE_TOP)
    assert rejected.failed_checks == ["altitude"]
    assert state.record_candidate(AROUND_PLUS_Y) is None    # duplicate ignored


def test_session_round_trip_and_replanning(tmp_path, scene_a, scene_b):
    path = tmp_path / "session.json"
    first = TaskState(scene_a, DATASETS, "first request")
    first.record_candidate(AROUND_PLUS_Y)
    first.record_candidate(OVER_THE_TOP)
    save_session(path, first)

    session = load_session(path)
    assert session["history"] == ["first request"]
    # Under case B limits the over-the-top route breaks the 4 m cap: it is re-checked, not trusted.
    second = TaskState(scene_b, DATASETS, "second request")
    assert carry_over_routes(second, session) == 1
    assert [r.failed_checks for r in second.rejected_routes] == [["altitude"]]
    assert second.attempts == 0


def test_corrupt_session_is_malformed_input(tmp_path):
    path = tmp_path / "session.json"
    path.write_text("{oops")
    with pytest.raises(MalformedInput):
        load_session(path)
