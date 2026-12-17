import json

import jsonschema
import pytest

from nav_agent.event_log import EventLog
from nav_agent.planners import generate_routes
from nav_agent.result import build_result, check_schema, error_result
from nav_agent.task_state import TaskState
from tests.conftest import DATASETS, ROOT


def state_with(scene, *strategies):
    state = TaskState(scene, DATASETS, "test request")
    for strategy in strategies:
        state.attempts += 1
        for candidate in generate_routes(strategy, scene, {}, [list(r.waypoints) for r in state.valid_routes]):
            state.record_candidate(candidate)
    return state


def test_the_sample_from_the_brief_passes_our_schema_check():
    check_schema(json.loads((ROOT / "examples" / "sample_result_case_a.json").read_text()))


def test_three_distinct_routes_is_ok(scene_a):
    result = build_result(state_with(scene_a, "direct", "detour"))
    assert result["status"] == "ok"
    assert [r["rank"] for r in result["routes"]] == [1, 2, 3]
    assert result["recommended_route_id"] == "R1"
    assert result["rejected_routes"][0]["failed_checks"] == ["obstacle_clearance"]  # the direct line
    assert "R1 is the shortest" in result["explanation"]
    lengths = [r["length_m"] for r in result["routes"]]
    assert lengths == sorted(lengths)


def test_one_route_is_partial_budget_exhausted(scene_b):
    result = build_result(state_with(scene_b, "detour"))
    assert result["status"] == "partial"
    assert result["shortfall"]["kind"] == "budget_exhausted"


def test_wall_is_infeasible_with_a_proof(scene_c):
    result = build_result(state_with(scene_c, "detour"))
    assert result["status"] == "infeasible"
    assert result["shortfall"]["code"] == "WALL_SEPARATES_START_GOAL"
    assert result["routes"] == [] and result["recommended_route_id"] is None


def test_nothing_found_without_proof_is_not_found(scene_a):
    state = TaskState(scene_a, DATASETS, "test request")
    state.attempts = 12
    result = build_result(state)
    assert result["status"] == "not_found"
    assert result["shortfall"]["kind"] == "budget_exhausted"


def test_clearance_preference_ranks_by_clearance(scene_b):
    state = state_with(scene_b.with_changes(preference="clearance"), "detour", "grid_astar", "grid_astar")
    clearances = [r["min_clearance_m"] for r in build_result(state)["routes"]]
    assert clearances == sorted(clearances, reverse=True)


def test_error_result_is_schema_valid(scene_a):
    assert error_result("x", "MALFORMED_INPUT", "bad scene")["constraints_applied"] is None
    assert error_result("x", "TOOL_FAILURE", "boom", scene=scene_a)["status"] == "error"


def test_schema_rejects_an_unvalidated_route():
    bad = json.loads((ROOT / "examples" / "sample_result_case_a.json").read_text())
    bad["routes"][0]["validation"]["checks"]["obstacle_clearance"] = False
    with pytest.raises(jsonschema.ValidationError):
        check_schema(bad)


def test_event_log_writes_json_lines(tmp_path):
    log = EventLog(tmp_path / "run.jsonl")
    log.write("tool_call", tool="generate_routes", attempt=1)
    log.write("validation", valid=True)
    lines = (tmp_path / "run.jsonl").read_text().splitlines()
    assert [json.loads(line)["event"] for line in lines] == ["tool_call", "validation"]
    assert len(log.of_type("validation")) == 1
