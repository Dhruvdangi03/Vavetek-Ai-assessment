"""End-to-end runs of `run.py` logic with the offline stub LLM.

Covers the brief's test list: a successful run, an invalid route, an infeasible
scene, malformed input and a simulated tool failure (plus LLM failures and the
session flow from section 9).
"""

import json

import pytest

from nav_agent.cli import main
from nav_agent.llm import LLMReply, ToolCall
from nav_agent.result import check_schema
from nav_agent.stub_llm import StubLLM
from tests.conftest import DATASETS

REQUEST_A = "Find three routes and recommend the shortest."


def run(tmp_path, request, scene="case_a.json", llm=None, session=None, fault=None, name="result"):
    out, log = tmp_path / f"{name}.json", tmp_path / f"{name}.jsonl"
    argv = ["--scene", str(DATASETS / scene) if "/" not in scene else scene,
            "--request", request, "--out", str(out), "--log", str(log)]
    if session:
        argv += ["--session", str(session)]
    exit_code = main(argv, llm=llm or StubLLM(), fault_injector=fault)
    result = json.loads(out.read_text())
    check_schema(result)                     # every result must match the schema
    events = [json.loads(line) for line in log.read_text().splitlines()]
    return exit_code, result, events


def event_types(events):
    return [e["event"] for e in events]


# ------------------------------------------------------------------ success

def test_successful_run_case_a(tmp_path):
    code, result, events = run(tmp_path, REQUEST_A)
    assert code == 0
    assert result["status"] == "ok"
    assert len(result["routes"]) == 3 and result["recommended_route_id"] == "R1"
    assert result["request"] == REQUEST_A
    assert 1 <= result["attempts"] <= 12
    assert {"llm_call", "tool_call", "validation", "result"} <= set(event_types(events))


# ------------------------------------------------------------ invalid route

def test_invalid_route_is_rejected_and_never_reported(tmp_path):
    _, result, events = run(tmp_path, REQUEST_A)
    direct = [r for r in result["rejected_routes"] if r["strategy"] == "direct"]
    assert direct and direct[0]["failed_checks"] == ["obstacle_clearance"]
    reported = [r["waypoints"] for r in result["routes"]]
    assert direct[0]["waypoints"] not in reported
    assert any(e["event"] == "validation" and e["valid"] is False for e in events)


class ScriptedLLM:
    """Plays back fixed tool calls, then finishes. Used to test odd model behaviour."""
    name = "scripted"

    def __init__(self, *calls):
        self.calls = list(calls)

    def chat(self, messages, tools):
        if not self.calls:
            return LLMReply(tool_calls=[ToolCall("end", "finish", '{"summary": "done"}')])
        item = self.calls.pop(0)
        if isinstance(item, str):
            return LLMReply(text=item)
        name, args = item
        return LLMReply(tool_calls=[ToolCall(f"c{len(self.calls)}", name, json.dumps(args))])


def test_only_invalid_candidates_gives_not_found(tmp_path):
    llm = ScriptedLLM(("generate_routes", {"strategy": "direct"}))
    _, result, _ = run(tmp_path, REQUEST_A, llm=llm)
    assert result["status"] == "not_found"      # no route, and no proof: never "infeasible"
    assert result["shortfall"]["kind"] == "budget_exhausted"
    assert result["routes"] == []


def test_bad_tool_arguments_go_back_to_the_model(tmp_path):
    llm = ScriptedLLM(("generate_routes", {"strategy": "teleport"}),
                      ("generate_routes", {"strategy": "grid_astar", "params": {"resolution": 99}}),
                      ("generate_routes", {"strategy": "detour"}))
    _, result, events = run(tmp_path, REQUEST_A, llm=llm)
    errors = [e for e in events if e["event"] == "tool_result" and "error" in e["result"]]
    assert len(errors) == 2
    assert result["attempts"] == 1               # bad calls did not use attempts
    assert result["status"] == "ok"


def test_model_answering_in_text_is_nudged_then_finalised(tmp_path):
    llm = ScriptedLLM(("generate_routes", {"strategy": "detour"}), "I think we are done.",
                      "Really done.", "Still done.")
    _, result, events = run(tmp_path, REQUEST_A, llm=llm)
    assert result["status"] == "ok"
    assert any("stopped calling tools" in e.get("summary", "") for e in events)


# --------------------------------------------------------------- infeasible

def test_infeasible_scene_case_c(tmp_path):
    code, result, _ = run(tmp_path, REQUEST_A, scene="case_c.json")
    assert code == 0
    assert result["status"] == "infeasible"
    assert result["shortfall"] == {**result["shortfall"], "kind": "proven",
                                   "code": "WALL_SEPARATES_START_GOAL"}
    assert result["routes"] == [] and result["recommended_route_id"] is None


def test_infeasibility_is_proven_even_if_the_model_skips_the_check(tmp_path):
    llm = ScriptedLLM(("generate_routes", {"strategy": "grid_astar", "params": {"resolution": 1.0}}))
    _, result, _ = run(tmp_path, REQUEST_A, scene="case_c.json", llm=llm)
    assert result["status"] == "infeasible"


# ---------------------------------------------------------- malformed input

def test_malformed_scene_file(tmp_path):
    broken = tmp_path / "broken.json"
    broken.write_text('{"id": "Z", "bounds": "everywhere"}')
    code, result, _ = run(tmp_path, REQUEST_A, scene=str(broken))
    assert code == 0
    assert result["status"] == "error" and result["error"]["code"] == "MALFORMED_INPUT"
    assert result["constraints_applied"] is None


def test_missing_scene_file(tmp_path):
    _, result, _ = run(tmp_path, REQUEST_A, scene=str(tmp_path / "nowhere.json"))
    assert result["error"]["code"] == "MALFORMED_INPUT"


def test_empty_request(tmp_path):
    _, result, _ = run(tmp_path, "   ")
    assert result["error"]["code"] == "MALFORMED_INPUT"


def test_request_naming_an_unknown_case(tmp_path):
    _, result, _ = run(tmp_path, "Use case Z obstacles and find a route.")
    assert result["status"] == "error" and result["error"]["code"] == "MALFORMED_INPUT"
    assert "case_z.json" in result["error"]["message"]


# ------------------------------------------------------ simulated failures

class FailingTool:
    """Makes one tool raise an unexpected error the first `times` calls."""

    def __init__(self, tool, times):
        self.tool, self.times, self.seen = tool, times, 0

    def __call__(self, name):
        if name == self.tool:
            self.seen += 1
            if self.seen <= self.times:
                raise ConnectionError(f"simulated failure #{self.seen} of {name}")


def test_tool_failure_is_retried_and_recovered(tmp_path):
    _, result, events = run(tmp_path, REQUEST_A, fault=FailingTool("generate_routes", 2))
    assert result["status"] == "ok"
    retries = [e for e in events if e["event"] == "retry"]
    assert [e["retry"] for e in retries] == [1, 2]


def test_tool_failure_after_three_retries_is_an_error(tmp_path):
    code, result, events = run(tmp_path, REQUEST_A, fault=FailingTool("generate_routes", 99))
    assert code == 0
    assert result["status"] == "error" and result["error"]["code"] == "TOOL_FAILURE"
    assert len([e for e in events if e["event"] == "retry"]) == 3


def test_llm_outage_is_retried_and_recovered(tmp_path):
    _, result, _ = run(tmp_path, REQUEST_A, llm=StubLLM(fail_first_calls=3))
    assert result["status"] == "ok"


def test_llm_outage_after_three_retries_is_an_error(tmp_path):
    _, result, _ = run(tmp_path, REQUEST_A, llm=StubLLM(fail_first_calls=4))
    assert result["status"] == "error" and result["error"]["code"] == "LLM_FAILURE"


def test_missing_api_key_is_an_llm_error(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_MODEL", "some-model")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    out = tmp_path / "r.json"
    assert main(["--scene", str(DATASETS / "case_a.json"), "--request", REQUEST_A,
                 "--out", str(out), "--log", str(tmp_path / "r.jsonl")]) == 0
    assert json.loads(out.read_text())["error"]["code"] == "LLM_FAILURE"


# ----------------------------------------------------- session (section 9)

def test_session_flow_a_then_b_then_clearance(tmp_path):
    session = tmp_path / "session.json"
    _, a, _ = run(tmp_path, REQUEST_A, session=session, name="A")
    _, b, _ = run(tmp_path, "Use case B obstacles and limit altitude to 4 m.", session=session, name="B")
    _, bc, _ = run(tmp_path, "Now find the route with the greatest clearance among the feasible routes.",
                   session=session, name="BC")

    assert a["status"] == "ok"
    # B: new obstacles and cap, everything else retained
    assert b["constraints_applied"]["obstacle_ids"] == ["O1", "O2"]
    assert b["constraints_applied"]["max_altitude"] == 4
    assert {k: b["constraints_applied"][k] for k in ("start", "goal", "max_distance", "clearance")} == \
           {k: a["constraints_applied"][k] for k in ("start", "goal", "max_distance", "clearance")}
    assert b["status"] in ("ok", "partial")
    assert all(p[2] <= 4 for r in b["routes"] for p in r["waypoints"])
    # B clearance: same constraints, new preference, ranked by clearance
    assert bc["preference"] == "clearance"
    assert bc["constraints_applied"] == b["constraints_applied"]
    clearances = [r["min_clearance_m"] for r in bc["routes"]]
    assert clearances == sorted(clearances, reverse=True)
    assert clearances[0] > b["routes"][0]["min_clearance_m"]


def test_summary_quoting_an_old_ranking_is_refused_then_dropped(tmp_path):
    # rank after detour, then find a shorter route, then finish without ranking again
    llm = ScriptedLLM(("generate_routes", {"strategy": "detour"}), ("rank_routes", {}),
                      ("generate_routes", {"strategy": "grid_astar", "params": {"avoid_existing": False}}),
                      ("finish", {"summary": "R1 is 10.722 m"}))
    _, result, events = run(tmp_path, REQUEST_A, llm=llm)
    finish_replies = [e["result"] for e in events if e["event"] == "tool_result" and e["tool"] == "finish"]
    assert finish_replies[0]["ok"] is False and "ranking changed" in finish_replies[0]["message"]
    assert "Agent note" not in result["explanation"]       # the stale summary is not shown
    assert result["routes"][0]["length_m"] < 10.722


def test_rank_routes_shows_final_ids(tmp_path):
    llm = ScriptedLLM(("generate_routes", {"strategy": "detour"}), ("rank_routes", {}),
                      ("finish", {"summary": "R1 wins"}))
    _, result, events = run(tmp_path, REQUEST_A, llm=llm)
    ranking = next(e["result"]["ranking"] for e in events
                   if e["event"] == "tool_result" and e["tool"] == "rank_routes")
    assert [r["id"] for r in ranking] == ["R1", "R2", "R3"]
    assert result["explanation"].endswith("Agent note: R1 wins")


def test_model_cannot_remove_the_wall_to_escape_infeasibility(tmp_path):
    # Replays what a real model did on case C: after the proof it removed the wall.
    llm = ScriptedLLM(("check_feasibility", {}),
                      ("update_constraints", {"remove_obstacle_ids": ["wall"]}),
                      ("generate_routes", {"strategy": "direct"}))
    _, result, events = run(tmp_path, REQUEST_A, scene="case_c.json", llm=llm)
    refused = [e["result"] for e in events if e["event"] == "tool_result" and e["tool"] == "update_constraints"]
    assert "Refused" in refused[0]["error"]
    assert result["status"] == "infeasible"
    assert result["constraints_applied"]["obstacle_ids"] == ["wall"]
    assert result["routes"] == []


def test_finishing_on_carried_over_routes_without_searching_is_reminded_once(tmp_path):
    # This happened with a real model: it re-ranked the session's routes and stopped.
    session = tmp_path / "session.json"
    run(tmp_path, REQUEST_A, session=session, name="first")     # stub finds 3 routes
    llm = ScriptedLLM(("update_constraints", {"preference": "clearance"}), ("rank_routes", {}),
                      ("finish", {"summary": "done"}),
                      ("generate_routes", {"strategy": "grid_astar", "params": {"clearance_weight": 3}}),
                      ("rank_routes", {}))
    _, result, events = run(tmp_path, "Now find the route with the greatest clearance.",
                            llm=llm, session=session, name="second")
    first_finish = next(e["result"] for e in events if e["event"] == "tool_result" and e["tool"] == "finish")
    assert first_finish["ok"] is False and "not searched" in first_finish["message"]
    assert result["attempts"] == 1 and result["preference"] == "clearance"


def test_unset_provider_prints_a_stub_notice(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("nav_agent.cli.load_dotenv", lambda: None)   # ignore any local .env
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    out, log = tmp_path / "r.json", tmp_path / "run.jsonl"
    main(["--scene", str(DATASETS / "case_a.json"), "--request", "Find three routes and recommend the shortest.",
          "--out", str(out), "--log", str(log)])
    assert "LLM_PROVIDER is not set" in capsys.readouterr().err
    assert "LLM_PROVIDER is not set" in log.read_text()
    assert json.loads(out.read_text())["status"] == "ok"


def test_configured_provider_prints_no_notice(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("nav_agent.cli.load_dotenv", lambda: None)
    monkeypatch.setenv("LLM_PROVIDER", "stub")
    main(["--scene", str(DATASETS / "case_a.json"), "--request", "Find three routes and recommend the shortest.",
          "--out", str(tmp_path / "r.json"), "--log", str(tmp_path / "run.jsonl")])
    assert "LLM_PROVIDER is not set" not in capsys.readouterr().err
