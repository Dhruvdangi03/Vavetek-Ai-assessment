"""The tools the LLM can call, their JSON schemas, and the retry rules.

The LLM decides which tool to call and with which arguments. Each tool is plain
deterministic code. Results go back to the LLM as JSON.

- Bad arguments (wrong JSON, unknown strategy, impossible value): the tool
  answers {"error": ...} so the LLM can correct itself. No retry is spent.
- Unexpected failures inside a tool: retried up to MAX_TOOL_RETRIES times;
  if it still fails, ToolFailed is raised and the request ends with an error.
"""

from __future__ import annotations

import json
from typing import Callable

from .config import MAX_ATTEMPTS, MAX_TOOL_RETRIES
from .constraints import apply_changes
from .event_log import EventLog
from .feasibility import prove_infeasible
from .grounding import check_grounded
from .planners import STRATEGIES, generate_routes
from .ranking import ValidRoute, select_distinct
from .scene import MalformedInput
from .task_state import TaskState

FaultInjector = Callable[[str], None]     # tests use it to simulate a failing tool


class ToolFailed(RuntimeError):
    """A tool kept failing after all retries."""


def function_spec(name: str, description: str, properties: dict, required: list[str] = ()) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": list(required)}}}


NUMBER = {"type": "number"}
POINT = {"type": "array", "items": NUMBER, "minItems": 3, "maxItems": 3}

TOOL_SPECS = [
    function_spec(
        "update_constraints",
        "Change the task constraints. Pass ONLY the fields the user's request changes; "
        "everything else is kept. Example: 'use case B obstacles and limit altitude to 4 m' -> "
        '{"obstacles_from_case": "B", "max_altitude": 4}.',
        {
            "preference": {"type": "string", "enum": ["shortest", "clearance"],
                           "description": "shortest = shortest route; clearance = greatest clearance"},
            "max_altitude": NUMBER, "max_distance": NUMBER, "clearance": NUMBER,
            "start": POINT, "goal": POINT,
            "obstacles_from_case": {"type": "string",
                                    "description": "use the obstacle set of another case, e.g. 'B'"},
            "add_obstacles": {"type": "array", "items": {"type": "object", "properties": {
                "id": {"type": "string"}, "min": POINT, "max": POINT}, "required": ["id", "min", "max"]}},
            "remove_obstacle_ids": {"type": "array", "items": {"type": "string"}},
        }),
    function_spec(
        "check_feasibility",
        "Look for a proof that NO valid route can exist (start/goal invalid, distance limit, "
        "or a wall blocking the whole space). Call it after the constraints are final.",
        {}),
    function_spec(
        "generate_routes",
        "Run one deterministic route generator and validate every candidate it returns. "
        "Each call uses one of the 12 planning attempts. Strategies: "
        "'direct' (straight line); "
        "'detour' (fly around the blocking obstacles on each side; params: margin 0-5 m, default 0.3); "
        "'grid_astar' (3D grid search; params: resolution 0.1-2 m default 0.5 (smaller = finer but slower), "
        "clearance_weight 0-20 default 0 (higher = stays further from obstacles), "
        "avoid_existing true/false default true (steer away from routes already found, to get distinct ones), "
        "avoid_radius 0.5-5 m default 2).",
        {"strategy": {"type": "string", "enum": list(STRATEGIES)},
         "params": {"type": "object", "description": "strategy parameters (optional)"}},
        ["strategy"]),
    function_spec(
        "rank_routes",
        "Rank the valid routes by the current preference and keep up to 3 distinct ones. "
        "Returns their computed length and minimum clearance.",
        {}),
    function_spec(
        "finish",
        "End the task. Give a one or two sentence summary of your decision that quotes "
        "the computed metrics from rank_routes. Do not invent numbers.",
        {"summary": {"type": "string"}},
        ["summary"]),
]


class ToolBox:
    def __init__(self, state: TaskState, log: EventLog, fault_injector: FaultInjector | None = None):
        self.state = state
        self.log = log
        self.fault_injector = fault_injector
        self.finished = False
        self.finish_warned = False
        self.stale_warned = False
        self.search_warned = False
        self.last_ranking: tuple[str, ...] | None = None   # what rank_routes last showed the LLM
        self.unresolved_input_error: str | None = None
        self.handlers = {
            "update_constraints": self.update_constraints,
            "check_feasibility": self.check_feasibility,
            "generate_routes": self.generate_routes,
            "rank_routes": self.rank_routes,
            "finish": self.finish,
        }

    # ----------------------------------------------------------- dispatch
    def call(self, name: str, raw_arguments: str) -> dict:
        """Run one tool call from the LLM and return its JSON-able result."""
        try:
            args = json.loads(raw_arguments or "{}")
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
        except (json.JSONDecodeError, ValueError) as exc:
            return self.reply(name, {}, {"error": f"could not read the arguments: {exc}"})
        handler = self.handlers.get(name)
        if handler is None:
            return self.reply(name, args, {"error": f"unknown tool {name!r}; use one of {list(self.handlers)}"})

        self.log.write("tool_call", tool=name, args=args)
        for attempt in range(1 + MAX_TOOL_RETRIES):
            try:
                if self.fault_injector:
                    self.fault_injector(name)
                result = handler(args)
                break
            except (ValueError, MalformedInput) as exc:      # bad arguments: tell the LLM
                result = {"error": str(exc)}
                break
            except Exception as exc:                          # unexpected: retry
                if attempt == MAX_TOOL_RETRIES:
                    self.log.write("tool_failed", tool=name, error=repr(exc), retries=MAX_TOOL_RETRIES)
                    raise ToolFailed(f"tool {name!r} failed after {MAX_TOOL_RETRIES} retries: {exc}") from exc
                self.log.write("retry", tool=name, retry=attempt + 1, error=repr(exc))
        return self.reply(name, args, result)

    def reply(self, name: str, args: dict, result: dict) -> dict:
        self.log.write("tool_result", tool=name, result=result)
        return result

    # -------------------------------------------------------------- tools
    def update_constraints(self, args: dict) -> dict:
        state = self.state
        check_grounded(args, state.request)    # only changes the user actually asked for
        try:
            scene, notes = apply_changes(state.scene, args, state.scene_dir)
        except MalformedInput as exc:
            self.unresolved_input_error = str(exc)
            raise
        self.unresolved_input_error = None
        state.scene = scene
        state.constraint_notes.extend(notes)
        state.proof = None
        dropped = state.revalidate()           # routes found earlier must satisfy the new limits
        self.log.write("decision", summary=f"constraints changed: {notes}; "
                                           f"{dropped} earlier route(s) no longer valid")
        return {"ok": True, "changes": notes,
                "constraints": {k: v for k, v in scene.to_dict().items() if k != "bounds"},
                "routes_still_valid": len(state.valid_routes),
                "distinct_valid_routes": len(self.distinct())}

    def check_feasibility(self, args: dict) -> dict:
        proof = prove_infeasible(self.state.scene)
        self.state.proof = proof
        if proof:
            self.log.write("decision", summary=f"infeasible: {proof.code}")
            return {"infeasible": True, "code": proof.code, "reason": proof.reason}
        return {"infeasible": False,
                "note": "no proof of infeasibility; routes may exist, search with generate_routes"}

    def generate_routes(self, args: dict) -> dict:
        state = self.state
        if state.attempts >= MAX_ATTEMPTS:
            return {"error": f"all {MAX_ATTEMPTS} planning attempts are used; call rank_routes and finish",
                    "attempts_left": 0}
        strategy = args.get("strategy")
        params = args.get("params") or {}
        if not isinstance(params, dict):
            raise ValueError("params must be an object")
        existing = [list(r.waypoints) for r in state.valid_routes]
        candidates = generate_routes(strategy, state.scene, params, existing)

        state.attempts += 1                     # one attempt = generator call + validation
        new_valid, new_rejected, duplicates = [], [], 0
        for candidate in candidates:
            outcome = state.record_candidate(candidate)
            if outcome is None:
                duplicates += 1
                continue
            if isinstance(outcome, ValidRoute):
                new_valid.append(route_summary(outcome))
                self.log.write("validation", route=outcome.id, valid=True, strategy=outcome.strategy,
                               length_m=round(outcome.length_m, 3),
                               min_clearance_m=round(outcome.min_clearance_m, 3))
            else:
                new_rejected.append({"id": outcome.id, "strategy": outcome.strategy,
                                     "failed_checks": outcome.failed_checks})
                self.log.write("validation", route=outcome.id, valid=False, strategy=outcome.strategy,
                               failed_checks=outcome.failed_checks)
        result = {
            "attempt": state.attempts, "attempts_left": MAX_ATTEMPTS - state.attempts,
            "candidates_returned": len(candidates),
            "new_valid_routes": new_valid, "new_rejected_routes": new_rejected,
            "duplicates_ignored": duplicates,
            "valid_routes_total": len(state.valid_routes),
            "distinct_valid_routes": len(self.distinct()),
        }
        if not candidates:
            result["note"] = "the generator found no path; try another strategy or parameters"
        return result

    def rank_routes(self, args: dict) -> dict:
        chosen = self.distinct()
        self.last_ranking = tuple(r.id for r in chosen)
        # Show the ids exactly as they will appear in result.json (R1..R3).
        ranking = [{**route_summary(r), "rank": i, "id": f"R{i}", "candidate_id": r.id}
                   for i, r in enumerate(chosen, start=1)]
        return {"preference": self.state.scene.preference, "ranking": ranking,
                "distinct_valid_routes": len(chosen),
                "note": "Quote these R ids and numbers in your finish summary."}

    def finish(self, args: dict) -> dict:
        state = self.state
        found = len(self.distinct())
        attempts_left = MAX_ATTEMPTS - state.attempts
        if found < 3 and attempts_left > 0 and not state.proof and not self.finish_warned:
            self.finish_warned = True    # remind once; a second finish is accepted
            return {"ok": False,
                    "message": f"Only {found} distinct valid route(s) so far and {attempts_left} "
                               f"attempts left. Try other strategies or parameters, or call finish "
                               f"again to stop anyway."}
        if state.attempts == 0 and not state.proof and not self.search_warned:
            self.search_warned = True    # carried-over routes were found for an earlier goal
            return {"ok": False,
                    "message": "You have not searched in this request (0 attempts used). Routes from "
                               "earlier requests were found for a different goal; run generate_routes "
                               "suited to the current preference, then rank_routes and finish."}
        ranking_now = tuple(r.id for r in self.distinct())
        if ranking_now and ranking_now != self.last_ranking and not self.stale_warned:
            self.stale_warned = True     # the summary would quote an old ranking
            return {"ok": False,
                    "message": "The ranking changed since your last rank_routes call (or you did not "
                               "call it). Call rank_routes, then finish with the current numbers."}
        summary = str(args.get("summary", ""))[:600]
        if ranking_now == self.last_ranking:
            state.agent_summary = summary
        else:                            # never put a stale summary next to the real metrics
            self.log.write("decision", summary=f"agent summary dropped (ranking changed): {summary}")
        self.finished = True
        self.log.write("decision", summary=f"agent finished: {summary}")
        return {"ok": True}

    # ------------------------------------------------------------ helpers
    def distinct(self) -> list[ValidRoute]:
        return select_distinct(self.state.valid_routes, self.state.scene.preference)


def route_summary(route: ValidRoute) -> dict:
    return {"id": route.id, "strategy": route.strategy, "length_m": round(route.length_m, 3),
            "min_clearance_m": round(min(route.min_clearance_m, 1e6), 3),  # no obstacles -> inf
            "waypoints": len(route.waypoints)}
