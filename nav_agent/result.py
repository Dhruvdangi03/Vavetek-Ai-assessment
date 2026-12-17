"""Build result.json (brief section 5) from the task state.

The status, shortfall and the numbers in the explanation are all decided here,
from validated routes and proofs, never by the LLM. Every result is checked
against schema/result.schema.json before it is written.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import jsonschema

from .config import MAX_ATTEMPTS, MAX_ROUTES
from .feasibility import prove_infeasible
from .ranking import ValidRoute, select_distinct
from .scene import Scene
from .task_state import TaskState
from .validation import validate_route

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "schema" / "result.schema.json"
NO_OBSTACLES_CLEARANCE_M = 1e6     # reported when there is no obstacle to measure from
MAX_REJECTED_LISTED = 20


# ------------------------------------------------------------- final result

def build_result(state: TaskState) -> dict:
    scene = state.scene
    chosen = select_distinct(state.valid_routes, scene.preference, MAX_ROUTES)
    if not chosen and state.proof is None:
        state.proof = prove_infeasible(scene)    # always look for a proof before saying not_found
    status, shortfall = decide_status(len(chosen), state)
    routes = [route_entry(route, rank, scene) for rank, route in enumerate(chosen, start=1)]

    result = {
        "schema_version": "1.0",
        "scene_id": scene.id,
        "request": state.request,
        "status": status,
        "preference": scene.preference,
        "constraints_applied": constraints_applied(scene),
        "routes": routes,
        "recommended_route_id": routes[0]["id"] if routes else None,
        "rejected_routes": [
            {"id": r.id, "waypoints": [list(p) for p in r.waypoints],
             "failed_checks": r.failed_checks, "strategy": r.strategy}
            for r in state.rejected_routes[:MAX_REJECTED_LISTED]
        ],
        "attempts": state.attempts,
        "max_attempts": MAX_ATTEMPTS,
        "explanation": explain(state, routes, shortfall),
        "constraint_changes": state.constraint_notes,
    }
    if shortfall:
        result["shortfall"] = shortfall
    check_schema(result)
    return result


def decide_status(found: int, state: TaskState) -> tuple[str, dict | None]:
    attempts = f"{state.attempts} of {MAX_ATTEMPTS} planning attempts"
    if found == MAX_ROUTES:
        return "ok", None
    if found == 0 and state.proof:
        return "infeasible", {"kind": "proven", "code": state.proof.code, "reason": state.proof.reason}
    if found > 0:
        return "partial", {
            "kind": "budget_exhausted", "code": "SEARCH_BUDGET_EXHAUSTED",
            "reason": f"Found {found} distinct valid route(s) after {attempts}; "
                      f"more distinct routes may exist but the search stopped.",
        }
    return "not_found", {
        "kind": "budget_exhausted", "code": "SEARCH_BUDGET_EXHAUSTED",
        "reason": f"No valid route found after {attempts}, and no infeasibility proof applies.",
    }


def route_entry(route: ValidRoute, rank: int, scene: Scene) -> dict:
    """One route for the result. Waypoints are rounded, so we validate them once more."""
    waypoints = [tuple(round(v, 9) for v in p) for p in route.waypoints]
    report = validate_route(waypoints, scene)
    if not report.is_valid:
        raise RuntimeError(f"route {route.id} became invalid after rounding: {report.failed_checks}")
    return {
        "id": f"R{rank}",
        "rank": rank,
        "waypoints": [list(p) for p in waypoints],
        "length_m": round(report.length_m, 3),
        "min_clearance_m": round(finite_clearance(report.min_clearance_m), 3),
        "validation": {"status": "valid", "checks": report.checks},
        "strategy": route.strategy,
    }


def constraints_applied(scene: Scene) -> dict:
    return {
        "start": list(scene.start),
        "goal": list(scene.goal),
        "max_altitude": scene.max_altitude,
        "max_distance": scene.max_distance,
        "clearance": scene.clearance,
        "obstacle_ids": [o.id for o in scene.obstacles],
    }


def finite_clearance(value: float) -> float:
    return NO_OBSTACLES_CLEARANCE_M if math.isinf(value) else value


def explain(state: TaskState, routes: list[dict], shortfall: dict | None) -> str:
    parts = []
    if routes:
        best = routes[0]
        goal = ("the shortest" if state.scene.preference == "shortest"
                else "the route with the greatest minimum clearance")
        parts.append(f"R1 is {goal} of {len(routes)} distinct valid route(s): "
                     f"{best['length_m']:.3f} m long, minimum clearance {best['min_clearance_m']:.3f} m "
                     f"({best['strategy']}).")
        for other in routes[1:]:
            parts.append(f"{other['id']}: {other['length_m']:.3f} m, clearance "
                         f"{other['min_clearance_m']:.3f} m ({other['strategy']}).")
    if shortfall:
        parts.append(shortfall["reason"])
    if state.rejected_routes:
        first = state.rejected_routes[0]
        parts.append(f"{len(state.rejected_routes)} candidate(s) were rejected by validation, "
                     f"e.g. {first.id} ({first.strategy}) failed {', '.join(first.failed_checks)}.")
    parts.append(f"Used {state.attempts} of {MAX_ATTEMPTS} planning attempts.")
    if state.agent_summary:
        parts.append(f"Agent note: {state.agent_summary}")
    return " ".join(parts)


# ------------------------------------------------------------- error result

def error_result(request: str, code: str, message: str, scene: Scene | None = None,
                 attempts: int = 0) -> dict:
    """Result for malformed input or an unrecovered tool/LLM failure."""
    result = {
        "schema_version": "1.0",
        "scene_id": scene.id if scene else "unknown",
        "request": request,
        "status": "error",
        "preference": scene.preference if scene else None,
        "constraints_applied": constraints_applied(scene) if scene else None,
        "routes": [],
        "recommended_route_id": None,
        "attempts": min(attempts, MAX_ATTEMPTS),
        "max_attempts": MAX_ATTEMPTS,
        "error": {"code": code, "message": message or "unknown error"},
        "explanation": f"Error {code}: {message or 'unknown error'}. No route is reported.",
    }
    check_schema(result)
    return result


# ------------------------------------------------------------------- output

def check_schema(result: dict) -> None:
    schema = json.loads(SCHEMA_PATH.read_text())
    jsonschema.validate(result, schema)


def write_result(path: str | Path, result: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
