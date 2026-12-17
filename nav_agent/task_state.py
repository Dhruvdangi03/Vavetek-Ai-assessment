"""Everything the agent knows during one request, plus the session file.

TaskState holds the current constraints (a Scene), the attempts used, every
validated route and every rejected candidate. The session file keeps the
constraints (and the routes valid under them) between run.py calls.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .feasibility import InfeasibilityProof
from .planners import Candidate
from .ranking import ValidRoute
from .scene import MalformedInput, Point, Scene, parse_scene
from .validation import validate_route


@dataclass
class RejectedRoute:
    id: str
    waypoints: tuple[Point, ...]
    failed_checks: list[str]
    strategy: str


@dataclass
class TaskState:
    scene: Scene
    scene_dir: Path
    request: str
    attempts: int = 0
    valid_routes: list[ValidRoute] = field(default_factory=list)
    rejected_routes: list[RejectedRoute] = field(default_factory=list)
    constraint_notes: list[str] = field(default_factory=list)
    proof: InfeasibilityProof | None = None
    agent_summary: str = ""

    def record_candidate(self, candidate: Candidate) -> ValidRoute | RejectedRoute | None:
        """Validate one generated candidate and file it as valid or rejected.

        Returns None for an exact duplicate of a route we already have.
        """
        known = [r.waypoints for r in self.valid_routes] + [r.waypoints for r in self.rejected_routes]
        if candidate.waypoints in known:
            return None
        report = validate_route(list(candidate.waypoints), self.scene)
        if report.is_valid:
            route = ValidRoute(f"C{len(self.valid_routes) + 1}", candidate.waypoints,
                               report.length_m, report.min_clearance_m, candidate.label)
            self.valid_routes.append(route)
            return route
        rejected = RejectedRoute(f"X{len(self.rejected_routes) + 1}", candidate.waypoints,
                                 report.failed_checks, candidate.label)
        self.rejected_routes.append(rejected)
        return rejected


    def revalidate(self) -> int:
        """Re-check every valid route after the constraints changed.

        Routes that no longer pass move to the rejected list. Returns how many moved.
        """
        still_valid = []
        moved = 0
        for route in self.valid_routes:
            try:
                report = validate_route(list(route.waypoints), self.scene)
                failed = report.failed_checks
            except ValueError:             # start/goal moved: the route no longer fits
                report, failed = None, ["bounds"]
            if report is not None and report.is_valid:
                still_valid.append(ValidRoute(route.id, route.waypoints, report.length_m,
                                              report.min_clearance_m, route.strategy))
            else:
                self.rejected_routes.append(RejectedRoute(
                    f"X{len(self.rejected_routes) + 1}", route.waypoints, failed,
                    f"{route.strategy} [invalid after constraint change]"))
                moved += 1
        self.valid_routes = still_valid
        return moved

# ------------------------------------------------------------------ session

def load_session(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text())
        parse_scene(data["scene"])           # make sure the stored scene is still usable
        return data
    except (json.JSONDecodeError, KeyError, TypeError, MalformedInput) as exc:
        raise MalformedInput(f"session file {path} is unreadable: {exc}") from exc


def save_session(path: Path, state: TaskState) -> None:
    data = {
        "scene": state.scene.to_dict(),
        "scene_dir": str(state.scene_dir),
        "valid_routes": [
            {"waypoints": [list(p) for p in r.waypoints], "strategy": r.strategy}
            for r in state.valid_routes
        ],
        "history": load_history(path) + [state.request],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


def load_history(path: Path) -> list[str]:
    try:
        return list(json.loads(path.read_text()).get("history", []))
    except (OSError, ValueError, AttributeError):
        return []


def carry_over_routes(state: TaskState, session: dict) -> int:
    """Re-check routes from the previous request under the current constraints.

    Routes that are still valid are reused; routes that broke (e.g. a new
    altitude cap) are listed as rejected, which shows the replanning.
    No generator is called, so this does not use a planning attempt.
    Returns the number of routes still valid.
    """
    carried = 0
    for stored in session.get("valid_routes", []):
        label = stored.get("strategy", "earlier request").replace(" [from session]", "")
        candidate = Candidate(f"{label} [from session]",
                              tuple(tuple(p) for p in stored["waypoints"]))
        try:
            outcome = state.record_candidate(candidate)
        except ValueError:          # e.g. start/goal changed, so the shape no longer fits
            continue
        if isinstance(outcome, ValidRoute):
            carried += 1
    return carried
