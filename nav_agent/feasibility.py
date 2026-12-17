"""Proofs that no valid route can exist (status "infeasible").

We only claim infeasibility when one of these simple, checkable arguments holds:

1. START_OR_GOAL_INVALID     - start or goal breaks a constraint itself.
2. DISTANCE_LIMIT            - even the straight line is longer than max_distance.
3. WALL_SEPARATES_START_GOAL - one obstacle blocks the whole allowed cross-section:
   along some axis the obstacle's slab lies between start and goal, so every path
   must cross that slab. Inside the slab, a point's distance to the obstacle comes
   only from the two other axes. If even the farthest corner of the allowed
   cross-section is closer than the clearance, every crossing point is invalid.

Anything else is never called infeasible (the agent reports not_found instead).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .config import TOLERANCE_M
from .geometry import distance, point_box_distance
from .scene import Box, Point, Scene
from .validation import inside_bounds

AXES = "xyz"


@dataclass(frozen=True)
class InfeasibilityProof:
    code: str
    reason: str


def prove_infeasible(scene: Scene) -> InfeasibilityProof | None:
    return (check_endpoints(scene)
            or check_distance_limit(scene)
            or check_separating_wall(scene))


def check_endpoints(scene: Scene) -> InfeasibilityProof | None:
    for name, point in (("start", scene.start), ("goal", scene.goal)):
        problem = endpoint_problem(point, scene)
        if problem:
            return InfeasibilityProof("START_OR_GOAL_INVALID",
                                      f"The {name} point {list(point)} {problem}, so no route can be valid.")
    return None


def endpoint_problem(point: Point, scene: Scene) -> str | None:
    if not inside_bounds(point, scene):
        return "is outside the bounds"
    if point[2] > scene.max_altitude + TOLERANCE_M:
        return f"is above the altitude cap of {scene.max_altitude} m"
    for box in scene.obstacles:
        gap = point_box_distance(point, box)
        if gap < scene.clearance - TOLERANCE_M:
            return f"is only {gap:.3f} m from obstacle {box.id} (clearance {scene.clearance} m)"
    return None


def check_distance_limit(scene: Scene) -> InfeasibilityProof | None:
    straight = distance(scene.start, scene.goal)
    if straight > scene.max_distance + TOLERANCE_M:
        return InfeasibilityProof(
            "DISTANCE_LIMIT",
            f"The straight-line distance from start to goal is {straight:.3f} m, "
            f"more than the {scene.max_distance} m limit; every route is at least that long.")
    return None


def check_separating_wall(scene: Scene) -> InfeasibilityProof | None:
    allowed_min, allowed_max = allowed_space(scene)
    for box in scene.obstacles:
        for axis in range(3):
            if not slab_between(box, axis, scene.start, scene.goal):
                continue
            others = [a for a in range(3) if a != axis]
            # Largest gap between the obstacle and the edge of the allowed space, per axis.
            gaps = [max(box.min[a] - allowed_min[a], allowed_max[a] - box.max[a], 0.0) for a in others]
            worst = math.hypot(*gaps)
            if worst < scene.clearance - TOLERANCE_M:
                return InfeasibilityProof(
                    "WALL_SEPARATES_START_GOAL",
                    f"Obstacle {box.id} spans {AXES[axis]} = {box.min[axis]:g}..{box.max[axis]:g} "
                    f"between start and goal and covers the whole allowed "
                    f"{AXES[others[0]]}{AXES[others[1]]} cross-section (largest gap {worst:.3f} m "
                    f"< clearance {scene.clearance} m), so every path must pass too close to it.")
    return None


def allowed_space(scene: Scene) -> tuple[Point, Point]:
    """The bounds, with the top capped at max_altitude."""
    low = scene.bounds.min
    high = (scene.bounds.max[0], scene.bounds.max[1], min(scene.bounds.max[2], scene.max_altitude))
    return low, high


def slab_between(box: Box, axis: int, start: Point, goal: Point) -> bool:
    """Does the obstacle's interval on this axis overlap the stretch between start and goal?

    A continuous path from start to goal takes every value in that stretch,
    so it must pass through the obstacle's slab.
    """
    low, high = sorted((start[axis], goal[axis]))
    return box.min[axis] <= high and box.max[axis] >= low
