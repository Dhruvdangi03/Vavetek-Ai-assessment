"""Route validation (brief section 4, "Valid route" and "Metrics").

Whole segments are checked, not only waypoints:
- bounds and altitude: the allowed region is a box, which is convex, so if both
  ends of a straight segment are inside, every point between them is inside too;
- obstacles: the exact minimum segment-to-box distance (see geometry.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .config import MAX_WAYPOINTS, TOLERANCE_M
from .geometry import path_length, segment_box_distance
from .scene import Point, Scene

CHECK_NAMES = ("obstacle_clearance", "bounds", "altitude", "distance")


class BadRouteShape(ValueError):
    """The waypoint list itself is unusable (a generator bug, not an invalid route)."""


@dataclass(frozen=True)
class RouteReport:
    checks: dict[str, bool]
    length_m: float
    min_clearance_m: float      # math.inf when the scene has no obstacles

    @property
    def is_valid(self) -> bool:
        return all(self.checks.values())

    @property
    def failed_checks(self) -> list[str]:
        return [name for name in CHECK_NAMES if not self.checks[name]]


def validate_route(waypoints: list[Point], scene: Scene) -> RouteReport:
    check_shape(waypoints, scene)
    length = path_length(waypoints)
    clearance = route_min_clearance(waypoints, scene)
    checks = {
        "obstacle_clearance": clearance >= scene.clearance - TOLERANCE_M,
        "bounds": all(inside_bounds(p, scene) for p in waypoints),
        "altitude": all(p[2] <= scene.max_altitude + TOLERANCE_M for p in waypoints),
        "distance": length <= scene.max_distance + TOLERANCE_M,
    }
    return RouteReport(checks=checks, length_m=length, min_clearance_m=clearance)


def route_min_clearance(waypoints: list[Point], scene: Scene) -> float:
    """Smallest distance from any point of the route to any obstacle."""
    return min(
        (segment_box_distance(a, b, box)
         for a, b in zip(waypoints, waypoints[1:])
         for box in scene.obstacles),
        default=math.inf,
    )


def inside_bounds(p: Point, scene: Scene) -> bool:
    return all(lo - TOLERANCE_M <= v <= hi + TOLERANCE_M
               for v, lo, hi in zip(p, scene.bounds.min, scene.bounds.max))


def check_shape(waypoints: list[Point], scene: Scene) -> None:
    if not 2 <= len(waypoints) <= MAX_WAYPOINTS:
        raise BadRouteShape(f"a route needs 2..{MAX_WAYPOINTS} waypoints, got {len(waypoints)}")
    if not same_point(waypoints[0], scene.start) or not same_point(waypoints[-1], scene.goal):
        raise BadRouteShape("a route must start at the start point and end at the goal")


def same_point(a: Point, b: Point) -> bool:
    return all(abs(x - y) <= TOLERANCE_M for x, y in zip(a, b))
