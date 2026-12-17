"""Ranking and selection of valid routes (brief section 4, "Ranking").

shortest : ascending length.     clearance : descending min clearance.
Primary values within 0.001 m are a tie, broken by the other metric (more
clearance for shortest, shorter length for clearance), then fewer waypoints,
then lexicographic waypoint order.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cmp_to_key

from .config import MAX_ROUTES, TIE_M
from .distinctness import are_distinct
from .scene import Point


@dataclass(frozen=True)
class ValidRoute:
    """A route that passed validation, with its computed metrics."""

    id: str
    waypoints: tuple[Point, ...]
    length_m: float
    min_clearance_m: float
    strategy: str = ""


def rank_routes(routes: list[ValidRoute], preference: str) -> list[ValidRoute]:
    """Sort routes best-first for the given preference."""
    return sorted(routes, key=cmp_to_key(lambda a, b: compare(a, b, preference)))


def select_distinct(routes: list[ValidRoute], preference: str,
                    limit: int = MAX_ROUTES) -> list[ValidRoute]:
    """Best-first, keep each route only if it is distinct from every route kept so far."""
    chosen: list[ValidRoute] = []
    for route in rank_routes(routes, preference):
        if all(are_distinct(list(route.waypoints), list(c.waypoints)) for c in chosen):
            chosen.append(route)
        if len(chosen) == limit:
            break
    return chosen


def compare(a: ValidRoute, b: ValidRoute, preference: str) -> int:
    """Negative if a ranks before b, positive if after, 0 if identical."""
    shorter_first = compare_values(a.length_m, b.length_m)
    more_clearance_first = compare_values(b.min_clearance_m, a.min_clearance_m)
    if preference == "clearance":
        order = [more_clearance_first, shorter_first]
    else:
        order = [shorter_first, more_clearance_first]
    order.append(len(a.waypoints) - len(b.waypoints))
    order.append(compare_plain(a.waypoints, b.waypoints))
    return next((result for result in order if result != 0), 0)


def compare_values(x: float, y: float) -> int:
    """Compare with the 0.001 m tie tolerance (-1: x smaller, 1: x larger)."""
    if x == y or abs(x - y) <= TIE_M:
        return 0
    return -1 if x < y else 1


def compare_plain(x, y) -> int:
    return (x > y) - (x < y)
