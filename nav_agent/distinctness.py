"""Route distinctness (brief section 4, "Distinct").

Two routes are distinct if some point of one is at least 1.5 m away from every
point of the other, checked in both directions on points sampled every 0.02 m.
We demand DISTINCT_M + DISTINCT_SAFETY_M so the routes are clearly distinct.
"""

from __future__ import annotations

from .config import DISTINCT_M, DISTINCT_SAFETY_M, DISTINCT_SAMPLE_STEP_M
from .geometry import point_path_distance, sample_path
from .scene import Point

REQUIRED_SEPARATION_M = DISTINCT_M + DISTINCT_SAFETY_M


def are_distinct(route_a: list[Point], route_b: list[Point],
                 threshold: float = REQUIRED_SEPARATION_M) -> bool:
    return (has_far_point(route_a, route_b, threshold)
            and has_far_point(route_b, route_a, threshold))


def has_far_point(route: list[Point], other: list[Point], threshold: float) -> bool:
    """True if some sampled point of `route` is >= threshold from all of `other`."""
    return any(point_path_distance(p, other) >= threshold
               for p in sample_path(route, DISTINCT_SAMPLE_STEP_M))
