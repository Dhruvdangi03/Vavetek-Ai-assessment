"""Small 3D geometry helpers. Points are (x, y, z) tuples in metres."""

from __future__ import annotations

import math

from .scene import Box, Point


def distance(a: Point, b: Point) -> float:
    return math.dist(a, b)


def lerp(a: Point, b: Point, t: float) -> Point:
    """The point at fraction t (0..1) of the way from a to b."""
    return (a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t)


def path_length(waypoints: list[Point]) -> float:
    return sum(distance(a, b) for a, b in zip(waypoints, waypoints[1:]))


def point_box_distance(p: Point, box: Box) -> float:
    """Euclidean distance from a point to a solid box (0 if the point is inside)."""
    gaps = [max(lo - v, 0.0, v - hi) for v, lo, hi in zip(p, box.min, box.max)]
    return math.sqrt(sum(g * g for g in gaps))


def segment_box_distance(a: Point, b: Point, box: Box) -> float:
    """Smallest distance from any point of segment a-b to the box.

    The distance from a point to a convex set is a convex function of the point,
    so along a segment it is convex in t and a golden-section search finds the
    exact minimum (far below the 1e-6 m tolerance after 100 steps).
    """
    def dist_at(t: float) -> float:
        return point_box_distance(lerp(a, b, t), box)

    inv_phi = (math.sqrt(5) - 1) / 2
    lo, hi = 0.0, 1.0
    x1, x2 = hi - inv_phi * (hi - lo), lo + inv_phi * (hi - lo)
    f1, f2 = dist_at(x1), dist_at(x2)
    for _ in range(100):
        if f1 <= f2:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - inv_phi * (hi - lo)
            f1 = dist_at(x1)
        else:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + inv_phi * (hi - lo)
            f2 = dist_at(x2)
    return min(f1, f2, dist_at(0.0), dist_at(1.0))


def point_segment_distance(p: Point, a: Point, b: Point) -> float:
    ab = [bb - aa for aa, bb in zip(a, b)]
    length_sq = sum(c * c for c in ab)
    if length_sq == 0:
        return distance(p, a)
    t = sum((pp - aa) * c for pp, aa, c in zip(p, a, ab)) / length_sq
    return distance(p, lerp(a, b, min(1.0, max(0.0, t))))


def point_path_distance(p: Point, waypoints: list[Point]) -> float:
    return min(point_segment_distance(p, a, b) for a, b in zip(waypoints, waypoints[1:]))


def sample_path(waypoints: list[Point], step: float) -> list[Point]:
    """Points along the path every `step` metres (every waypoint is included too)."""
    samples = [waypoints[0]]
    for a, b in zip(waypoints, waypoints[1:]):
        n = max(1, math.ceil(distance(a, b) / step))
        samples.extend(lerp(a, b, i / n) for i in range(1, n + 1))
    return samples


def inflate(box: Box, margin: float) -> Box:
    """The box grown by `margin` on every side (a box, not the exact rounded shape)."""
    return Box(box.id,
               tuple(v - margin for v in box.min),
               tuple(v + margin for v in box.max))
