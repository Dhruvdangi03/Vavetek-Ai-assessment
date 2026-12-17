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
    """Exact smallest distance from any point of segment a-b to the box.

    Walk along the segment with p(t) = a + t*(b - a), t in [0, 1]. Split [0, 1]
    at every t where a coordinate crosses a face plane of the box. Inside each
    piece, every axis is either "below the box", "inside its range" or "above
    the box", so the squared distance is a plain quadratic in t. Its minimum is
    at the vertex (clamped to the piece) or at a piece end; we try all of them.
    """
    direction = [bb - aa for aa, bb in zip(a, b)]
    cuts = {0.0, 1.0}
    for axis in range(3):
        if direction[axis] != 0:
            for face in (box.min[axis], box.max[axis]):
                t = (face - a[axis]) / direction[axis]
                if 0.0 < t < 1.0:
                    cuts.add(t)
    cuts = sorted(cuts)

    best = math.inf
    for t0, t1 in zip(cuts, cuts[1:]):
        best = min(best, point_box_distance(lerp(a, b, t0), box))
        t_vertex = quadratic_vertex(a, direction, box, (t0 + t1) / 2)
        if t0 < t_vertex < t1:
            best = min(best, point_box_distance(lerp(a, b, t_vertex), box))
    return min(best, point_box_distance(b, box))


def quadratic_vertex(a: Point, direction: list[float], box: Box, t_mid: float) -> float:
    """Where the squared distance (a quadratic on the piece containing t_mid) is lowest.

    On an axis outside the box the gap is (a + t*d - face), so the squared
    distance is sum((c + t*d)^2) = A t^2 + B t + C with A = sum(d^2), B = 2 sum(c*d).
    """
    quad, lin = 0.0, 0.0
    for axis in range(3):
        value = a[axis] + direction[axis] * t_mid
        if value < box.min[axis]:
            face = box.min[axis]
        elif value > box.max[axis]:
            face = box.max[axis]
        else:
            continue                       # inside the box range: no gap on this axis
        c = a[axis] - face
        quad += direction[axis] ** 2
        lin += 2 * c * direction[axis]
    return -lin / (2 * quad) if quad > 0 else -1.0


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
