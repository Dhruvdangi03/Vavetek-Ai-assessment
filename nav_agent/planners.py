"""Deterministic route generators.

The LLM picks a strategy and its parameters; the waypoints always come from this
code. Generators only *propose* candidates: every candidate is validated
afterwards (see tools.py), so a generator is allowed to return invalid ones.

Strategies
- direct     : the straight line from start to goal.
- detour     : go around the obstacles that block the straight line, passing on
               each side of them (+/- on the two axes across the travel direction).
- grid_astar : A* search on a 3D grid of the free space, then shortcut smoothing.
               Options: `clearance_weight` > 0 prefers routes far from obstacles;
               `avoid_existing` steers away from routes already found, which is
               how distinct alternatives are found.
"""

from __future__ import annotations

import heapq
import itertools
import math
from dataclasses import dataclass

from .config import MAX_WAYPOINTS, TOLERANCE_M
from .geometry import (distance, inflate, point_box_distance, point_path_distance,
                       sample_path, segment_box_distance)
from .scene import Box, Point, Scene
from .validation import route_min_clearance

STRATEGIES = ("direct", "detour", "grid_astar")
AXES = "xyz"


@dataclass(frozen=True)
class Candidate:
    label: str                  # human-readable, e.g. "detour +y"
    waypoints: tuple[Point, ...]


def generate_routes(strategy: str, scene: Scene, params: dict | None = None,
                    existing_routes: list[list[Point]] = ()) -> list[Candidate]:
    """Run one generator. Raises ValueError for an unknown strategy or bad parameters."""
    params = params or {}
    if strategy == "direct":
        return [Candidate("direct", (scene.start, scene.goal))]
    if strategy == "detour":
        return plan_detour(scene, margin=read_param(params, "margin", 0.3, 0.0, 5.0))
    if strategy == "grid_astar":
        avoid = existing_routes if params.get("avoid_existing", True) else []
        return plan_grid_astar(
            scene,
            resolution=read_param(params, "resolution", 0.5, 0.1, 2.0),
            clearance_weight=read_param(params, "clearance_weight", 0.0, 0.0, 20.0),
            avoid_routes=list(avoid),
            avoid_radius=read_param(params, "avoid_radius", 2.0, 0.5, 5.0),
        )
    raise ValueError(f"unknown strategy {strategy!r}; choose one of {', '.join(STRATEGIES)}")


def read_param(params: dict, name: str, default: float, low: float, high: float) -> float:
    value = params.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise ValueError(f"parameter {name!r} must be a number between {low} and {high}, got {value!r}")
    return float(value)


# ------------------------------------------------------------------ detour

def plan_detour(scene: Scene, margin: float) -> list[Candidate]:
    """Pass the blocking obstacles on every side.

    The blocking obstacles are merged into one box and grown by clearance + margin.
    Each candidate flies start -> entry corner -> exit corner -> goal, where the two
    corners sit on one face of that box (e.g. its +y face). Sides that leave the
    bounds or the altitude cap are still returned; validation rejects them.
    """
    blockers = [box for box in scene.obstacles
                if segment_box_distance(scene.start, scene.goal, box) < scene.clearance - TOLERANCE_M]
    if not blockers:
        return [Candidate("direct", (scene.start, scene.goal))]

    box = inflate(merge_boxes(blockers), scene.clearance + margin)
    travel = max(range(3), key=lambda a: abs(scene.goal[a] - scene.start[a]))
    enter_at, leave_at = box.min[travel], box.max[travel]
    if scene.goal[travel] < scene.start[travel]:
        enter_at, leave_at = leave_at, enter_at

    candidates = []
    for side_axis in (a for a in range(3) if a != travel):
        for sign, side_value in (("-", box.min[side_axis]), ("+", box.max[side_axis])):
            entry = with_coords(scene.start, {travel: enter_at, side_axis: side_value})
            exit_ = with_coords(scene.goal, {travel: leave_at, side_axis: side_value})
            label = f"detour {sign}{AXES[side_axis]} (margin {margin:g} m)"
            candidates.append(Candidate(label, (scene.start, entry, exit_, scene.goal)))
    return candidates


def merge_boxes(boxes: list[Box]) -> Box:
    return Box("+".join(b.id for b in boxes),
               tuple(min(b.min[a] for b in boxes) for a in range(3)),
               tuple(max(b.max[a] for b in boxes) for a in range(3)))


def with_coords(point: Point, changes: dict[int, float]) -> Point:
    return tuple(changes.get(a, point[a]) for a in range(3))


# -------------------------------------------------------------- grid A*

AVOID_PENALTY = 4.0        # cost multiplier added near routes we want to avoid
MIN_CLEARANCE_FOR_COST = 0.1


def plan_grid_astar(scene: Scene, resolution: float, clearance_weight: float,
                    avoid_routes: list[list[Point]], avoid_radius: float) -> list[Candidate]:
    planner = GridPlanner(scene, resolution, clearance_weight, avoid_routes, avoid_radius)
    raw_path = planner.search()
    if raw_path is None:
        return []
    path = planner.smooth(raw_path)
    if len(path) > MAX_WAYPOINTS:
        return []
    label = f"grid_astar (res {resolution:g} m, clearance_weight {clearance_weight:g}"
    label += f", avoiding {len(avoid_routes)} route(s))" if avoid_routes else ")"
    return [Candidate(label, tuple(path))]


class GridPlanner:
    """A* over grid nodes spaced `resolution` apart inside the allowed space."""

    def __init__(self, scene: Scene, resolution: float, clearance_weight: float,
                 avoid_routes: list[list[Point]], avoid_radius: float):
        self.scene = scene
        self.res = resolution
        self.clearance_weight = clearance_weight
        self.avoid_routes = avoid_routes
        self.avoid_radius = avoid_radius
        self.origin = scene.bounds.min
        top = (scene.bounds.max[0], scene.bounds.max[1], min(scene.bounds.max[2], scene.max_altitude))
        self.counts = [math.floor((top[a] - self.origin[a]) / resolution + 1e-9) + 1 for a in range(3)]
        self._distance_cache: dict[Point, tuple[float, ...]] = {}
        self._avoid_cache: dict[Point, float] = {}

    # --- node helpers
    def point(self, node: tuple[int, int, int]) -> Point:
        return tuple(self.origin[a] + node[a] * self.res for a in range(3))

    def in_grid(self, node) -> bool:
        return all(0 <= node[a] < self.counts[a] for a in range(3))

    def obstacle_distances(self, p: Point) -> tuple[float, ...]:
        """Distance from p to each obstacle (cached: grid points are visited many times)."""
        if p not in self._distance_cache:
            self._distance_cache[p] = tuple(point_box_distance(p, box) for box in self.scene.obstacles)
        return self._distance_cache[p]

    def clearance(self, p: Point) -> float:
        return min(self.obstacle_distances(p), default=math.inf)

    def is_free(self, p: Point) -> bool:
        return self.clearance(p) >= self.scene.clearance - TOLERANCE_M

    def distance_to_avoided(self, p: Point) -> float:
        if not self.avoid_routes:
            return math.inf
        if p not in self._avoid_cache:
            self._avoid_cache[p] = min(point_path_distance(p, r) for r in self.avoid_routes)
        return self._avoid_cache[p]

    def segment_is_clear(self, a: Point, b: Point, required: float) -> bool:
        """Is every point of segment a-b at least `required` from every obstacle?

        Distance to a box changes at most 1 m per metre moved, so no point of the
        segment can be closer than (d(a) + d(b) - length) / 2. When that bound is
        already enough we skip the exact (slower) search.
        """
        length = distance(a, b)
        a_dists, b_dists = self.obstacle_distances(a), self.obstacle_distances(b)
        for box, da, db in zip(self.scene.obstacles, a_dists, b_dists):
            if (da + db - length) / 2 >= required - TOLERANCE_M:
                continue
            if segment_box_distance(a, b, box) < required - TOLERANCE_M:
                return False
        return True

    def step_cost(self, a: Point, b: Point) -> float:
        cost = distance(a, b)
        if self.clearance_weight:
            cost *= 1 + self.clearance_weight / max(self.clearance(b), MIN_CLEARANCE_FOR_COST)
        if self.distance_to_avoided(b) < self.avoid_radius:
            cost *= 1 + AVOID_PENALTY
        return cost

    # --- search
    def attach_nodes(self, p: Point) -> list[tuple[int, int, int]]:
        """Free grid nodes next to an off-grid point (start or goal) reachable in a straight line."""
        base = [math.floor((p[a] - self.origin[a]) / self.res + 1e-9) for a in range(3)]
        nodes = []
        for offset in itertools.product((-1, 0, 1, 2), repeat=3):
            node = tuple(base[a] + offset[a] for a in range(3))
            if not self.in_grid(node):
                continue
            q = self.point(node)
            if distance(p, q) <= 2 * self.res and self.is_free(q) \
                    and self.segment_is_clear(p, q, self.scene.clearance):
                nodes.append(node)
        return nodes

    def search(self) -> list[Point] | None:
        start, goal = self.scene.start, self.scene.goal
        goal_nodes = set(self.attach_nodes(goal))
        if not goal_nodes:
            return None
        tie = itertools.count()
        best_cost: dict = {"START": 0.0}
        came_from: dict = {}
        frontier = [(distance(start, goal), next(tie), "START")]
        steps = list(itertools.product((-1, 0, 1), repeat=3))
        steps.remove((0, 0, 0))

        while frontier:
            _, _, node = heapq.heappop(frontier)
            if node == "GOAL":
                return self.rebuild(came_from)
            here = start if node == "START" else self.point(node)

            if node == "START":
                moves = [(n, self.point(n)) for n in self.attach_nodes(start)]
            else:
                moves = []
                for step in steps:
                    nxt = (node[0] + step[0], node[1] + step[1], node[2] + step[2])
                    if self.in_grid(nxt):
                        q = self.point(nxt)
                        if self.is_free(q) and self.segment_is_clear(here, q, self.scene.clearance):
                            moves.append((nxt, q))
                if node in goal_nodes:
                    moves.append(("GOAL", goal))

            for nxt, q in moves:
                cost = best_cost[node] + self.step_cost(here, q)
                if cost < best_cost.get(nxt, math.inf):
                    best_cost[nxt] = cost
                    came_from[nxt] = node
                    heapq.heappush(frontier, (cost + distance(q, goal), next(tie), nxt))
        return None

    def rebuild(self, came_from: dict) -> list[Point]:
        path, node = [self.scene.goal], came_from["GOAL"]
        while node != "START":
            path.append(self.point(node))
            node = came_from[node]
        path.append(self.scene.start)
        path.reverse()
        return [p for i, p in enumerate(path) if i == 0 or p != path[i - 1]]

    # --- smoothing
    def smooth(self, path: list[Point]) -> list[Point]:
        """Replace runs of grid steps by straight shortcuts.

        A shortcut is taken only if it keeps the route's minimum clearance (so a
        high-clearance route stays high-clearance) and does not move closer to
        the routes we are avoiding (so an alternative stays distinct).
        """
        keep_clearance = max(self.scene.clearance, route_min_clearance(path, self.scene))
        smoothed, i = [path[0]], 0
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1 and not self.shortcut_ok(path[i], path[j], keep_clearance):
                j -= 1
            smoothed.append(path[j])
            i = j
        return smoothed

    def shortcut_ok(self, a: Point, b: Point, keep_clearance: float) -> bool:
        if not self.segment_is_clear(a, b, keep_clearance):
            return False
        if not self.avoid_routes:
            return True
        floor = min(self.distance_to_avoided(a), self.distance_to_avoided(b), self.avoid_radius)
        return all(self.distance_to_avoided(p) >= floor - TOLERANCE_M
                   for p in sample_path([a, b], self.res))
