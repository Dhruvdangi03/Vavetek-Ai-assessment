"""Apply constraint changes (from the user's request) to a scene.

Every field that is not mentioned keeps its current value, which is how a
session can say "Use case B obstacles and limit altitude to 4 m." and keep
start, goal, distance limit and clearance from the earlier request.
"""

from __future__ import annotations

import re
from pathlib import Path

from .config import PREFERENCES
from .scene import Box, MalformedInput, Scene, check_limits, load_scene, parse_obstacle, parse_point

CHANGE_FIELDS = ("preference", "max_altitude", "max_distance", "clearance", "start", "goal",
                 "obstacles_from_case", "add_obstacles", "remove_obstacle_ids")


def apply_changes(scene: Scene, changes: dict, scene_dir: Path) -> tuple[Scene, list[str]]:
    """Return the changed scene and one human-readable note per change.

    Raises MalformedInput when a change cannot be applied.
    """
    unknown = set(changes) - set(CHANGE_FIELDS)
    if unknown:
        raise MalformedInput(f"unknown constraint field(s): {', '.join(sorted(unknown))}")

    notes: list[str] = []
    updated = scene

    if changes.get("preference") is not None:
        if changes["preference"] not in PREFERENCES:
            raise MalformedInput(f"preference must be one of {PREFERENCES}")
        updated = updated.with_changes(preference=changes["preference"])
        notes.append(f"preference -> {changes['preference']}")

    for name in ("max_altitude", "max_distance", "clearance"):
        if changes.get(name) is not None:
            value = changes[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise MalformedInput(f"{name} must be a number, got {value!r}")
            updated = updated.with_changes(**{name: float(value)})
            notes.append(f"{name} -> {float(value):g} m")

    for name in ("start", "goal"):
        if changes.get(name) is not None:
            updated = updated.with_changes(**{name: parse_point(changes[name], name)})
            notes.append(f"{name} -> {list(getattr(updated, name))}")

    if changes.get("obstacles_from_case"):
        other = load_scene(case_file(changes["obstacles_from_case"], scene_dir))
        updated = updated.with_changes(obstacles=other.obstacles)
        notes.append(f"obstacles -> those of case {other.id} ({', '.join(o.id for o in other.obstacles)})")

    if changes.get("remove_obstacle_ids"):
        remove = set(changes["remove_obstacle_ids"])
        updated = updated.with_changes(obstacles=tuple(o for o in updated.obstacles if o.id not in remove))
        notes.append(f"removed obstacles {sorted(remove)}")

    if changes.get("add_obstacles"):
        added = [parse_obstacle(o, i) for i, o in enumerate(changes["add_obstacles"])]
        updated = updated.with_changes(obstacles=merge_obstacles(updated.obstacles, added))
        notes.append(f"added obstacles {[o.id for o in added]}")

    check_limits(updated)
    return updated, notes


def merge_obstacles(current: tuple[Box, ...], added: list[Box]) -> tuple[Box, ...]:
    """Add obstacles; one with an existing id replaces the old one."""
    added_ids = {o.id for o in added}
    return tuple(o for o in current if o.id not in added_ids) + tuple(added)


def case_file(name: str, scene_dir: Path) -> Path:
    """'B', 'case B', 'case_b' or 'case_b.json' -> <scene_dir>/case_b.json."""
    match = re.fullmatch(r"(?:case[\s_-]*)?([a-z0-9]+)(?:\.json)?", str(name).strip().lower())
    if not match:
        raise MalformedInput(f"cannot understand case name {name!r}")
    path = Path(scene_dir) / f"case_{match.group(1)}.json"
    if not path.is_file():
        raise MalformedInput(f"case {name!r} not found (looked for {path})")
    return path
