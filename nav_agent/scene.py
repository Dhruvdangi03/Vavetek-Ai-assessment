"""Scene model: the 3D world and the constraints for one request.

A scene file (see datasets/) has the fields
id, bounds, start, goal, max_altitude, max_distance, clearance, obstacles, preference.
`parse_scene` checks every field and raises `MalformedInput` with a clear message.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

from .config import PREFERENCES

Point = tuple[float, float, float]


class MalformedInput(ValueError):
    """The scene or request cannot be used as given."""


@dataclass(frozen=True)
class Box:
    """Axis-aligned box given by its min and max corners (used for obstacles and bounds)."""

    id: str
    min: Point
    max: Point


@dataclass(frozen=True)
class Scene:
    id: str
    bounds: Box
    start: Point
    goal: Point
    max_altitude: float
    max_distance: float
    clearance: float
    obstacles: tuple[Box, ...] = field(default_factory=tuple)
    preference: str = "shortest"

    def with_changes(self, **changes) -> "Scene":
        """Return a copy with some fields replaced (the original is never modified)."""
        return replace(self, **changes)

    def to_dict(self) -> dict:
        """The scene in the same JSON shape as the files in datasets/."""
        return {
            "id": self.id,
            "bounds": {"min": list(self.bounds.min), "max": list(self.bounds.max)},
            "start": list(self.start),
            "goal": list(self.goal),
            "max_altitude": self.max_altitude,
            "max_distance": self.max_distance,
            "clearance": self.clearance,
            "obstacles": [obstacle_to_dict(o) for o in self.obstacles],
            "preference": self.preference,
        }


def obstacle_to_dict(box: Box) -> dict:
    return {"id": box.id, "min": list(box.min), "max": list(box.max)}


# ---------------------------------------------------------------- parsing

def load_scene(path: str | Path) -> Scene:
    """Read and check a scene JSON file."""
    path = Path(path)
    if not path.is_file():
        raise MalformedInput(f"scene file not found: {path}")
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise MalformedInput(f"scene file is not valid JSON: {exc}") from exc
    return parse_scene(data)


def parse_scene(data: object) -> Scene:
    if not isinstance(data, dict):
        raise MalformedInput("scene must be a JSON object")
    required = ["id", "bounds", "start", "goal", "max_altitude",
                "max_distance", "clearance", "obstacles"]
    missing = [name for name in required if name not in data]
    if missing:
        raise MalformedInput(f"scene is missing field(s): {', '.join(missing)}")

    scene_id = data["id"]
    if not isinstance(scene_id, str) or not scene_id:
        raise MalformedInput("'id' must be a non-empty string")

    bounds = parse_box(data["bounds"], "bounds", box_id="bounds")
    preference = data.get("preference") or "shortest"
    if preference not in PREFERENCES:
        raise MalformedInput(f"'preference' must be one of {PREFERENCES}, got {preference!r}")

    if not isinstance(data["obstacles"], list):
        raise MalformedInput("'obstacles' must be a list")
    obstacles = tuple(parse_obstacle(o, i) for i, o in enumerate(data["obstacles"]))
    ids = [o.id for o in obstacles]
    if len(ids) != len(set(ids)):
        raise MalformedInput("obstacle ids must be unique")

    scene = Scene(
        id=scene_id,
        bounds=bounds,
        start=parse_point(data["start"], "start"),
        goal=parse_point(data["goal"], "goal"),
        max_altitude=parse_number(data["max_altitude"], "max_altitude"),
        max_distance=parse_number(data["max_distance"], "max_distance"),
        clearance=parse_number(data["clearance"], "clearance"),
        obstacles=obstacles,
        preference=preference,
    )
    check_limits(scene)
    return scene


def check_limits(scene: Scene) -> None:
    """Value checks shared by scene files and constraint changes."""
    if scene.max_distance <= 0:
        raise MalformedInput("'max_distance' must be greater than 0")
    if scene.clearance < 0:
        raise MalformedInput("'clearance' must not be negative")


def parse_obstacle(data: object, index: int) -> Box:
    if not isinstance(data, dict):
        raise MalformedInput(f"obstacle #{index} must be an object")
    obstacle_id = data.get("id", f"obstacle_{index}")
    if not isinstance(obstacle_id, str) or not obstacle_id:
        raise MalformedInput(f"obstacle #{index} 'id' must be a non-empty string")
    return parse_box(data, f"obstacle {obstacle_id!r}", box_id=obstacle_id)


def parse_box(data: object, name: str, box_id: str) -> Box:
    if not isinstance(data, dict) or "min" not in data or "max" not in data:
        raise MalformedInput(f"{name} must be an object with 'min' and 'max'")
    low = parse_point(data["min"], f"{name}.min")
    high = parse_point(data["max"], f"{name}.max")
    if any(lo > hi for lo, hi in zip(low, high)):
        raise MalformedInput(f"{name}: every 'min' value must be <= the 'max' value")
    return Box(id=box_id, min=low, max=high)


def parse_point(value: object, name: str) -> Point:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise MalformedInput(f"'{name}' must be a list of 3 numbers")
    x, y, z = (parse_number(v, name) for v in value)
    return (x, y, z)


def parse_number(value: object, name: str) -> float:
    # bool is a subclass of int in Python, so reject it explicitly
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MalformedInput(f"'{name}' must be a number, got {value!r}")
    if value != value or value in (float("inf"), float("-inf")):
        raise MalformedInput(f"'{name}' must be a finite number")
    return float(value)
