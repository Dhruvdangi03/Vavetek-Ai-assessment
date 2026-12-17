"""Check that a constraint change proposed by the LLM is stated in the user's request.

The LLM interprets the request; this module checks that the interpretation is
grounded in the request text. Without it, a model that is told "infeasible"
can simply remove the wall (this happened with a real model during testing).

A change is accepted only when:
- its topic word appears in the request (e.g. "altitude" for max_altitude), and
- every number, obstacle id and case name it uses appears in the request too.
"""

from __future__ import annotations

import re


class UngroundedChange(ValueError):
    """The LLM proposed a change the user did not ask for."""


PREFERENCE_WORDS = {"shortest": r"short", "clearance": r"clearance|safe|far from|away from"}
TOPIC_WORDS = {
    "preference": r".",            # checked per value with PREFERENCE_WORDS
    "max_altitude": r"altitude|height|high|ceiling|below|above",
    "max_distance": r"distance|length|long|range|travel",
    "clearance": r"clearance|margin|away|gap|keep",
    "start": r"start|from|origin|takeoff|take off",
    "goal": r"goal|destination|target|land|to\b",
    "obstacles_from_case": r"case|scene",
    "add_obstacles": r"obstacle|box|block|wall|add",
    "remove_obstacle_ids": r"remove|without|ignore|delete|drop|no\b",
}


def check_grounded(changes: dict, request: str) -> None:
    """Raise UngroundedChange naming every change the request does not support."""
    text = request.lower()
    numbers = {float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", text)}
    problems = []

    for field, value in changes.items():
        if value is None or field not in TOPIC_WORDS:
            continue
        topic = PREFERENCE_WORDS.get(value, r"$^") if field == "preference" else TOPIC_WORDS[field]
        if not re.search(topic, text):
            problems.append(f"{field} (the request does not mention it)")
            continue
        missing = [str(v) for v in values_to_find(field, value) if not mentioned(v, text, numbers)]
        if missing:
            problems.append(f"{field} (the request does not contain {', '.join(missing)})")

    if problems:
        raise UngroundedChange(
            "Refused: these changes are not stated in the user's request: " + "; ".join(problems)
            + f". Request: {request!r}. Only apply changes the user asked for; never relax "
              "constraints or move obstacles to make the task easier.")


def values_to_find(field: str, value) -> list:
    """The concrete values that must appear in the request for this change."""
    if field in ("max_altitude", "max_distance", "clearance"):
        return [value]
    if field in ("start", "goal"):
        return list(value) if isinstance(value, (list, tuple)) else [value]
    if field == "obstacles_from_case":
        return [re.sub(r"^case[\s_-]*|\.json$", "", str(value).strip().lower())]
    if field == "remove_obstacle_ids":
        return list(value)
    if field == "add_obstacles":
        return [v for box in value if isinstance(box, dict)
                for corner in ("min", "max") for v in box.get(corner, [])]
    return []                       # preference: the topic word is enough


def mentioned(value, text: str, numbers: set[float]) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return float(value) in numbers
    return re.search(rf"\b{re.escape(str(value).lower())}\b", text) is not None
