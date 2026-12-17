"""Offline stand-in for an LLM (LLM_PROVIDER=stub).

It speaks the same tool-calling protocol as a real model, so the agent loop
cannot tell the difference. Its "reasoning" is a short fixed policy:

1. turn the request into constraint changes with a few regular expressions,
2. check feasibility,
3. try strategies from a list until 3 distinct valid routes exist
   (or the attempts run out),
4. rank, then finish.

Tests use it so that everything runs without network access.
"""

from __future__ import annotations

import json
import re

from .llm import LLMError, LLMReply, ToolCall

FIRST_LINE = re.compile(r"^Request: (.*)$", re.MULTILINE)

# (strategy, params) tried in this order
SHORTEST_PLAN = [
    ("direct", {}),
    ("detour", {}),
    ("grid_astar", {"avoid_existing": False}),
    ("grid_astar", {}),
    ("grid_astar", {"resolution": 0.25}),
    ("detour", {"margin": 1.0}),
    ("grid_astar", {"clearance_weight": 2}),
]
CLEARANCE_PLAN = [
    ("grid_astar", {"clearance_weight": 3, "avoid_existing": False}),
    ("detour", {"margin": 1.0}),
    ("grid_astar", {"clearance_weight": 1}),
    ("detour", {}),
    ("grid_astar", {}),
    ("grid_astar", {"resolution": 0.25}),
]


def parse_request(text: str) -> dict:
    """Very small rule-based reader for requests like the ones in the brief."""
    t = text.lower()
    number = r"(\d+(?:\.\d+)?)"
    changes: dict = {}
    if re.search(r"(greatest|largest|most|maximum|max|safest|biggest)\s+clearance|safest", t):
        changes["preference"] = "clearance"
    elif "shortest" in t:
        changes["preference"] = "shortest"
    if m := re.search(r"case\s*([a-z0-9]+)\s+obstacles|obstacles\s+(?:from|of)\s+case\s*([a-z0-9]+)", t):
        changes["obstacles_from_case"] = (m.group(1) or m.group(2)).upper()
    if m := re.search(r"altitude[^0-9]{0,25}" + number, t):
        changes["max_altitude"] = float(m.group(1))
    if m := re.search(r"distance[^0-9]{0,25}" + number, t):
        changes["max_distance"] = float(m.group(1))
    if m := re.search(r"clearance[^0-9]{0,15}" + number + r"\s*m", t):
        changes["clearance"] = float(m.group(1))
    return changes


class StubLLM:
    name = "stub"

    def __init__(self, fail_first_calls: int = 0):
        self.fail_first_calls = fail_first_calls   # simulate an unreliable LLM in tests
        self.calls = 0

    def chat(self, messages: list[dict], tools: list[dict]) -> LLMReply:
        self.calls += 1
        if self.calls <= self.fail_first_calls:
            raise LLMError("simulated LLM outage", retry_after_s=0)
        history = tool_history(messages)
        name, args = self.next_step(messages, history)
        return LLMReply(text="", tool_calls=[ToolCall(f"call_{self.calls}", name, json.dumps(args))])

    def next_step(self, messages: list[dict], history: list[tuple[str, dict]]) -> tuple[str, dict]:
        done = [name for name, _ in history]
        request = FIRST_LINE.search(messages[1]["content"]).group(1)
        changes = parse_request(request)

        if "update_constraints" not in done and changes:
            return "update_constraints", changes
        if "check_feasibility" not in done:
            return "check_feasibility", {}
        feasibility = last_result(history, "check_feasibility")
        if feasibility.get("infeasible"):
            return "finish", {"summary": "Infeasibility was proven before any search: " + feasibility["code"]}

        generated = [result for name, result in history if name == "generate_routes"]
        preference = (last_result(history, "update_constraints").get("constraints", {}).get("preference")
                      or changes.get("preference") or "shortest")
        plan = CLEARANCE_PLAN if preference == "clearance" else SHORTEST_PLAN
        latest = generated[-1] if generated else {}
        enough = latest.get("distinct_valid_routes", 0) >= 3 and len(generated) >= min(3, len(plan))
        out_of_budget = latest.get("attempts_left", 1) == 0 or len(generated) >= len(plan)

        if not (enough or out_of_budget):
            strategy, params = plan[len(generated)]
            return "generate_routes", {"strategy": strategy, "params": params}
        if "rank_routes" not in done:
            return "rank_routes", {}
        return "finish", {"summary": f"Stub policy tried {len(generated)} generator call(s) "
                                     f"({'enough distinct routes' if enough else 'search budget used up'})."}


def tool_history(messages: list[dict]) -> list[tuple[str, dict]]:
    """(tool name, parsed result) for every tool call answered so far."""
    names = {}
    for message in messages:
        for call in message.get("tool_calls") or []:
            names[call["id"]] = call["function"]["name"]
    history = []
    for message in messages:
        if message["role"] == "tool":
            try:
                result = json.loads(message["content"])
            except json.JSONDecodeError:
                result = {}
            history.append((names.get(message["tool_call_id"], "?"), result))
    return history


def last_result(history: list[tuple[str, dict]], tool: str) -> dict:
    return next((result for name, result in reversed(history) if name == tool), {})
