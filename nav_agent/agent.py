"""The agent loop: the LLM chooses tools until it calls `finish`.

    request -> [LLM picks a tool -> tool runs -> result back to LLM] * N -> finish

The loop itself makes no planning decisions. It only:
- retries a failed LLM call (at most MAX_LLM_RETRIES times),
- nudges the model if it answers with text instead of a tool call,
- stops after MAX_TURNS turns so a confused model cannot loop forever.
"""

from __future__ import annotations

import json
import time

from .config import LLM_RETRY_BASE_DELAY_S, LLM_RETRY_MAX_DELAY_S, MAX_ATTEMPTS, MAX_LLM_RETRIES
from .event_log import EventLog
from .llm import LLM, LLMError, LLMReply
from .ranking import select_distinct
from .task_state import TaskState
from .tools import TOOL_SPECS, FaultInjector, ToolBox, ToolFailed

MAX_TURNS = 30
MAX_TEXT_NUDGES = 2

SYSTEM_PROMPT = f"""You are the planning agent for a point-sized drone in a 3D box world (units: metres).
You never write waypoints or compute numbers yourself: deterministic tools do that. Your job is to
choose which tool to call next, with which arguments, until the task is done.

How to work:
1. If the request changes any constraint (preference, altitude cap, distance limit, clearance,
   obstacles, start or goal), call update_constraints with ONLY the changed fields.
   NEVER change a constraint the user did not ask for: do not remove or add obstacles, and do not
   relax limits to make the task feasible. The tool refuses changes not stated in the request.
   "shortest" -> preference "shortest"; "greatest/most/maximum clearance" or "safest" -> preference "clearance".
   "Use case B obstacles" -> obstacles_from_case "B".
2. Call check_feasibility. If it proves infeasibility, that IS the answer: call finish straight away.
3. Call generate_routes until distinct_valid_routes is at least 3, changing the strategy or
   parameters whenever a call adds no new distinct route. Good order: direct, detour,
   grid_astar (avoid_existing false for the best shortest route), then grid_astar with
   avoid_existing true (default) to find alternatives, a finer resolution (0.25) or another
   detour margin if that fails. For the clearance preference, use grid_astar with
   clearance_weight 2-5 and detour with a larger margin (1-2 m).
   Routes carried over from an earlier request still need at least one new search aimed at the
   current preference.
   You have {MAX_ATTEMPTS} attempts in total; each generate_routes call uses one.
4. Call rank_routes, then finish with a short summary quoting the metrics rank_routes returned.
Always respond with a tool call."""


class AgentFailure(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def run_agent(state: TaskState, llm: LLM, log: EventLog,
              fault_injector: FaultInjector | None = None, max_turns: int = MAX_TURNS) -> ToolBox:
    """Let the LLM drive the tools. Raises AgentFailure for unrecovered LLM/tool failures."""
    tools = ToolBox(state, log, fault_injector)
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": opening_message(state)}]
    text_nudges = 0

    for turn in range(1, max_turns + 1):
        reply = ask_llm(llm, messages, log, turn)

        if not reply.tool_calls:
            messages.append({"role": "assistant", "content": reply.text or ""})
            if text_nudges == MAX_TEXT_NUDGES:
                log.write("decision", summary="model stopped calling tools; finalising with what we have")
                break
            text_nudges += 1
            messages.append({"role": "user", "content": "Reply with a tool call, not text. If you are "
                             "done, call the finish tool with your summary as its argument."})
            continue

        messages.append({"role": "assistant", "content": reply.text or None, "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
            for c in reply.tool_calls]})
        for call in reply.tool_calls:
            try:
                result = tools.call(call.name, call.arguments)
            except ToolFailed as exc:
                raise AgentFailure("TOOL_FAILURE", str(exc)) from exc
            messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})
        if tools.finished:
            break
    else:
        log.write("decision", summary=f"turn limit ({max_turns}) reached; finalising with what we have")

    if tools.unresolved_input_error:
        raise AgentFailure("MALFORMED_INPUT", f"the request could not be applied: {tools.unresolved_input_error}")
    return tools


def ask_llm(llm: LLM, messages: list[dict], log: EventLog, turn: int) -> LLMReply:
    """One LLM call with bounded retries and a growing wait between them (rate limits)."""
    for attempt in range(1 + MAX_LLM_RETRIES):
        try:
            reply = llm.chat(messages, TOOL_SPECS)
            log.write("llm_call", turn=turn, llm=llm.name, text=reply.text[:300],
                      tool_calls=[{"name": c.name, "arguments": c.arguments} for c in reply.tool_calls])
            return reply
        except LLMError as exc:
            if attempt == MAX_LLM_RETRIES:
                log.write("llm_failed", turn=turn, error=str(exc), retries=MAX_LLM_RETRIES)
                raise AgentFailure("LLM_FAILURE", f"LLM failed after {MAX_LLM_RETRIES} retries: {exc}") from exc
            wait_s = retry_delay(exc, attempt)
            log.write("retry", what="llm_call", turn=turn, retry=attempt + 1, wait_s=wait_s, error=str(exc))
            time.sleep(wait_s)
    raise AssertionError("unreachable")


def retry_delay(exc: LLMError, attempt: int) -> float:
    """Wait what the server asked for, else 2, 4, 8 s; never more than the cap."""
    wanted = exc.retry_after_s if exc.retry_after_s is not None else LLM_RETRY_BASE_DELAY_S * 2 ** attempt
    return min(wanted, LLM_RETRY_MAX_DELAY_S)


def opening_message(state: TaskState) -> str:
    scene = state.scene.to_dict()
    carried = len(state.valid_routes)
    distinct = len(select_distinct(state.valid_routes, state.scene.preference))
    return "\n".join([
        f"Request: {state.request}",
        f"Current constraints: {json.dumps(scene)}",
        f"Valid routes carried over from the previous request: {carried} ({distinct} distinct). "
        "They are re-checked automatically if you change the constraints.",
        f"Planning attempts available: {MAX_ATTEMPTS}.",
    ])
