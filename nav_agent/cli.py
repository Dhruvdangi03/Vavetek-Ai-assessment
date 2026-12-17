"""Command line entry point (brief section 6).

python run.py --scene datasets/case_a.json --request "..." --out result.json [--session session.json]

A result file is always written and the exit code is 0 when it was written,
also for infeasible and error results.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

from .agent import AgentFailure, run_agent
from .event_log import EventLog, default_log_path
from .llm import LLM, STUB_DEFAULT_NOTICE, ConfigError, make_llm, settings_from_env
from .result import build_result, error_result, write_result
from .scene import MalformedInput, load_scene, parse_scene
from .task_state import TaskState, carry_over_routes, load_session, save_session
from .tools import FaultInjector


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Autonomous 3D navigation agent")
    parser.add_argument("--scene", required=True, help="scene JSON file (see datasets/)")
    parser.add_argument("--request", required=True, help="natural-language request")
    parser.add_argument("--out", required=True, help="where to write result.json")
    parser.add_argument("--session", help="session file that keeps constraints between calls")
    parser.add_argument("--log", help="event log file (default: logs/run_<time>.jsonl)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, llm: LLM | None = None,
         fault_injector: FaultInjector | None = None) -> int:
    """`llm` and `fault_injector` let tests run offline and simulate failures."""
    args = parse_args(argv)
    load_dotenv()
    log = EventLog(args.log or default_log_path())
    log.write("request", request=args.request, scene=args.scene, session=args.session)
    try:
        result = handle_request(args, log, llm, fault_injector)
    except Exception as exc:          # last resort: still write a result file
        log.write("crash", error=repr(exc))
        result = error_result(args.request, "OTHER", f"unexpected error: {exc!r}")
    write_result(args.out, result)
    log.write("result", status=result["status"], out=args.out, attempts=result["attempts"],
              recommended=result["recommended_route_id"])
    print(f"{result['status']}: {result['explanation']}")
    print(f"result -> {args.out}   log -> {log.path}")
    return 0


def handle_request(args: argparse.Namespace, log: EventLog, llm: LLM | None,
                   fault_injector: FaultInjector | None) -> dict:
    scene_path = Path(args.scene)
    session_path = Path(args.session) if args.session else None

    # 1. Load the constraints: from the session if there is one, else from the scene file.
    try:
        if not args.request.strip():
            raise MalformedInput("the request is empty")
        session = load_session(session_path) if session_path else None
        scene = parse_scene(session["scene"]) if session else load_scene(scene_path)
    except MalformedInput as exc:
        log.write("decision", summary=f"malformed input: {exc}")
        return error_result(args.request, "MALFORMED_INPUT", str(exc))

    state = TaskState(scene, scene_path.parent, args.request)
    if session:
        carried = carry_over_routes(state, session)
        log.write("decision", summary=f"session loaded; {carried} earlier route(s) still valid")

    # 2. Let the LLM drive the tools.
    try:
        if llm is None:
            settings = settings_from_env()
            if settings.defaulted:
                print(STUB_DEFAULT_NOTICE, file=sys.stderr)
                log.write("decision", summary=STUB_DEFAULT_NOTICE)
            llm = make_llm(settings)
        log.write("decision", summary=f"using LLM {llm.name}")
        run_agent(state, llm, log, fault_injector)
    except ConfigError as exc:
        return error_result(args.request, "LLM_FAILURE", f"LLM configuration: {exc}", scene)
    except AgentFailure as exc:
        log.write("decision", summary=f"stopping with error {exc.code}: {exc}")
        return error_result(args.request, exc.code, str(exc), state.scene, state.attempts)

    # 3. Decide the outcome from validated facts, and remember the constraints.
    result = build_result(state)
    if session_path:
        save_session(session_path, state)
    log.write("decision", summary=f"status {result['status']}; recommended {result['recommended_route_id']}")
    return result


if __name__ == "__main__":
    sys.exit(main())
