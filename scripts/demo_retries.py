"""Writes logs/sample/run_retries_demo.jsonl: a case A run in which the LLM fails once
and the route generator fails twice, to show bounded retries in the log.

    python scripts/demo_retries.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nav_agent.cli import main          # noqa: E402
from nav_agent.stub_llm import StubLLM  # noqa: E402


class FailTwice:
    def __init__(self):
        self.failures = 0

    def __call__(self, tool_name):
        if tool_name == "generate_routes" and self.failures < 2:
            self.failures += 1
            raise ConnectionError(f"simulated generator failure #{self.failures}")


if __name__ == "__main__":
    log = ROOT / "logs" / "sample" / "run_retries_demo.jsonl"
    log.unlink(missing_ok=True)
    sys.exit(main(["--scene", str(ROOT / "datasets" / "case_a.json"),
                   "--request", "Find three routes and recommend the shortest.",
                   "--out", str(ROOT / "logs" / "sample" / "result_retries_demo.json"),
                   "--log", str(log)],
                  llm=StubLLM(fail_first_calls=1), fault_injector=FailTwice()))
