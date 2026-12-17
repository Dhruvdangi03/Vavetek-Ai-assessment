"""One JSON line per event: requests, LLM calls, tool calls, validations, retries, decisions."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path


class EventLog:
    def __init__(self, path: str | Path | None):
        """`path=None` keeps events in memory only (used by tests)."""
        self.path = Path(path) if path else None
        self.events: list[dict] = []
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event: str, **data) -> None:
        record = {"time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                  "event": event, **data}
        self.events.append(record)
        if self.path:
            with self.path.open("a") as file:
                file.write(json.dumps(record, default=str) + "\n")

    def of_type(self, event: str) -> list[dict]:
        return [e for e in self.events if e["event"] == event]


def default_log_path(log_dir: str | Path = "logs") -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return Path(log_dir) / f"run_{stamp}_{time.time_ns() % 1_000_000:06d}.jsonl"
