"""Minimal JSONL tracer: one line per LLM call, tool call and approval decision.

    python -m supportdesk.tracing runs/trace.jsonl     # pretty-print a trace
"""

from __future__ import annotations

import json
import sys
import time
import uuid
from contextlib import contextmanager
from pathlib import Path


class Tracer:
    def __init__(self, path: str | Path | None = None, run_id: str | None = None):
        self.run_id = run_id or uuid.uuid4().hex[:8]
        self.path = Path(path) if path else None
        self.spans: list[dict] = []
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, kind: str, name: str, **data) -> dict:
        span = {"run_id": self.run_id, "step": len(self.spans), "kind": kind, "name": name, **data}
        self.spans.append(span)
        if self.path:
            with self.path.open("a") as f:
                f.write(json.dumps(span, default=str) + "\n")
        return span

    @contextmanager
    def span(self, kind: str, name: str, **data):
        t0 = time.perf_counter()
        extra: dict = {}
        try:
            yield extra
        finally:
            self.record(kind, name, latency_ms=round((time.perf_counter() - t0) * 1000, 1), **data, **extra)

    # summaries used by the eval report
    def tokens(self) -> int:
        return sum(s.get("tokens", 0) or 0 for s in self.spans)

    def count(self, kind: str) -> int:
        return sum(1 for s in self.spans if s["kind"] == kind)


def show(path: str) -> None:
    for line in Path(path).read_text().splitlines():
        s = json.loads(line)
        lat = f"{s['latency_ms']:>7}ms" if "latency_ms" in s else " " * 9
        head = f"[{s['run_id']} {s['step']:02d}] {s['kind']:<8} {s['name']:<14} {lat}"
        if s["kind"] == "llm":
            body = [f"{c['name']}({json.dumps(c['args'])})" for c in s.get("tool_calls", [])] or s.get("output", "")
            body = ", ".join(body) if isinstance(body, list) else body
        elif s["kind"] == "approval":
            body = ("APPROVED " if s["decision"].get("approved") else "REJECTED ") + json.dumps(s.get("args"))
        else:
            body = ("skipped: " if s.get("skipped") else "") + str(s.get("output", ""))
        print(head, " ".join(body.split())[:110])


if __name__ == "__main__":
    show(sys.argv[1])
