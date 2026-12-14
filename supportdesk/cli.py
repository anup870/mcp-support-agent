"""Chat with the agent in the terminal. You are the human reviewer: every write asks you first.

    python -m supportdesk.cli "I'm priya.nair@example.com, my headphones from O-1001 arrived broken"
    python -m supportdesk.cli --model llama3.1:8b --trace runs/demo.jsonl "..."
"""

from __future__ import annotations

import argparse
import json

import anyio

from . import db
from .agent.models import openai_compatible
from .agent.runner import run_request
from .tracing import Tracer


def terminal_approver(pending: list[dict]) -> dict:
    out = {}
    for p in pending:
        print(f"\n  >> agent wants to run {p['tool']}({json.dumps(p['args'])})")
        ans = input("     approve? [y/N] ").strip().lower()
        out[p["id"]] = {"approved": ans in ("y", "yes"), "note": "" if ans in ("y", "yes") else "rejected in terminal"}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("request")
    ap.add_argument("--db", default="desk.db")
    ap.add_argument("--reset", action="store_true", help="re-seed the demo database first")
    ap.add_argument("--model", default=None)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--trace", default=None, help="append a JSONL trace here")
    args = ap.parse_args()
    if args.reset:
        db.create(args.db)
    tracer = Tracer(args.trace)
    res = anyio.run(run_request, openai_compatible(args.model, args.base_url), args.request, args.db, terminal_approver, tracer)
    print("\nagent:", res.reply)
    print(f"\n({tracer.count('llm')} LLM calls, {tracer.count('tool')} tool calls, {tracer.tokens()} tokens)")


if __name__ == "__main__":
    main()
