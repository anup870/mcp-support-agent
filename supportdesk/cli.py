"""Chat with the agent in the terminal. You are the human reviewer: every write asks you first.

    python -m supportdesk.cli --as priya.nair@example.com "the headphones from O-1001 arrived broken"

--as is the account the customer is signed in with (standing in for the app's login). Conversations are
saved to runs/threads.db, so you can answer "l" (later) at an approval prompt and pick it up again:

    python -m supportdesk.cli --as priya.nair@example.com --thread <id>              # resume
    python -m supportdesk.cli --as priya.nair@example.com --thread <id> "and the case?"  # next message
"""

from __future__ import annotations

import argparse
import json

import anyio

from . import auth, db
from .agent.models import openai_compatible
from .agent.runner import run_request, sqlite_checkpointer
from .tracing import Tracer


def terminal_approver(pending: list[dict]) -> dict | None:
    out = {}
    for p in pending:
        print(f"\n  >> agent wants to run {p['tool']}({json.dumps(p['args'])})")
        ans = input("     approve? [y/N/l=later] ").strip().lower()
        if ans in ("l", "later"):
            return None
        ok = ans in ("y", "yes")
        out[p["id"]] = {"approved": ok, "note": "" if ok else "rejected in terminal"}
    return out


async def run(args) -> None:
    keys = auth.Keys.from_env() if auth.Keys.env_present() else auth.Keys.generate()
    tracer = Tracer(args.trace)
    async with sqlite_checkpointer(args.checkpoints) as cp:
        res = await run_request(openai_compatible(args.model, args.base_url), args.request, args.db, terminal_approver,
                                tracer, customer_email=args.as_, keys=keys, checkpointer=cp, thread_id=args.thread)
    if res.awaiting_approval:
        print(f"\nWaiting for approval. Resume with:\n  python -m supportdesk.cli --as {args.as_} --thread {res.thread_id}")
        return
    print("\nagent:", res.reply)
    print(f"\n(thread {res.thread_id}; {tracer.count('llm')} LLM calls, {tracer.count('tool')} tool calls, "
          f"{tracer.tokens()} tokens)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("request", nargs="?", help="the customer's message (omit with --thread to resume)")
    ap.add_argument("--as", dest="as_", required=True, metavar="EMAIL", help="signed-in account")
    ap.add_argument("--thread", default=None, help="continue a saved conversation")
    ap.add_argument("--checkpoints", default="runs/threads.db")
    ap.add_argument("--db", default="desk.db")
    ap.add_argument("--reset", action="store_true", help="re-seed the demo database first")
    ap.add_argument("--model", default=None)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--trace", default=None, help="append a JSONL trace here")
    args = ap.parse_args()
    if args.request is None and args.thread is None:
        ap.error("give a request, or --thread to resume one")
    if args.reset:
        db.create(args.db)
    anyio.run(run, args)


if __name__ == "__main__":
    main()
