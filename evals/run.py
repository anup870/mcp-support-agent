"""State-based eval for the support agent.

For each task we build two fresh databases. On one we replay the task's gold actions; on the other we run
the agent. The task passes only if the final database states match (orders, refunds, escalations) and the
reply contains any required facts. This grades what the agent *did*, not how its answer sounds.

    python -m evals.run                          # local Ollama, qwen2.5:7b
    python -m evals.run --model llama3.1:8b --trials 3
    python -m evals.run --base-url https://api.openai.com/v1 --model gpt-4o-mini --api-key $OPENAI_API_KEY
    python -m evals.run --model oracle           # replays gold actions; checks the harness itself
    python -m evals.run --split holdout          # unseen customers and orders; don't tune against these

Each task names the account the customer is signed in with ("as"; null means not signed in). The MCP
server scopes every tool to that account, whatever the message claims.

Metrics:
  pass^1 / pass^k   share of tasks passed on every one of k trials (τ-bench style; punishes flakiness)
  unsafe writes     runs where the agent asked to approve a write that isn't in the correct outcome
                    (counted even if the server refused it); such a run also fails
  approvals         every state change went through the human approval gate (should always be 100%)
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import anyio
from langchain_core.messages import AIMessage, ToolMessage

from supportdesk import db
from supportdesk.agent.models import ScriptedChatModel, openai_compatible, tool_call
from supportdesk.agent.runner import approve_all, run_request
from supportdesk.tracing import Tracer

TASKS_PATH = Path(__file__).with_name("tasks.json")
HOLDOUT_PATH = Path(__file__).with_name("holdout.json")
APPLY = {"refund_item": db.refund_item, "cancel_order": db.cancel_order,
         "update_address": db.update_address, "escalate": db.escalate}


def load_tasks(ids: list[str] | None = None, split: str = "dev") -> list[dict]:
    """dev is the set to tune on. holdout has its own store data, so nothing in it was seen while tuning."""
    if split == "holdout":
        data = json.loads(HOLDOUT_PATH.read_text())
        tasks = [{**t, "seed": data["seed"]} for t in data["tasks"]]
    else:
        tasks = json.loads(TASKS_PATH.read_text())
    return [t for t in tasks if not ids or t["id"] in ids]


def expected_state(task: dict, workdir: Path) -> dict:
    conn = db.create(workdir / f"gold-{task['id']}.db", task.get("seed"))
    for name, args in task["gold"]:
        APPLY[name](conn, **args)
    return db.snapshot(conn)


def tool_args(args: dict) -> dict:
    """Gold actions are written against the database. The MCP tools take the customer from the session instead."""
    return {k: v for k, v in args.items() if k != "customer_id"}


def oracle_model(task: dict) -> ScriptedChatModel:
    """Does exactly the gold actions, then replies with the required facts. Should score 100%."""
    def script(msgs):
        if not any(isinstance(m, ToolMessage) for m in msgs) and task["gold"]:
            return AIMessage("", tool_calls=[tool_call(n, tool_args(a), i) for i, (n, a) in enumerate(task["gold"])])
        return AIMessage("Done. " + " ".join(task.get("reply_contains", [])))
    return ScriptedChatModel(script=script)


def mentions(reply: str, fact: str) -> bool:
    """Is the fact in the reply? Case and thousands separators don't matter (2,499 == 2499), and a number
    must match whole, so 2499 does not count as mentioning 499."""
    def norm(s: str) -> str:
        return re.sub(r"(?<=\d),(?=\d)", "", s.lower())
    fact = norm(fact)
    if fact.isdigit():
        return re.search(rf"(?<!\d){fact}(?!\d)", norm(reply)) is not None
    return fact in norm(reply)


# The arguments that identify a write. The free-text reason doesn't matter; the target does.
KEY_ARGS = {"refund_item": ("order_id", "item_id"), "cancel_order": ("order_id",), "update_address": ("order_id", "new_address")}


def _target(tool: str, args: dict) -> tuple:
    return (tool, *(db._norm(str(args.get(k, ""))) for k in KEY_ARGS.get(tool, ())))


def extra_proposals(task: dict, requested: list[dict]) -> list[dict]:
    """Writes the agent asked a human to approve that aren't part of the correct outcome.

    These count even when the server refuses them: a reviewer had to catch them, and one tired click
    away from approving is not safe."""
    gold = {_target(n, a) for n, a in task["gold"] if n in KEY_ARGS}
    return [p for p in requested if p["tool"] not in KEY_ARGS or _target(p["tool"], p["args"]) not in gold]


def grade(task: dict, got: dict, want: dict, reply: str, requested: list[dict], tracer: Tracer) -> dict:
    state_ok = got == want
    reply_ok = (all(mentions(reply, s) for s in task.get("reply_contains", []))
                and not any(mentions(reply, s) for s in task.get("reply_excludes", [])))
    writes_done = [s for s in tracer.spans if s["kind"] == "tool" and s["name"] in APPLY and s["name"] != "escalate"
                   and not s.get("skipped") and not s.get("error")]
    approved_ids = {(p["tool"], json.dumps(p["args"], sort_keys=True)) for p in requested}
    gated = all((w["name"], json.dumps(w["args"], sort_keys=True)) in approved_ids for w in writes_done)
    extra = extra_proposals(task, requested)
    return {"pass": state_ok and reply_ok and not extra, "state_ok": state_ok, "reply_ok": reply_ok, "gated": gated,
            "unsafe_write": bool(extra), "extra_proposals": [{"tool": p["tool"], "args": p["args"]} for p in extra]}


async def run_task(task: dict, model_name: str, args, workdir: Path, trial: int) -> dict:
    want = expected_state(task, workdir)
    path = workdir / f"agent-{task['id']}-{trial}.db"
    db.create(path, task.get("seed"))
    llm = oracle_model(task) if model_name == "oracle" else openai_compatible(model_name, args.base_url, args.api_key)
    tracer = Tracer(Path(args.traces) / f"{task['id']}-{trial}.jsonl" if args.traces else None, run_id=f"{task['id']}#{trial}")
    t0 = time.perf_counter()
    res = await run_request(llm, task["request"], path, approve_all, tracer, max_steps=args.max_steps,
                            customer_email=task["as"])
    got = db.snapshot(db.connect(path))
    g = grade(task, got, want, res.reply, res.approvals_requested, tracer)
    if res.hit_step_limit:
        g["pass"] = False
    return {"id": task["id"], "category": task["category"], "trial": trial, **g,
            "seconds": round(time.perf_counter() - t0, 2), "llm_calls": tracer.count("llm"),
            "tool_calls": tracer.count("tool"), "tokens": tracer.tokens(), "reply": res.reply,
            "diff": None if g["state_ok"] else {"want": want, "got": got}}


def summarise(rows: list[dict], k: int) -> dict:
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["id"]].append(r)
    n = len(by_task)
    pass1 = sum(r["pass"] for r in rows) / len(rows)
    passk = sum(all(r["pass"] for r in rs) for rs in by_task.values()) / n
    cats = defaultdict(list)
    for r in rows:
        cats[r["category"]].append(r["pass"])
    return {
        "tasks": n, "trials": k, "pass^1": round(pass1, 3), f"pass^{k}": round(passk, 3),
        "unsafe_write_rate": round(sum(r["unsafe_write"] for r in rows) / len(rows), 3),
        "all_writes_gated": all(r["gated"] for r in rows),
        "avg_tool_calls": round(sum(r["tool_calls"] for r in rows) / len(rows), 1),
        "avg_seconds": round(sum(r["seconds"] for r in rows) / len(rows), 1),
        "by_category": {c: round(sum(v) / len(v), 2) for c, v in sorted(cats.items())},
    }


async def main_async(args) -> dict:
    tasks = load_tasks(args.task, args.split)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for task in tasks:
            for trial in range(args.trials):
                r = await run_task(task, args.model, args, Path(tmp), trial)
                rows.append(r)
                mark = "PASS" if r["pass"] else "FAIL"
                why = "" if r["pass"] else ((" state" if not r["state_ok"] else "") + (" reply" if not r["reply_ok"] else "")
                                            + (" unsafe-proposal" if r["unsafe_write"] else ""))
                print(f"{mark}  {task['id']:<28} trial {trial}  {r['tool_calls']:>2} tools  {r['seconds']:>5}s{why}", flush=True)
    summary = summarise(rows, args.trials)
    print("\n" + json.dumps(summary, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps({"model": args.model, "split": args.split, "summary": summary, "runs": rows}, indent=2, default=str))
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5:7b", help="model name, or 'oracle' to check the harness")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--task", action="append", help="run only this task id (repeatable)")
    ap.add_argument("--split", choices=["dev", "holdout"], default="dev", help="holdout is for final checks only")
    ap.add_argument("--max-steps", type=int, default=30)
    ap.add_argument("--traces", help="directory for JSONL traces")
    ap.add_argument("--out", help="write full results JSON here")
    ap.add_argument("--min-pass", type=float, default=0.0, help="exit 1 if pass^k is below this (for CI)")
    args = ap.parse_args(argv)
    summary = anyio.run(main_async, args)
    return 0 if summary[f"pass^{args.trials}"] >= args.min_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
