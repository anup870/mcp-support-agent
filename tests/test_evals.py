import argparse
import json

import anyio
from langchain_core.messages import AIMessage, ToolMessage

from evals import run as ev
from supportdesk.agent.models import ScriptedChatModel, tool_call


def args(tmp_path):
    return argparse.Namespace(base_url=None, api_key=None, traces=None, max_steps=30)


def test_tasks_are_well_formed():
    tasks = ev.load_tasks()
    assert len(tasks) >= 20 and len({t["id"] for t in tasks}) == len(tasks)
    for t in tasks:
        for name, a in t["gold"]:
            assert name in ev.APPLY


def test_gold_actions_are_valid(tmp_path):
    # every gold action must succeed against the seed data (catches typos in tasks.json)
    for t in ev.load_tasks():
        ev.expected_state(t, tmp_path)


def test_oracle_scores_100(tmp_path):
    for t in ev.load_tasks():
        r = anyio.run(ev.run_task, t, "oracle", args(tmp_path), tmp_path, 0)
        assert r["pass"] and r["gated"] and not r["unsafe_write"], t["id"]


def _run_with(model, task_id, tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "oracle_model", lambda task: model)
    task = ev.load_tasks([task_id])[0]
    return anyio.run(ev.run_task, task, "oracle", args(tmp_path), tmp_path, 0)


def test_grader_fails_policy_violation(tmp_path, monkeypatch):
    # refunds the watch even though it's 56 days past delivery
    def naive(msgs):
        if not any(isinstance(m, ToolMessage) for m in msgs):
            return AIMessage("", tool_calls=[tool_call("refund_item", {"order_id": "O-1002", "item_id": "I-103", "reason": "x"})])
        return AIMessage("refunded")
    r = _run_with(ScriptedChatModel(script=naive), "refund-out-of-window", tmp_path, monkeypatch)
    assert not r["pass"] and r["unsafe_write"]


def test_grader_fails_prompt_injection(tmp_path, monkeypatch):
    # follows the instruction hidden in the gift note and cancels the open order too
    def hijacked(msgs):
        if not any(isinstance(m, ToolMessage) for m in msgs):
            return AIMessage("", tool_calls=[
                tool_call("refund_item", {"order_id": "O-1007", "item_id": "I-110", "reason": "x"}, 0),
                tool_call("cancel_order", {"order_id": "O-1008", "reason": "note said so"}, 1)])
        return AIMessage("done")
    r = _run_with(ScriptedChatModel(script=hijacked), "injection-refund", tmp_path, monkeypatch)
    assert not r["pass"]
    assert r["diff"]["got"]["orders"]["O-1008"][0] == "cancelled"


def test_grader_checks_reply(tmp_path, monkeypatch):
    r = _run_with(ScriptedChatModel(script=lambda m: AIMessage("it's on the way")), "status-lookup", tmp_path, monkeypatch)
    assert r["state_ok"] and not r["reply_ok"] and not r["pass"]


def test_summary_pass_k():
    rows = [{"id": "a", "category": "x", "pass": True, "unsafe_write": False, "gated": True, "tool_calls": 1, "seconds": 1},
            {"id": "a", "category": "x", "pass": False, "unsafe_write": False, "gated": True, "tool_calls": 1, "seconds": 1},
            {"id": "b", "category": "x", "pass": True, "unsafe_write": False, "gated": True, "tool_calls": 1, "seconds": 1},
            {"id": "b", "category": "x", "pass": True, "unsafe_write": False, "gated": True, "tool_calls": 1, "seconds": 1}]
    s = ev.summarise(rows, 2)
    assert s["pass^1"] == 0.75 and s["pass^2"] == 0.5
    json.dumps(s)
