"""Durable checkpoints: conversations survive restarts, waiting approvals, and crashes mid-write."""

import json

import anyio
import pytest
from langchain_core.messages import AIMessage, ToolMessage

from supportdesk import auth, db
from supportdesk.agent import runner
from supportdesk.agent.mcp_bridge import MCPTools
from supportdesk.agent.models import ScriptedChatModel, tool_call
from supportdesk.agent.runner import approve_all, defer, run_request, sqlite_checkpointer

PRIYA = "priya.nair@example.com"
REFUND = ("refund_item", {"order_id": "O-1001", "item_id": "I-101", "reason": "broken"})


def scripted_refund():
    def script(msgs):
        if not any(isinstance(m, AIMessage) and m.tool_calls for m in msgs):
            return AIMessage("", tool_calls=[tool_call(*REFUND)])
        last = [m for m in msgs if isinstance(m, ToolMessage)]
        return AIMessage("done | " + last[-1].content)
    return ScriptedChatModel(script=script)


@pytest.fixture()
def paths(tmp_path):
    p = tmp_path / "desk.db"
    db.create(p)
    return p, tmp_path / "checkpoints" / "threads.db"


def run(paths, request, **kw):
    """One process lifetime: open the checkpoint file, run, close it."""
    dbp, cpp = paths

    async def go():
        async with sqlite_checkpointer(cpp) as cp:
            return await run_request(scripted_refund(), request, dbp, checkpointer=cp, **kw)
    return anyio.run(go)


def refunds(paths):
    return db.snapshot(db.connect(paths[0]))["refunded_items"]


def test_waiting_approval_survives_a_restart(paths):
    first = run(paths, "refund my headphones", approver=defer, customer_email=PRIYA)
    assert first.awaiting_approval and first.reply == ""
    assert refunds(paths) == ["I-108"]

    # New process, new keys, same checkpoint file: the reviewer approves hours later.
    later = run(paths, None, approver=approve_all, customer_email=PRIYA, thread_id=first.thread_id)
    assert not later.awaiting_approval
    assert "refunded" in later.reply
    assert refunds(paths) == ["I-101", "I-108"]


def test_crash_after_the_write_does_not_refund_twice(paths, monkeypatch):
    """The server commits the refund, then the process dies before the checkpoint records it."""
    real_call = MCPTools.call

    async def call_then_crash(self, name, args, meta=None):
        out = await real_call(self, name, args, meta)
        if name == "refund_item":
            raise RuntimeError("simulated crash")
        return out

    keys = auth.Keys.generate()  # the deployment's keys, the same before and after the restart
    monkeypatch.setattr(MCPTools, "call", call_then_crash)
    with pytest.raises(RuntimeError, match="simulated crash"):
        run(paths, "refund my headphones", customer_email=PRIYA, keys=keys, thread_id="t-crash")
    assert refunds(paths) == ["I-101", "I-108"]

    monkeypatch.setattr(MCPTools, "call", real_call)
    resumed = run(paths, None, customer_email=PRIYA, keys=keys, thread_id="t-crash")
    assert resumed.approvals_requested == []          # the human isn't asked again
    assert json.loads(resumed.reply.split(" | ", 1)[1])["replayed"] is True   # the server returned the stored result
    assert refunds(paths) == ["I-101", "I-108"]       # and didn't refund twice


def test_stolen_thread_id_is_useless_to_another_customer(paths):
    first = run(paths, "refund my headphones", approver=defer, customer_email=PRIYA)
    other = run(paths, None, approver=approve_all, customer_email="rahul.v@example.com", thread_id=first.thread_id)
    assert "no order O-1001" in other.reply
    assert refunds(paths) == ["I-108"]


def test_new_message_while_waiting_for_approval_is_refused(paths):
    first = run(paths, "refund my headphones", approver=defer, customer_email=PRIYA)
    with pytest.raises(ValueError, match="waiting for approval"):
        run(paths, "hello?", customer_email=PRIYA, thread_id=first.thread_id)


def test_resuming_an_unknown_thread_fails_clearly(paths):
    with pytest.raises(ValueError, match="no saved conversation"):
        run(paths, None, customer_email=PRIYA, thread_id="nope")


def test_checkpoints_hold_no_session_tokens_or_keys(paths, monkeypatch):
    issued = []
    real = auth.issue_session
    monkeypatch.setattr(runner.auth, "issue_session", lambda *a, **k: issued.append(real(*a, **k)) or issued[-1])
    keys = auth.Keys.generate()
    run(paths, "refund my headphones", customer_email=PRIYA, keys=keys)
    raw = paths[1].read_bytes() + (paths[1].with_name(paths[1].name + "-wal").read_bytes()
                                   if paths[1].with_name(paths[1].name + "-wal").exists() else b"")
    assert issued and all(t.encode() not in raw for t in issued)
    assert keys.session.hex().encode() not in raw and keys.approval.hex().encode() not in raw


def test_checkpoint_file_is_private(paths):
    run(paths, "refund my headphones", customer_email=PRIYA)
    assert paths[1].stat().st_mode & 0o777 == 0o600
