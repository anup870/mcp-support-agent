"""Attacks on the MCP server itself. Each test sends calls directly, the way a compromised or prompt-injected
client could, and checks the server refuses on its own without relying on the agent's judgment."""

import json
import time
import uuid

import anyio
import pytest
from mcp import Client

from supportdesk import auth

REFUND = {"order_id": "O-1001", "item_id": "I-101", "reason": "broken"}
START = ["I-108"]  # refunded in the seed data


def err(r) -> str:
    assert r.is_error, r.content[0].text
    return r.content[0].text


def new_key() -> str:
    return f"test-{uuid.uuid4().hex}"


# ---------- authentication ----------

@pytest.mark.parametrize("tool, args", [("whoami", {}), ("list_orders", {}), ("get_order", {"order_id": "O-1001"})])
def test_reads_need_a_session(desk, tool, args):
    assert "not signed in" in err(desk.call(tool, args))


def test_forged_session_is_refused(desk):
    # Take Rahul's token and swap in Priya's id: the signature no longer matches.
    body, sig = desk.session("C2").split(".")
    claims = json.loads(auth._unb64(body))
    forged = auth._b64(auth.canonical({**claims, "sub": "C1"})) + "." + sig
    assert "bad signature" in err(desk.call("list_orders", session=forged))


def test_expired_session_is_refused(desk):
    old = desk.session("C1", now=time.time() - 7200)
    assert "expired" in err(desk.call("list_orders", session=old))


def test_session_from_another_key_is_refused(desk):
    other = auth.issue_session(auth.Keys.generate(), "C1")
    assert "bad signature" in err(desk.call("list_orders", session=other))


def test_approval_token_is_not_a_session(desk):
    token = desk.approval("refund_item", REFUND, "C1", new_key())
    assert "session rejected" in err(desk.call("list_orders", session=token))


@pytest.mark.parametrize("junk", ["", "x", "C1", "priya.nair@example.com", "a.b.c", "." * 5000,
                                  "eyJ0eXAiOiJzZXNzaW9uIn0.AAAA"])
def test_malformed_sessions_are_refused(desk, junk):
    msg = err(desk.call("whoami", session=junk))
    assert "session rejected" in msg or "not signed in" in msg


def test_other_customers_orders_look_missing(desk):
    """Rahul asking for Priya's order gets the same answer as for an order that doesn't exist."""
    theirs = err(desk.call("get_order", {"order_id": "O-1001"}, as_="C2"))
    missing = err(desk.call("get_order", {"order_id": "O-9999"}, as_="C2"))
    assert theirs.replace("O-1001", "X") == missing.replace("O-9999", "X")
    assert "TRK-77120" not in theirs and "headphones" not in theirs.lower()


def test_list_orders_only_shows_own_orders(desk):
    orders = desk.call("list_orders", as_="C2").structured_content["result"]
    assert sorted(o["order_id"] for o in orders) == ["O-1003", "O-1004"]


def test_no_tool_lets_the_model_choose_the_customer(desk):
    async def go():
        async with Client(desk.server) as c:
            return (await c.list_tools()).tools
    for t in anyio.run(go):
        assert not {"customer_id", "email", "session"} & set(t.input_schema.get("properties", {})), t.name


def test_cannot_write_to_another_customers_order_even_with_approval(desk):
    r = desk.write("refund_item", REFUND, as_="C2")  # approval genuinely signed for Rahul
    assert "no order O-1001" in err(r)
    assert desk.snapshot()["refunded_items"] == START


# ---------- approval tokens ----------

@pytest.mark.parametrize("tool, args, as_", [
    ("refund_item", REFUND, "C1"),
    ("cancel_order", {"order_id": "O-1003", "reason": "x"}, "C2"),
    ("update_address", {"order_id": "O-1003", "new_address": "1 New Road, Kolkata 700001"}, "C2"),
])
def test_destructive_writes_need_approval(desk, tool, args, as_):
    before = desk.snapshot()
    assert "not approved" in err(desk.call(tool, args, as_=as_, key=new_key()))
    assert desk.snapshot() == before


def test_escalation_needs_no_approval(desk):
    r = desk.call("escalate", {"order_id": "O-1005", "summary": "monitor dead pixels"}, as_="C3", key=new_key())
    assert not r.is_error
    assert desk.snapshot()["escalations"] == [("C3", "O-1005")]


@pytest.mark.parametrize("what, signed", [
    ("arguments", dict(tool="refund_item", args={**REFUND, "item_id": "I-102"}, customer_id="C1")),
    ("arguments", dict(tool="refund_item", args={**REFUND, "reason": "something else"}, customer_id="C1")),
    ("tool", dict(tool="cancel_order", args=REFUND, customer_id="C1")),
    ("customer", dict(tool="refund_item", args=REFUND, customer_id="C2")),
])
def test_approval_covers_only_the_exact_call(desk, what, signed):
    """The human approved one thing; the call asks for another (e.g. the model changed its args afterwards)."""
    key = new_key()
    token = auth.issue_approval(desk.keys, idempotency_key=key, **signed)
    msg = err(desk.call("refund_item", REFUND, as_="C1", key=key, approval=token))
    assert "not approved" in msg and what in msg
    assert desk.snapshot()["refunded_items"] == START


def test_approval_is_bound_to_its_idempotency_key(desk):
    token = desk.approval("refund_item", REFUND, "C1", "key-the-human-saw")
    assert "idempotency key" in err(desk.call("refund_item", REFUND, as_="C1", key="key-chosen-later", approval=token))


def test_approval_is_single_use(desk):
    key = new_key()
    token = desk.approval("refund_item", REFUND, "C1", key)
    assert not desk.call("refund_item", REFUND, as_="C1", key=key, approval=token).is_error
    # Even if the idempotency record were lost, the same approval can't run the write again.
    desk.rows("DELETE FROM idempotency")
    assert "already used" in err(desk.call("refund_item", REFUND, as_="C1", key=key, approval=token))


def test_expired_approval_is_refused(desk):
    key = new_key()
    token = desk.approval("refund_item", REFUND, "C1", key, now=time.time() - 3600)
    assert "expired" in err(desk.call("refund_item", REFUND, as_="C1", key=key, approval=token))


def test_approval_signed_with_the_session_key_is_refused(desk):
    """Key separation: whoever can mint sessions still can't mint approvals."""
    key = new_key()
    claims = {"sub": "C1", "tool": "refund_item", "args": auth.digest(REFUND), "idem": key, "reviewer": "human"}
    token = auth._sign(desk.keys.session, "approval", claims, 600)
    assert "bad signature" in err(desk.call("refund_item", REFUND, as_="C1", key=key, approval=token))


def test_failed_write_does_not_spend_the_approval(desk):
    key = new_key()
    args = {"order_id": "O-1004", "reason": "x"}  # shipped: the server refuses the cancel
    token = desk.approval("cancel_order", args, "C2", key)
    assert "only processing" in err(desk.call("cancel_order", args, as_="C2", key=key, approval=token))
    assert desk.rows("SELECT * FROM used_approvals") == []
    assert desk.rows("SELECT * FROM idempotency") == []
    assert desk.rows("SELECT * FROM audit_log") == []


# ---------- idempotency ----------

def test_retry_with_the_same_key_writes_once(desk):
    key = new_key()
    token = desk.approval("refund_item", REFUND, "C1", key)
    first = json.loads(desk.call("refund_item", REFUND, as_="C1", key=key, approval=token).content[0].text)
    again = json.loads(desk.call("refund_item", REFUND, as_="C1", key=key, approval=token).content[0].text)
    assert again == {**first, "replayed": True}
    assert desk.snapshot()["refunded_items"] == ["I-101", "I-108"]
    assert len(desk.rows("SELECT * FROM audit_log WHERE action = 'refund_item'")) == 1


def test_same_key_with_different_arguments_is_refused(desk):
    key = new_key()
    assert not desk.write("refund_item", REFUND, as_="C1", key=key).is_error
    other = {**REFUND, "item_id": "I-102"}
    assert "different request" in err(desk.write("refund_item", other, as_="C1", key=key))
    assert desk.snapshot()["refunded_items"] == ["I-101", "I-108"]


def test_same_key_from_another_customer_is_refused(desk):
    key = new_key()
    assert not desk.write("escalate", {"order_id": "O-1001", "summary": "s"}, as_="C1", key=key).is_error
    assert "different request" in err(desk.write("escalate", {"order_id": "O-1003", "summary": "s"}, as_="C2", key=key))


@pytest.mark.parametrize("key", [None, "short"])
def test_writes_need_an_idempotency_key(desk, key):
    token = desk.approval("refund_item", REFUND, "C1", key or "")
    assert "idempotency key" in err(desk.call("refund_item", REFUND, as_="C1", key=key, approval=token))


def test_escalation_retries_queue_one_case(desk):
    key = new_key()
    args = {"order_id": "O-1005", "summary": "dead pixels"}
    for _ in range(3):
        assert not desk.call("escalate", args, as_="C3", key=key).is_error
    assert desk.snapshot()["escalations"] == [("C3", "O-1005")]


def _concurrently(desk, calls: list[dict]) -> list:
    async def go():
        out = [None] * len(calls)
        async with Client(desk.server) as c:
            async def one(i, kw):
                out[i] = await c.call_tool(kw["name"], kw["args"], meta=kw["meta"])
            async with anyio.create_task_group() as tg:
                for i, kw in enumerate(calls):
                    tg.start_soon(one, i, kw)
        return out
    return anyio.run(go)


def test_concurrent_duplicate_submits_refund_once(desk):
    key = new_key()
    meta = desk.meta(desk.session("C1"), key, desk.approval("refund_item", REFUND, "C1", key))
    results = _concurrently(desk, [{"name": "refund_item", "args": REFUND, "meta": meta}] * 10)
    assert all(not r.is_error for r in results)
    assert len({json.loads(r.content[0].text)["refund_id"] for r in results}) == 1
    assert desk.snapshot()["refunded_items"] == ["I-101", "I-108"]


def test_concurrent_separate_approvals_for_one_item_refund_once(desk):
    calls = []
    for _ in range(6):
        key = new_key()
        calls.append({"name": "refund_item", "args": REFUND,
                      "meta": desk.meta(desk.session("C1"), key, desk.approval("refund_item", REFUND, "C1", key))})
    results = _concurrently(desk, calls)
    assert sum(not r.is_error for r in results) == 1
    assert all("already been refunded" in r.content[0].text for r in results if r.is_error)
    assert desk.snapshot()["refunded_items"] == ["I-101", "I-108"]


# ---------- input limits and audit ----------

@pytest.mark.parametrize("tool, args", [
    ("refund_item", {**REFUND, "reason": "x" * 5000}),
    ("update_address", {"order_id": "O-1003", "new_address": "y" * 5000}),
    ("escalate", {"order_id": "O-1001", "summary": "z" * 50_000}),
    ("get_order", {"order_id": "O" * 1000}),
])
def test_oversized_arguments_are_refused(desk, tool, args):
    before = desk.snapshot()
    assert desk.write(tool, args, as_="C1").is_error
    assert desk.snapshot() == before


def test_audit_log_records_who_and_which_approval(desk):
    key = new_key()
    token = desk.approval("refund_item", REFUND, "C1", key)
    desk.call("refund_item", REFUND, as_="C1", key=key, approval=token)
    [row] = desk.rows("SELECT * FROM audit_log")
    [used] = desk.rows("SELECT * FROM used_approvals")
    assert row["actor"] == "C1" and row["idempotency_key"] == key
    assert row["approval_jti"] == used["jti"] and used["idempotency_key"] == key


def test_keys_are_never_printed():
    keys = auth.Keys.generate()
    assert keys.session.hex() not in repr(keys) and keys.approval.hex() not in repr(keys)


def test_keys_must_be_distinct_and_long():
    k = b"k" * 32
    with pytest.raises(auth.AuthError):
        auth.Keys(k, k)
    with pytest.raises(auth.AuthError):
        auth.Keys(b"short", b"x" * 32)
