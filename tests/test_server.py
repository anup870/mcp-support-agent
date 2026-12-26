import os
import subprocess
import sys

import anyio
from mcp import Client, StdioServerParameters

from supportdesk import auth, db

REFUND = {"order_id": "O-1001", "item_id": "I-101", "reason": "broken"}


def test_annotations_mark_writes(desk):
    async def go():
        async with Client(desk.server) as c:
            return {t.name: t.annotations for t in (await c.list_tools()).tools}
    ann = anyio.run(go)
    for name in ("whoami", "list_orders", "get_order"):
        assert ann[name].read_only_hint is True
    for name in ("refund_item", "cancel_order", "update_address"):
        assert ann[name].destructive_hint is True


def test_policy_is_served_as_resource(desk):
    async def go():
        async with Client(desk.server) as c:
            return (await c.read_resource("policy://support")).contents[0].text
    assert "30 days" in anyio.run(go)


def test_whoami(desk):
    r = desk.call("whoami", as_="C1")
    assert not r.is_error and "priya.nair@example.com" in r.content[0].text


def test_server_blocks_double_refund(desk):
    r = desk.write("refund_item", {"order_id": "O-1006", "item_id": "I-108", "reason": "x"}, as_="C3")
    assert r.is_error and "already been refunded" in r.content[0].text


def test_server_blocks_cancel_after_shipping(desk):
    r = desk.write("cancel_order", {"order_id": "O-1004", "reason": "x"}, as_="C2")
    assert r.is_error and "only processing" in r.content[0].text


def test_refund_updates_state(desk):
    r = desk.write("refund_item", REFUND, as_="C1")
    assert not r.is_error
    assert "I-101" in desk.snapshot()["refunded_items"]


def test_days_since_delivery_uses_pinned_date(desk):
    assert db.get_order(db.connect(desk.path), "O-1011")["days_since_delivery"] == 32


def _env(keys: auth.Keys, **extra) -> dict:
    return {**os.environ, auth.SESSION_KEY_ENV: keys.session.hex(), auth.APPROVAL_KEY_ENV: keys.approval.hex(), **extra}


def test_stdio_transport(desk):
    """The server works as a real subprocess over stdio, the way Claude Desktop or Cursor would run it."""
    params = StdioServerParameters(command=sys.executable, args=["-m", "supportdesk.server", "--db", str(desk.path)],
                                   env=_env(desk.keys))

    async def go():
        async with Client(params) as c:
            names = [t.name for t in (await c.list_tools()).tools]
            ok = await c.call_tool("whoami", {}, meta={auth.SESSION_META: desk.session("C2")})
            anon = await c.call_tool("list_orders", {})
            return names, ok, anon
    names, ok, anon = anyio.run(go)
    assert "refund_item" in names and "C2" in ok.content[0].text
    assert anon.is_error and "not signed in" in anon.content[0].text


def test_stdio_single_user_session_still_cannot_write(desk):
    """A desktop client bound to one customer can read, but has no way to attach a human approval."""
    params = StdioServerParameters(command=sys.executable, args=["-m", "supportdesk.server", "--db", str(desk.path)],
                                   env=_env(desk.keys, SUPPORTDESK_SESSION_TOKEN=desk.session("C1")))

    async def go():
        async with Client(params) as c:
            read = await c.call_tool("get_order", {"order_id": "O-1001"})
            write = await c.call_tool("refund_item", REFUND, meta={auth.IDEMPOTENCY_META: "desktop-attempt-1"})
            return read, write
    read, write = anyio.run(go)
    assert not read.is_error and "TRK-77120" in read.content[0].text
    assert write.is_error and "not approved" in write.content[0].text
    assert desk.snapshot()["refunded_items"] == ["I-108"]


def test_server_refuses_to_start_without_keys(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("SUPPORTDESK_")}
    p = subprocess.run([sys.executable, "-m", "supportdesk.server", "--db", str(tmp_path / "d.db")],
                       env=env, capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL)
    assert p.returncode == 2 and auth.SESSION_KEY_ENV in p.stderr
