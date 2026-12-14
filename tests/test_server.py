import sys

import anyio
import pytest
from mcp import Client, StdioServerParameters

from supportdesk import db
from supportdesk.server import build_server


@pytest.fixture()
def dbpath(tmp_path):
    p = tmp_path / "desk.db"
    db.create(p)
    return p


def call(server, name, args):
    async def go():
        async with Client(server) as c:
            return await c.call_tool(name, args)
    return anyio.run(go)


def test_annotations_mark_writes(dbpath):
    async def go():
        async with Client(build_server(dbpath)) as c:
            return {t.name: t.annotations for t in (await c.list_tools()).tools}
    ann = anyio.run(go)
    for name in ("find_customer", "list_orders", "get_order"):
        assert ann[name].read_only_hint is True
    for name in ("refund_item", "cancel_order", "update_address"):
        assert ann[name].destructive_hint is True


def test_policy_is_served_as_resource(dbpath):
    async def go():
        async with Client(build_server(dbpath)) as c:
            return (await c.read_resource("policy://support")).contents[0].text
    assert "30 days" in anyio.run(go)


def test_server_blocks_double_refund(dbpath):
    r = call(build_server(dbpath), "refund_item", {"order_id": "O-1006", "item_id": "I-108", "reason": "x"})
    assert r.is_error and "already been refunded" in r.content[0].text


def test_server_blocks_cancel_after_shipping(dbpath):
    r = call(build_server(dbpath), "cancel_order", {"order_id": "O-1004", "reason": "x"})
    assert r.is_error and "only processing" in r.content[0].text


def test_refund_updates_state(dbpath):
    r = call(build_server(dbpath), "refund_item", {"order_id": "O-1001", "item_id": "I-101", "reason": "broken"})
    assert not r.is_error
    assert "I-101" in db.snapshot(db.connect(dbpath))["refunded_items"]


def test_days_since_delivery_uses_pinned_date(dbpath):
    assert db.get_order(db.connect(dbpath), "O-1011")["days_since_delivery"] == 32


def test_stdio_transport(dbpath):
    """The server works as a real subprocess over stdio, the way Claude Desktop or Cursor would run it."""
    params = StdioServerParameters(command=sys.executable, args=["-m", "supportdesk.server", "--db", str(dbpath)])

    async def go():
        async with Client(params) as c:
            names = [t.name for t in (await c.list_tools()).tools]
            r = await c.call_tool("find_customer", {"email": "rahul.v@example.com"})
            return names, r
    names, r = anyio.run(go)
    assert "refund_item" in names and "C2" in r.content[0].text
