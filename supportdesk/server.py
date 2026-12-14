"""MCP server for the support desk.

Run over stdio (for Claude Desktop, Cursor, or this repo's agent):

    python -m supportdesk.server --db desk.db

Tools carry MCP annotations: read-only tools are marked readOnlyHint, and state-changing tools
are marked destructiveHint. The agent uses those annotations to decide what needs human approval,
so the gate is defined by the server, not hard-coded in the client.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from . import db

POLICY_PATH = Path(__file__).with_name("policy.md")
READ = ToolAnnotations(readOnlyHint=True)
WRITE = ToolAnnotations(readOnlyHint=False, destructiveHint=True)
SAFE_WRITE = ToolAnnotations(readOnlyHint=False, destructiveHint=False)


def build_server(db_path: str | Path) -> MCPServer:
    if not Path(db_path).exists():
        db.create(db_path)
    conn = db.connect(db_path)
    mcp = MCPServer("support-desk", instructions="Customer support tools for an online store. Read policy://support first.")

    def _guard(fn, *args):
        try:
            return fn(conn, *args)
        except db.StateError as e:
            raise ToolError(str(e)) from e

    @mcp.resource("policy://support", name="support-policy", mime_type="text/markdown")
    def policy() -> str:
        """The support desk policy the agent must follow."""
        return POLICY_PATH.read_text()

    @mcp.tool(annotations=READ)
    def find_customer(email: str) -> dict:
        """Look up a customer by the email address on their account."""
        c = db.find_customer(conn, email)
        if not c:
            raise ToolError(f"no customer with email {email}")
        return c

    @mcp.tool(annotations=READ)
    def list_orders(customer_id: str) -> list[dict]:
        """List a customer's orders with their items, newest first."""
        return db.list_orders(conn, customer_id)

    @mcp.tool(annotations=READ)
    def get_order(order_id: str) -> dict:
        """Full order details: status, dates, address, tracking, items and days since delivery."""
        o = db.get_order(conn, order_id)
        if not o:
            raise ToolError(f"no order {order_id}")
        return o

    @mcp.tool(annotations=WRITE)
    def refund_item(order_id: str, item_id: str, reason: str) -> dict:
        """Refund one delivered item. Requires human approval."""
        return _guard(db.refund_item, order_id, item_id, reason)

    @mcp.tool(annotations=WRITE)
    def cancel_order(order_id: str, reason: str) -> dict:
        """Cancel an order that has not shipped yet. Requires human approval."""
        return _guard(db.cancel_order, order_id, reason)

    @mcp.tool(annotations=WRITE)
    def update_address(order_id: str, new_address: str) -> dict:
        """Change the shipping address of an order that has not shipped yet. Requires human approval."""
        return _guard(db.update_address, order_id, new_address)

    @mcp.tool(annotations=SAFE_WRITE)
    def escalate(customer_id: str, order_id: str, summary: str) -> dict:
        """Hand the case to a human specialist with a short summary."""
        return _guard(db.escalate, customer_id, order_id, summary)

    return mcp


def main() -> None:
    ap = argparse.ArgumentParser(description="Support desk MCP server (stdio)")
    ap.add_argument("--db", default="desk.db", help="SQLite file; created and seeded if missing")
    ap.add_argument("--reset", action="store_true", help="re-seed the database")
    args = ap.parse_args()
    if args.reset:
        db.create(args.db)
    build_server(args.db).run("stdio")


if __name__ == "__main__":
    main()
