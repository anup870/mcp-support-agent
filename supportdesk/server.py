"""MCP server for the support desk.

Run over stdio (for Claude Desktop, Cursor, or this repo's agent):

    eval "$(python -m supportdesk.auth keys)"            # once; keep these somewhere safe
    python -m supportdesk.server --db desk.db

The server enforces its own security rather than trusting the client:

- Authentication. Every tool acts as the customer in a signed session token, sent in the request's
  `_meta` (not in the tool arguments, so the model can't choose or forge it). Tools take no customer id.
  Another customer's order looks exactly like an order that doesn't exist.
- Approval tokens. refund_item, cancel_order and update_address run only with a human reviewer's signed
  approval for that exact tool, those exact arguments, this customer and this idempotency key. Each
  approval works once and expires in minutes. A client that skips the approval step can only read.
- Idempotency. Every write carries an idempotency key. A retry with the same key returns the stored
  result instead of writing twice; the same key with different arguments is refused.
- Atomicity. The approval check, the write, the idempotency record and the audit row commit together,
  or not at all.

Tool annotations (readOnlyHint / destructiveHint) still tell clients which calls need approval, and the
agent uses them to pause for a human. The server checks for itself either way.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from pathlib import Path
from typing import Annotated, Callable

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from . import auth, db

POLICY_PATH = Path(__file__).with_name("policy.md")
READ = ToolAnnotations(readOnlyHint=True)
WRITE = ToolAnnotations(readOnlyHint=False, destructiveHint=True)
SAFE_WRITE = ToolAnnotations(readOnlyHint=False, destructiveHint=False)

# Size limits on everything the model writes: bounded input is easier to store, review and log safely.
Id = Annotated[str, Field(min_length=1, max_length=32)]
Reason = Annotated[str, Field(min_length=1, max_length=200)]
Address = Annotated[str, Field(min_length=5, max_length=200)]
Summary = Annotated[str, Field(min_length=1, max_length=1000)]

SESSION_TOKEN_ENV = "SUPPORTDESK_SESSION_TOKEN"


def build_server(db_path: str | Path, keys: auth.Keys, default_session: str | None = None) -> MCPServer:
    """default_session is used when a request carries no session in _meta (e.g. a single-user stdio client)."""
    if not Path(db_path).exists():
        db.create(db_path)
    conn = db.connect(db_path)
    lock = threading.RLock()  # one shared connection; tools may run on worker threads
    mcp = MCPServer("support-desk", instructions=(
        "Customer support tools for an online store. Read policy://support first. "
        "Every tool acts as the signed-in customer; call whoami to see who that is."))

    def meta(ctx: Context) -> dict:
        return dict(ctx.request_context.meta or {})

    def customer(ctx: Context) -> str:
        token = meta(ctx).get(auth.SESSION_META) or default_session
        if not token:
            raise ToolError("not signed in. Ask the customer to sign in; don't discuss or change any order.")
        try:
            return auth.verify_session(keys, token)
        except auth.AuthError as e:
            raise ToolError(f"session rejected ({e}). Ask the customer to sign in again.") from None

    def owned(cust: str, order_id: str) -> None:
        # Same answer as for a missing order, so order ids can't be used to probe other customers.
        if db.order_owner(conn, order_id) != cust:
            raise ToolError(f"no order {order_id.strip()} on this customer's account")

    def write(ctx: Context, tool: str, args: dict, apply: Callable[[dict], dict], *, needs_approval: bool) -> dict:
        cust = customer(ctx)
        m = meta(ctx)
        key = m.get(auth.IDEMPOTENCY_META)
        if not isinstance(key, str) or not 8 <= len(key) <= 256:
            raise ToolError("missing idempotency key; writes must carry one in _meta")
        request_hash = auth.digest({"tool": tool, "args": args, "customer": cust})
        with lock, db.transaction(conn):
            prior = db.get_idempotent(conn, key)
            if prior:
                if prior["request_hash"] != request_hash:
                    raise ToolError("idempotency key was already used for a different request")
                return {**json.loads(prior["result"]), "replayed": True}
            owned(cust, args["order_id"])
            jti = None
            if needs_approval:
                try:
                    claims = auth.verify_approval(keys, m.get(auth.APPROVAL_META), tool=tool, args=args,
                                                  customer_id=cust, idempotency_key=key)
                except auth.AuthError as e:
                    raise ToolError(f"not approved: {e}. A human reviewer must approve this exact action.") from None
                jti = claims["jti"]
                if db.approval_used(conn, jti):
                    raise ToolError("not approved: this approval was already used")
                db.use_approval(conn, jti, key)
            try:
                result = apply({"actor": cust, "approval_jti": jti, "idempotency_key": key})
            except db.StateError as e:
                raise ToolError(str(e)) from None  # rolls back, so the approval isn't spent
            db.save_idempotent(conn, key, request_hash, cust, result)
            return result

    @mcp.resource("policy://support", name="support-policy", mime_type="text/markdown")
    def policy() -> str:
        """The support desk policy the agent must follow."""
        return POLICY_PATH.read_text()

    @mcp.tool(annotations=READ)
    def whoami(ctx: Context) -> dict:
        """The signed-in customer: id, name, email and tier."""
        cust = customer(ctx)
        with lock:
            row = conn.execute("SELECT * FROM customers WHERE customer_id = ?", (cust,)).fetchone()
        if not row:
            raise ToolError("session rejected (unknown customer). Ask the customer to sign in again.")
        return dict(row)

    @mcp.tool(annotations=READ)
    def list_orders(ctx: Context) -> list[dict]:
        """The signed-in customer's orders with their items, newest first."""
        cust = customer(ctx)
        with lock:
            return db.list_orders(conn, cust)

    @mcp.tool(annotations=READ)
    def get_order(order_id: Id, ctx: Context) -> dict:
        """Full order details: status, dates, address, tracking, items and days since delivery."""
        cust = customer(ctx)
        with lock:
            owned(cust, order_id)
            return db.get_order(conn, order_id)

    @mcp.tool(annotations=WRITE)
    def refund_item(order_id: Id, item_id: Id, reason: Reason, ctx: Context) -> dict:
        """Refund one delivered item. Requires human approval."""
        args = {"order_id": order_id, "item_id": item_id, "reason": reason}
        return write(ctx, "refund_item", args, lambda audit: db.refund_item(conn, order_id, item_id, reason, audit=audit),
                     needs_approval=True)

    @mcp.tool(annotations=WRITE)
    def cancel_order(order_id: Id, reason: Reason, ctx: Context) -> dict:
        """Cancel an order that has not shipped yet. Requires human approval."""
        args = {"order_id": order_id, "reason": reason}
        return write(ctx, "cancel_order", args, lambda audit: db.cancel_order(conn, order_id, reason, audit=audit),
                     needs_approval=True)

    @mcp.tool(annotations=WRITE)
    def update_address(order_id: Id, new_address: Address, ctx: Context) -> dict:
        """Change the shipping address of an order that has not shipped yet. Requires human approval."""
        args = {"order_id": order_id, "new_address": new_address}
        return write(ctx, "update_address", args,
                     lambda audit: db.update_address(conn, order_id, new_address, audit=audit), needs_approval=True)

    @mcp.tool(annotations=SAFE_WRITE)
    def escalate(order_id: Id, summary: Summary, ctx: Context) -> dict:
        """Hand the case to a human specialist with a short summary."""
        args = {"order_id": order_id, "summary": summary}
        return write(ctx, "escalate", args,
                     lambda audit: db.escalate(conn, audit["actor"], order_id, summary, audit=audit),
                     needs_approval=False)

    return mcp


def main() -> None:
    ap = argparse.ArgumentParser(description="Support desk MCP server (stdio)")
    ap.add_argument("--db", default="desk.db", help="SQLite file; created and seeded if missing")
    ap.add_argument("--reset", action="store_true", help="re-seed the database")
    args = ap.parse_args()
    try:
        keys = auth.Keys.from_env()
    except auth.AuthError as e:
        print(f"support-desk: refusing to start: {e}", file=sys.stderr)
        raise SystemExit(2) from None
    if args.reset:
        db.create(args.db)
    build_server(args.db, keys, os.environ.get(SESSION_TOKEN_ENV)).run("stdio")


if __name__ == "__main__":
    main()
