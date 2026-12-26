"""Run a customer request end to end: sign-in, MCP server, agent graph, approval loop, checkpoints.

Three roles, kept apart on purpose:

  host (this module)  Signs the customer in and holds their session token. The LLM never sees it.
  review desk         A human decides; ReviewDesk turns each approval into a signed, single-use token
                      bound to that exact call. In production this key belongs to a separate review
                      service, not the agent process.
  MCP server          Verifies both tokens and enforces ownership, approvals and idempotency itself.

With a durable checkpointer (sqlite_checkpointer), a conversation can stop and continue in another
process: when the reviewer isn't available yet (the approver returns None), or after a crash.
"""

from __future__ import annotations

import os
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Awaitable, Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langgraph.types import Command
from mcp import Client

from .. import auth, db
from ..server import build_server
from ..tracing import Tracer
from .graph import build_graph, final_reply
from .mcp_bridge import MCPTools

# An approver sees the pending writes and returns {tool_call_id: {"approved": bool, "note": str}},
# or None to decide later (the run stops and can be resumed with the same thread_id).
Approver = Callable[[list[dict]], Awaitable[dict | None] | dict | None]


def approve_all(pending: list[dict]) -> dict:
    return {p["id"]: {"approved": True, "note": "auto-approved"} for p in pending}


def reject_all(pending: list[dict]) -> dict:
    return {p["id"]: {"approved": False, "note": "reviewer rejected"} for p in pending}


def defer(pending: list[dict]) -> None:
    return None


@dataclass
class RunResult:
    reply: str
    approvals_requested: list[dict] = field(default_factory=list)
    tracer: Tracer | None = None
    hit_step_limit: bool = False
    thread_id: str = ""
    pending: list[dict] = field(default_factory=list)  # writes waiting for a reviewer, if the approver deferred

    @property
    def awaiting_approval(self) -> bool:
        return bool(self.pending)


class ReviewDesk:
    """Stands in for the review service: asks the human, then signs exactly what they approved."""

    def __init__(self, keys: auth.Keys, approver: Approver):
        self.keys = keys
        self.approver = approver

    async def review(self, pending: list[dict], customer_id: str | None) -> dict | None:
        decision = self.approver(pending)
        if hasattr(decision, "__await__"):
            decision = await decision
        if decision is None:
            return None
        out = {}
        for p in pending:
            d = {k: v for k, v in (decision.get(p["id"]) or {"approved": False, "note": "no decision"}).items()
                 if k != "token"}  # only the desk signs
            if d.get("approved") and customer_id:
                d["token"] = auth.issue_approval(self.keys, tool=p["tool"], args=p["args"], customer_id=customer_id,
                                                 idempotency_key=p["idempotency_key"])
            out[p["id"]] = d
        return out


def sign_in(db_path: str | Path, keys: auth.Keys, email: str | None) -> str | None:
    """Stands in for the app's login: a session token for a registered email, else None (anonymous)."""
    if not email:
        return None
    customer = db.find_customer(db.connect(db_path), email)
    return auth.issue_session(keys, customer["customer_id"]) if customer else None


@asynccontextmanager
async def sqlite_checkpointer(path: str | Path):
    """Durable LangGraph checkpoints in a SQLite file, readable only by the owner (it holds customer data)."""
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(p)) as saver:
        await saver.setup()
        os.chmod(p, 0o600)
        yield saver


async def run_request(llm: BaseChatModel, request: str | None, db_path: str | Path, approver: Approver = approve_all,
                      tracer: Tracer | None = None, max_steps: int = 30, *, customer_email: str | None = None,
                      keys: auth.Keys | None = None, checkpointer=None, thread_id: str | None = None) -> RunResult:
    """Handle one customer message, or continue a saved thread (request=None).

    customer_email is who the host app signed in, not anything the customer typed.
    """
    try:
        return await _run(llm, request, db_path, approver, tracer, max_steps, customer_email, keys, checkpointer, thread_id)
    except BaseExceptionGroup as group:  # the MCP client's task group wraps errors; callers get the real one
        e = group
        while isinstance(e, BaseExceptionGroup) and len(e.exceptions) == 1:
            e = e.exceptions[0]
        raise e from None


async def _run(llm, request, db_path, approver, tracer, max_steps, customer_email, keys, checkpointer, thread_id):
    tracer = tracer or Tracer()
    keys = keys or auth.Keys.generate()
    session = sign_in(db_path, keys, customer_email)
    customer_id = auth.verify_session(keys, session) if session else None
    desk = ReviewDesk(keys, approver)
    thread_id = thread_id or uuid.uuid4().hex
    requested: list[dict] = []

    async with Client(build_server(db_path, keys)) as client:
        tools = await MCPTools(client, session).load()
        graph = build_graph(llm, tools, tracer, checkpointer)
        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": max_steps}
        try:
            snap = await graph.aget_state(config)
            if request is not None:
                if snap.interrupts:
                    raise ValueError(f"thread {thread_id} is waiting for approval; resume it before sending more")
                state = await graph.ainvoke({"messages": [HumanMessage(request)], "decisions": {}}, config)
            elif not snap.values:
                raise ValueError(f"no saved conversation {thread_id}")
            elif snap.interrupts:
                state = {**snap.values, "__interrupt__": list(snap.interrupts)}
            elif snap.next:
                state = await graph.ainvoke(None, config)  # the last run stopped mid-way: carry on from the checkpoint
            else:
                state = snap.values
            while interrupts := state.get("__interrupt__") or []:
                pending = interrupts[0].value["pending"]
                requested.extend(pending)
                decision = await desk.review(pending, customer_id)
                if decision is None:
                    return RunResult(reply="", approvals_requested=requested, tracer=tracer, thread_id=thread_id,
                                     pending=pending)
                state = await graph.ainvoke(Command(resume=decision), config)
        except Exception as e:  # GraphRecursionError and friends: the agent looped
            if type(e).__name__ != "GraphRecursionError":
                raise
            return RunResult(reply="", approvals_requested=requested, tracer=tracer, hit_step_limit=True,
                             thread_id=thread_id)
        return RunResult(reply=final_reply(state), approvals_requested=requested, tracer=tracer, thread_id=thread_id)
