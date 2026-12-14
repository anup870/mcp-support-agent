"""Run one customer request end to end: MCP server, agent graph, approval loop."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Awaitable, Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langgraph.types import Command
from mcp import Client

from ..server import build_server
from ..tracing import Tracer
from .graph import build_graph, final_reply
from .mcp_bridge import MCPTools

# An approver sees the pending writes and returns {tool_call_id: {"approved": bool, "note": str}}
Approver = Callable[[list[dict]], Awaitable[dict] | dict]


def approve_all(pending: list[dict]) -> dict:
    return {p["id"]: {"approved": True, "note": "auto-approved"} for p in pending}


def reject_all(pending: list[dict]) -> dict:
    return {p["id"]: {"approved": False, "note": "reviewer rejected"} for p in pending}


@dataclass
class RunResult:
    reply: str
    approvals_requested: list[dict] = field(default_factory=list)
    tracer: Tracer | None = None
    hit_step_limit: bool = False


async def run_request(llm: BaseChatModel, request: str, db_path: str | Path, approver: Approver = approve_all,
                      tracer: Tracer | None = None, max_steps: int = 30) -> RunResult:
    tracer = tracer or Tracer()
    async with Client(build_server(db_path)) as client:
        tools = await MCPTools(client).load()
        graph = build_graph(llm, tools, tracer)
        config = {"configurable": {"thread_id": uuid.uuid4().hex}, "recursion_limit": max_steps}
        requested: list[dict] = []
        inp: object = {"messages": [HumanMessage(request)], "decisions": {}}
        try:
            while True:
                state = await graph.ainvoke(inp, config)
                interrupts = state.get("__interrupt__") or []
                if not interrupts:
                    break
                pending = interrupts[0].value["pending"]
                requested.extend(pending)
                decision = approver(pending)
                if hasattr(decision, "__await__"):
                    decision = await decision
                inp = Command(resume=decision)
        except Exception as e:  # GraphRecursionError and friends: the agent looped
            if type(e).__name__ != "GraphRecursionError":
                raise
            return RunResult(reply="", approvals_requested=requested, tracer=tracer, hit_step_limit=True)
        return RunResult(reply=final_reply(state), approvals_requested=requested, tracer=tracer)
