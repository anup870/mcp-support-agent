"""LangGraph agent: plan with the LLM, run read tools freely, and pause for a human before any write.

    START -> agent --(no tool calls)--> END
               |--(only read tools)--> tools -> agent
               '--(any write tool)---> approval (interrupt) -> tools -> agent

All write calls in a turn are collected into one approval request, so resuming never re-runs a write.
"""

from __future__ import annotations

import json
import time
from typing import Annotated, Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt

from ..tracing import Tracer
from .mcp_bridge import MCPTools

SYSTEM = """You are a customer support agent for an online store. Use the tools to look things up and act.
Follow the policy below exactly. Look up the customer by email first. Make one tool call at a time when a call
depends on an earlier result. When you are done, reply to the customer in a few plain sentences.

{policy}"""


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    decisions: dict[str, Any]


def build_graph(llm: BaseChatModel, tools: MCPTools, tracer: Tracer | None = None, checkpointer=None):
    tracer = tracer or Tracer()
    bound = llm.bind_tools(tools.openai_specs())
    system = SystemMessage(SYSTEM.format(policy=tools.policy))

    async def agent(state: State):
        t0 = time.perf_counter()
        msg: AIMessage = await bound.ainvoke([system, *state["messages"]])
        usage = getattr(msg, "usage_metadata", None) or {}
        tracer.record("llm", "agent", latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                      tokens=usage.get("total_tokens", 0),
                      output=msg.content if isinstance(msg.content, str) else str(msg.content),
                      tool_calls=[{"name": c["name"], "args": c["args"]} for c in msg.tool_calls])
        return {"messages": [msg], "decisions": {}}

    def route(state: State):
        last = state["messages"][-1]
        calls = getattr(last, "tool_calls", None) or []
        if not calls:
            return END
        if any(tools.tools.get(c["name"]) and tools.tools[c["name"]].needs_approval for c in calls):
            return "approval"
        return "tools"

    def approval(state: State):
        calls = [c for c in state["messages"][-1].tool_calls
                 if tools.tools.get(c["name"]) and tools.tools[c["name"]].needs_approval]
        # One interrupt for all pending writes. Resume value: {tool_call_id: {"approved": bool, "note": str}}
        decisions = interrupt({"pending": [{"id": c["id"], "tool": c["name"], "args": c["args"]} for c in calls]})
        for c in calls:
            d = decisions.get(c["id"], {"approved": False, "note": "no decision"})
            tracer.record("approval", c["name"], args=c["args"], decision=d)
        return {"decisions": decisions}

    async def run_tools(state: State):
        out = []
        for c in state["messages"][-1].tool_calls:
            info = tools.tools.get(c["name"])
            if info and info.needs_approval and not state["decisions"].get(c["id"], {}).get("approved"):
                note = state["decisions"].get(c["id"], {}).get("note", "")
                text = f"REJECTED by human reviewer. {note}".strip() + " Do not retry; tell the customer."
                tracer.record("tool", c["name"], args=c["args"], output=text, skipped=True)
            else:
                with tracer.span("tool", c["name"], args=c["args"]) as sp:
                    text, err = await tools.call(c["name"], c["args"])
                    sp.update(output=text[:500], error=err)
            out.append(ToolMessage(content=text, tool_call_id=c["id"], name=c["name"]))
        return {"messages": out}

    g = StateGraph(State)
    g.add_node("agent", agent)
    g.add_node("approval", approval)
    g.add_node("tools", run_tools)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route, {"approval": "approval", "tools": "tools", END: END})
    g.add_edge("approval", "tools")
    g.add_edge("tools", "agent")
    return g.compile(checkpointer=checkpointer or InMemorySaver())


def final_reply(state: dict) -> str:
    for m in reversed(state["messages"]):
        if isinstance(m, AIMessage) and not m.tool_calls:
            return m.content if isinstance(m.content, str) else json.dumps(m.content)
    return ""
