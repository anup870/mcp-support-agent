"""Connects an MCP client session to the agent: tool schemas for the LLM, annotations for the approval gate.

The customer's session token lives here, on the host side. It is added to every call's `_meta` and never
appears in the LLM's prompt, tool arguments or the graph state, so it isn't written to checkpoints either.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from mcp import Client

from ..auth import SESSION_META


@dataclass
class ToolInfo:
    name: str
    description: str
    schema: dict
    needs_approval: bool
    read_only: bool = False


class MCPTools:
    def __init__(self, client: Client, session_token: str | None = None):
        self.client = client
        self._session = session_token
        self.tools: dict[str, ToolInfo] = {}
        self.policy = ""

    async def load(self) -> "MCPTools":
        for t in (await self.client.list_tools()).tools:
            ann = t.annotations
            # Fail closed: only tools the server marks read-only, or explicitly non-destructive, skip approval.
            if ann and ann.read_only_hint:
                needs = False
            elif ann and ann.destructive_hint is False:
                needs = False
            else:
                needs = True
            read_only = bool(ann and ann.read_only_hint)
            self.tools[t.name] = ToolInfo(t.name, t.description or "", t.input_schema, needs, read_only)
        res = await self.client.list_resources()
        if any(str(r.uri) == "policy://support" for r in res.resources):
            self.policy = (await self.client.read_resource("policy://support")).contents[0].text
        return self

    def openai_specs(self) -> list[dict]:
        return [{"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.schema}}
                for t in self.tools.values()]

    async def call(self, name: str, args: dict, meta: dict | None = None) -> tuple[str, bool]:
        """Returns (text, is_error). Unknown tools come back as errors so the model can recover."""
        if name not in self.tools:
            return f"unknown tool {name}", True
        meta = dict(meta or {})
        if self._session:
            meta[SESSION_META] = self._session
        r = await self.client.call_tool(name, args, meta=meta)
        text = "\n".join(c.text for c in r.content if getattr(c, "type", "") == "text")
        if r.structured_content and not text:
            text = json.dumps(r.structured_content)
        return text, bool(r.is_error)
