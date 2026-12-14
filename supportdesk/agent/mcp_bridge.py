"""Connects an MCP client session to the agent: tool schemas for the LLM, annotations for the approval gate."""

from __future__ import annotations

import json
from dataclasses import dataclass

from mcp import Client


@dataclass
class ToolInfo:
    name: str
    description: str
    schema: dict
    needs_approval: bool


class MCPTools:
    def __init__(self, client: Client):
        self.client = client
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
            self.tools[t.name] = ToolInfo(t.name, t.description or "", t.input_schema, needs)
        res = await self.client.list_resources()
        if any(str(r.uri) == "policy://support" for r in res.resources):
            self.policy = (await self.client.read_resource("policy://support")).contents[0].text
        return self

    def openai_specs(self) -> list[dict]:
        return [{"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.schema}}
                for t in self.tools.values()]

    async def call(self, name: str, args: dict) -> tuple[str, bool]:
        """Returns (text, is_error). Unknown tools come back as errors so the model can recover."""
        if name not in self.tools:
            return f"unknown tool {name}", True
        r = await self.client.call_tool(name, args)
        text = "\n".join(c.text for c in r.content if getattr(c, "type", "") == "text")
        if r.structured_content and not text:
            text = json.dumps(r.structured_content)
        return text, bool(r.is_error)
