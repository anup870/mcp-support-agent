"""Chat models: a real OpenAI-compatible model (Ollama by default) and a scripted one for offline tests."""

from __future__ import annotations

import os
from typing import Any, Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


def openai_compatible(model: str | None = None, base_url: str | None = None, api_key: str | None = None,
                      temperature: float = 0.0) -> BaseChatModel:
    """Any OpenAI-compatible endpoint. Defaults to a local Ollama server."""
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model or os.getenv("DESK_MODEL", "qwen2.5:7b"),
        base_url=base_url or os.getenv("DESK_BASE_URL", "http://localhost:11434/v1"),
        api_key=api_key or os.getenv("DESK_API_KEY", "ollama"),
        temperature=temperature,
    )


class ScriptedChatModel(BaseChatModel):
    """Replies come from a Python function of the conversation so far.

    Used to test the graph, the approval gate and the eval harness without an LLM.
    """

    script: Callable[[list[BaseMessage]], AIMessage]

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        return self

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self.script(messages))])


def tool_call(name: str, args: dict, i: int = 0) -> dict:
    return {"name": name, "args": args, "id": f"call_{name}_{i}", "type": "tool_call"}
