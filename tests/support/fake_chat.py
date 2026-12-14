"""A scripted chat model, so the agent loop can be tested without a GPU.

The loop, the tools and the validator are the real ones; only the model is
replaced. bind_tools passes the tools through as kwargs, which is what a
provider client does, so with_structured_output takes the same path it takes in
production.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import ConfigDict, Field


def tool_call(name: str, args: dict[str, Any], call_id: str) -> dict[str, Any]:
    """One tool call in the shape a provider returns."""
    return {"name": name, "args": args, "id": call_id}


def artifact_call(args: dict[str, Any], call_id: str = "call_report") -> dict[str, Any]:
    """A call to the report tool ToolStrategy binds from the Artifact schema."""
    return tool_call("Artifact", args, call_id)


def _name(tool: Any) -> str:
    name = getattr(tool, "name", None)
    if name is None and isinstance(tool, dict):
        name = tool.get("name") or tool.get("function", {}).get("name")
    return str(name or tool)


class ScriptExhausted(RuntimeError):
    """The test asked the model for more replies than its script holds."""


class ScriptedChatModel(BaseChatModel):
    """Replays a script of AIMessages, one per model call."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    script: list[AIMessage] = Field(default_factory=list)
    calls: list[list[BaseMessage]] = Field(default_factory=list)
    bound: list[list[str]] = Field(default_factory=list)
    fail_with: str | None = None

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Sequence[Any], *, tool_choice: Any = None, **kwargs: Any) -> Any:
        return self.bind(tools=list(tools), tool_choice=tool_choice, **kwargs)

    def _next(self, messages: list[BaseMessage], **kwargs: Any) -> AIMessage:
        self.calls.append(list(messages))
        self.bound.append([_name(tool) for tool in (kwargs.get("tools") or [])])
        if self.fail_with is not None:
            raise RuntimeError(self.fail_with)
        if len(self.calls) > len(self.script):
            raise ScriptExhausted(
                f"script of {len(self.script)} message(s) exhausted by call {len(self.calls)}"
            )
        return self.script[len(self.calls) - 1]

    def _generate(self, messages: list[BaseMessage], stop: Any = None,
                  run_manager: Any = None, **kwargs: Any) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._next(messages, **kwargs))])

    async def _agenerate(self, messages: list[BaseMessage], stop: Any = None,
                         run_manager: Any = None, **kwargs: Any) -> ChatResult:
        return self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def chunks(message: AIMessage, size: int) -> Iterator[AIMessageChunk]:
    """One scripted message as the chunks a provider streams it in.

    A tool call's name and id arrive with its first chunk and its arguments in
    pieces that do not respect JSON boundaries, which is what the wire does.
    """
    text = message.content if isinstance(message.content, str) else ""
    for start in range(0, len(text), size):
        yield AIMessageChunk(content=text[start:start + size])
    for index, call in enumerate(message.tool_calls):
        args = json.dumps(call.get("args") or {})
        yield AIMessageChunk(content="", tool_call_chunks=[{
            "name": call["name"], "args": "", "id": call.get("id"), "index": index,
            "type": "tool_call_chunk"}])
        for start in range(0, len(args), size):
            yield AIMessageChunk(content="", tool_call_chunks=[{
                "name": None, "args": args[start:start + size], "id": None, "index": index,
                "type": "tool_call_chunk"}])
    if message.usage_metadata is not None:
        yield AIMessageChunk(content="", usage_metadata=message.usage_metadata)


class ChunkedChatModel(ScriptedChatModel):
    """The same script, delivered the way a provider streams it: in pieces.

    A run with a token sink is a streamed run, and a scripted model that
    answered in one piece would prove nothing about one. piece is how many
    characters a chunk carries.
    """

    piece: int = 8
    streamed: int = 0

    async def _astream(self, messages: list[BaseMessage], stop: Any = None,
                       run_manager: Any = None, **kwargs: Any) -> Any:
        self.streamed += 1
        for chunk in chunks(self._next(messages, **kwargs), self.piece):
            yield ChatGenerationChunk(message=chunk)
