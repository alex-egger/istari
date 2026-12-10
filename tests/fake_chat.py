"""A scripted chat model, so the agent loop can be tested without a GPU.

The loop, the tools and the validator are the real ones; only the model is
replaced. bind_tools passes the tools through as kwargs, which is what a
provider client does, so with_structured_output takes the same path it takes in
production.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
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
        index = min(len(self.calls) - 1, len(self.script) - 1)
        return self.script[index]

    def _generate(self, messages: list[BaseMessage], stop: Any = None,
                  run_manager: Any = None, **kwargs: Any) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._next(messages, **kwargs))])

    async def _agenerate(self, messages: list[BaseMessage], stop: Any = None,
                         run_manager: Any = None, **kwargs: Any) -> ChatResult:
        return self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
