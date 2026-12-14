"""The two budgets a run is held to: how many calls, and how much context.

Neither is left to the model's judgement, and neither ends a run outright. A
refused call comes back as a message the model can read, so an agent that is
told its budget is spent can still report what it found. That is the difference
between a budget and a stop: half of a measured slice of runs were answered by
the fallback reporter because the budget spent the agent's last call on a read,
and a report asked for over a transcript that no longer fits the slot is the
failure the context budget exists to prevent.

One instance of either middleware is one run. The counts live in the instance
rather than in the graph state because the agent is built per run.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from typing import Any, Final

from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    ResponseT,
    hook_config,
)
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    ToolCall,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.runtime import Runtime
from langgraph.typing import ContextT
from pydantic import BaseModel, ConfigDict

from istari.tokens import estimate_tokens

BUDGET_REFUSED: Final[str] = (
    "Tool call limit exceeded: the investigation budget is spent. "
    "Do not call a tool again; report what you have now.")
CONTEXT_REFUSED: Final[str] = (
    "Context budget spent: the slot cannot hold another tool result. "
    "Do not call a tool again; report what you have now.")
CONTEXT_WARNING: Final[str] = (
    "Harness note: about {remaining} tokens of context remain. Report as soon as "
    "you can answer; one more read may not fit.")

CHECKPOINT_STOPPED: Final[str] = (
    "Segment ended: the context is nearly full, so what this run has found is being "
    "carried into a new one. This call was not run; ask again if you still need it.")

WARN_TOKENS: Final[int] = 800
"""How much room below the reserve is still worth a warning: one more small read."""
SLACK_TOKENS: Final[int] = 256
"""What a tool call and its result cost beyond their text: ids, roles, the envelope."""

HARNESS_NOTE: Final[str] = "harness_note"
"""The name the harness puts on its own messages.

The loop journals what the harness said as a note and what the agent said as
its own, and a message's name is what tells the two apart.
"""

ESTIMATED_NOTE: Final[str] = " (estimated: the endpoint reported no usage)"
"""What a budget decision adds when the number it was taken on was an estimate."""


class ContextReading(BaseModel):
    """What the budget made of the slot after one model call."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    remaining: int
    used: int = 0
    estimated: bool = False


def prompt_tokens(charter: str, tools: Sequence[BaseTool], schema: type[BaseModel]) -> int:
    """What a prompt costs before its transcript: the charter and the schemas as the model is shown them."""
    schemas = [convert_to_openai_tool(tool) for tool in tools]
    schemas.append(convert_to_openai_tool(schema))
    rendered = json.dumps(schemas, ensure_ascii=False, separators=(",", ":"))
    return estimate_tokens(charter) + estimate_tokens(rendered)


def _render(message: BaseMessage) -> str:
    content = message.content
    text = (content if isinstance(content, str)
            else json.dumps(content, ensure_ascii=False, default=str))
    calls = getattr(message, "tool_calls", None) or []
    return text + "".join(json.dumps(call, ensure_ascii=False, default=str) for call in calls)


def transcript_tokens(messages: Iterable[BaseMessage]) -> int:
    """What a transcript costs, estimated from what it renders to."""
    return sum(estimate_tokens(_render(message)) for message in messages)


def _last_ai(state: AgentState[Any]) -> AIMessage | None:
    for message in reversed(state.get("messages", [])):
        if isinstance(message, AIMessage):
            return message
    return None


def _calls(message: AIMessage, names: frozenset[str]) -> list[ToolCall]:
    return [call for call in message.tool_calls if call.get("name") in names]


def is_context_refusal(message: BaseMessage) -> bool:
    """Whether a tool message is the context budget refusing a call."""
    return str(getattr(message, "content", "")).startswith(CONTEXT_REFUSED)


def is_checkpoint_stop(message: BaseMessage) -> bool:
    """Whether a tool message is the context budget ending a segment before this call ran."""
    return str(getattr(message, "content", "")).startswith(CHECKPOINT_STOPPED)


def _refusals(calls: Iterable[ToolCall], content: str) -> list[ToolMessage]:
    return [ToolMessage(content=content, tool_call_id=call["id"], name=call.get("name"),
                        status="error") for call in calls]


class InvestigationBudgetMiddleware(AgentMiddleware[AgentState[Any], ContextT, ResponseT]):
    """N investigation calls, and then the report.

    The report call is never counted and never refused. A budget that spent the
    agent's last call on reading leaves the answer to the fallback reporter,
    which costs a model call over the whole transcript and produces an answer
    the agent never gave. A call past the budget is refused once, so the model
    gets a turn to report; a second attempt after that ends the run, because a
    model that keeps asking would otherwise pay for a refusal loop until the
    recursion limit stopped it.
    """

    def __init__(self, tool_names: Iterable[str], limit: int) -> None:
        super().__init__()
        self.tool_names = frozenset(tool_names)
        self.limit = limit
        self._spent = 0
        self._refused = False

    @property
    def spent(self) -> int:
        """Investigation calls run so far."""
        return self._spent

    @property
    def left(self) -> int:
        """Investigation calls the run may still make."""
        return max(0, self.limit - self._spent)

    @hook_config(can_jump_to=["end"])
    def after_model(self, state: AgentState[Any], runtime: Runtime[ContextT]) -> dict[str, Any] | None:
        message = _last_ai(state)
        if message is None:
            return None
        calls = _calls(message, self.tool_names)
        if not calls:
            return None
        allowed = max(0, self.limit - self._spent)
        run, blocked = calls[:allowed], calls[allowed:]
        self._spent += len(run)
        if not blocked:
            return None
        messages: list[ToolMessage | AIMessage] = list(_refusals(blocked, BUDGET_REFUSED))
        if not self._refused:
            self._refused = True
            return {"messages": messages}
        # The refusal was already given once. End the run, and answer every
        # pending call so the transcript stays a valid conversation.
        blocked_ids = {call["id"] for call in blocked}
        pending = [call for call in message.tool_calls if call["id"] not in blocked_ids]
        messages += _refusals(pending, "Execution stopped before this tool call could run "
                                      "because the investigation budget was already spent.")
        messages.append(AIMessage(content=f"Tool call limit reached: run limit exceeded "
                                       f"({self._spent + len(blocked)}/{self.limit} calls).",
                                 name=HARNESS_NOTE))
        return {"messages": messages, "jump_to": "end"}

    async def aafter_model(self, state: AgentState[Any],
                           runtime: Runtime[ContextT]) -> dict[str, Any] | None:
        return self.after_model(state, runtime)


class ContextBudgetMiddleware(AgentMiddleware[AgentState[Any], ContextT, ResponseT]):
    """Stop a run before it asks for a prompt the slot cannot hold.

    llama-server refuses an over-long prompt, and a refused prompt ends the run:
    the fallback reporter sends the same transcript again, so it overflows too.
    The budget is therefore watched from the token usage the model already
    reports. Below the warning line the model is told what is left; at the
    reserve, further tool calls are refused so that the report still fits.

    The reserve is the report's own output plus one more result, because the
    usage of a model call does not include the tool results that call is about
    to produce - the per-result budget in the tools is what bounds them.

    A model that reports no usage is measured by estimate: a streamed call may
    report none, and a run nobody is watching still has to stay inside its
    slot. The estimate is what a prompt costs before its transcript - the
    charter and the tool schemas - plus what the transcript renders to, and a
    decision taken on that number says so.

    A segment can end here instead of being refused. With checkpoint_tokens set,
    a call that leaves no more than that below the reserve ends the segment: the
    calls it asked for are answered as not run, and the harness carries what the
    segment found into a new context. The line sits above the refusal line
    because the summary that carries a segment is a model call over the same
    transcript, and a transcript the next call could not afford is one the
    summary could not afford either.

    can_checkpoint is asked before a segment ends. A run with no tool calls left
    has nothing to do in a new context, and a boundary would cost it the summary
    and the evidence together: it reports from what it still has instead.
    """

    def __init__(self, ctx_per_slot: int, tool_names: Iterable[str], *,
                 reserve_tokens: int, warn_tokens: int = WARN_TOKENS,
                 overhead_tokens: int = 0, checkpoint_tokens: int | None = None,
                 can_checkpoint: Callable[[], bool] | None = None) -> None:
        super().__init__()
        self.ctx_per_slot = ctx_per_slot
        self.tool_names = frozenset(tool_names)
        self.reserve = reserve_tokens
        self.warn_tokens = warn_tokens
        self.overhead_tokens = overhead_tokens
        self.checkpoint_tokens = checkpoint_tokens
        self.can_checkpoint = can_checkpoint
        self._warned = False
        self.checkpointed = False
        self.checkpoint_reading: ContextReading | None = None

    def _reading(self, message: AIMessage | None,
                 messages: Sequence[BaseMessage]) -> ContextReading | None:
        """What is left of the slot after the reserve, or None when nothing can be measured.

        The model reports what a call was sent. A call may report nothing - a
        stream whose endpoint does not know stream_options, or refused it - and
        then the transcript is measured instead, prompt and all, so the budget
        still bounds the run. A decision taken on that number says so.
        """
        if message is None:
            return None
        usage = getattr(message, "usage_metadata", None)
        used = usage.get("input_tokens") if isinstance(usage, dict) else None
        if isinstance(used, int):
            return ContextReading(remaining=self.ctx_per_slot - used - self.reserve, used=used)
        spent = self.overhead_tokens + transcript_tokens(messages)
        return ContextReading(remaining=self.ctx_per_slot - spent - self.reserve, used=spent,
                              estimated=True)

    def before_model(self, state: AgentState[Any], runtime: Runtime[ContextT]) -> dict[str, Any] | None:
        reading = self._reading(_last_ai(state), state.get("messages", []))
        # Below zero the next call is refused rather than warned, and a warning
        # that said "about -2000 tokens remain" would be nonsense.
        if reading is None or self._warned or not 0 <= reading.remaining <= self.warn_tokens:
            return None
        self._warned = True
        note = CONTEXT_WARNING.format(remaining=reading.remaining)
        if reading.estimated:
            note += ESTIMATED_NOTE
        return {"messages": [HumanMessage(content=note, name=HARNESS_NOTE)]}

    async def abefore_model(self, state: AgentState[Any],
                            runtime: Runtime[ContextT]) -> dict[str, Any] | None:
        return self.before_model(state, runtime)

    @hook_config(can_jump_to=["end"])
    def after_model(self, state: AgentState[Any], runtime: Runtime[ContextT]) -> dict[str, Any] | None:
        message = _last_ai(state)
        reading = self._reading(message, state.get("messages", []))
        if message is None or reading is None:
            return None
        calls = _calls(message, self.tool_names)
        if not calls:
            return None
        if (self.checkpoint_tokens is not None and reading.remaining <= self.checkpoint_tokens
                and (self.can_checkpoint is None or self.can_checkpoint())):
            self.checkpointed = True
            self.checkpoint_reading = reading
            return {"messages": _refusals(calls, CHECKPOINT_STOPPED), "jump_to": "end"}
        if reading.remaining > 0:
            return None
        content = CONTEXT_REFUSED + (ESTIMATED_NOTE if reading.estimated else "")
        return {"messages": _refusals(calls, content)}

    async def aafter_model(self, state: AgentState[Any],
                           runtime: Runtime[ContextT]) -> dict[str, Any] | None:
        return self.after_model(state, runtime)
