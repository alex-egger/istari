"""The ReAct loop: langchain's harness, our charter, our validator.

The loop binds tools natively rather than parsing Thought/Action text. That is
not a style preference: the gate measured native tool calling on occ-4b at
3/3, and the older text-ReAct format is a different capability that a small
model often does worse, with parse errors cascading into the next step.

The report is a tool call too. ToolStrategy binds the artifact schema as one
more tool, so the same native capability that reads a file also produces the
answer, and the answer arrives as a validated pydantic instance instead of
prose that has to be parsed.

run_loop is the body both agents share: the investigator passes the read-only
charter and the Artifact schema, the builder passes a charter that permits
change and the ChangeArtifact schema. Everything else - the budget, the
recursion backstop, the fallback report, the stop reasons - is identical, and
it should be: a second copy of this loop is a second set of bugs.
"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain.agents.structured_output import ToolStrategy
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_core.tools import BaseTool
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel

from istari.tools.repo import repo_tools

from .charter import CHARTER, REPORT_INSTRUCTION
from .schema import (
    AgentRun,
    AnswerStep,
    Artifact,
    LimitStep,
    StepRecord,
    StopReason,
    ToolCallRecord,
    ToolCallStep,
    ToolResultStep,
)
from .trajectory import TrajectoryWriter

StepSink = Callable[[StepRecord], Awaitable[None] | None]

DEFAULT_MAX_STEPS: Final[int] = 8
MAX_ANSWER_CHARS: Final[int] = 2000
MAX_RESULT_CHARS: Final[int] = 500

CONTEXT_MARKERS: Final[tuple[str, ...]] = (
    "exceeds the available context size",
    "context length",
)


@dataclass(frozen=True, slots=True)
class LoopResult:
    """What one loop produced, before it is shaped into a run record."""

    steps: list[StepRecord]
    artifact: BaseModel | None
    stopped: StopReason
    error: str | None


def _is_context_overflow(exc: BaseException) -> bool:
    """llama-server and OpenAI both name an over-long prompt in their message."""
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(marker in text for marker in CONTEXT_MARKERS)


def describe(message: BaseMessage) -> StepRecord | None:
    """Journal entry for one message, or None for messages that carry no action."""
    kind = getattr(message, "type", "")
    if kind == "ai":
        calls = getattr(message, "tool_calls", None) or []
        if calls:
            return ToolCallStep(tools=[
                ToolCallRecord(name=str(call.get("name", "")), args=dict(call.get("args") or {}))
                for call in calls])
        return AnswerStep(content=str(getattr(message, "content", ""))[:MAX_ANSWER_CHARS])
    if kind == "tool":
        return ToolResultStep(name=str(getattr(message, "name", "") or ""),
                              content=str(message.content)[:MAX_RESULT_CHARS])
    return None


def _was_refused(message: BaseMessage, record: StepRecord, attempted: int, budget: int) -> bool:
    """Did the harness refuse this tool call because the budget ran out?

    A tool message arrives with status="error" when a tool raised, when the
    model called it wrongly, and when the limiter blocked it. Only the budget
    tells those apart: the limiter blocks a call once the model has asked for
    more calls than the budget allows, and nothing runs after that.
    """
    return (isinstance(record, ToolResultStep)
            and attempted > budget
            and getattr(message, "status", None) == "error")


def _budget_note(record: ToolResultStep | AnswerStep) -> LimitStep:
    """The harness's own message, recorded as a note about the budget.

    Nothing is claimed about whether the tool ran. When the report call is the
    one that exceeds the budget the harness has already parsed it, so a note
    saying "was not run" would be false; the limiter's own words are recorded
    instead, under a kind that cannot be mistaken for a result.
    """
    if isinstance(record, ToolResultStep):
        return LimitStep(detail=f"{record.name}: {record.content}"[:MAX_RESULT_CHARS])
    return LimitStep(detail=record.content[:MAX_ANSWER_CHARS])


def build_loop_agent(model: BaseChatModel, tools: Sequence[BaseTool], *, charter: str,
                     schema: type[BaseModel],
                     max_tool_calls: int = DEFAULT_MAX_STEPS) -> CompiledStateGraph:
    """One agent: a charter, native tool calling, a budget, a typed report.

    The budget is exact: max_tool_calls tool calls, then the loop ends. If the
    report call is the one that exceeds it, the harness still parses it before
    the limiter runs, and if it does not, _report asks for the artifact over the
    transcript instead. Either way a run ends with a report or an error.
    """
    return create_agent(
        model,
        list(tools),
        system_prompt=charter,
        response_format=ToolStrategy(schema),
        middleware=[ToolCallLimitMiddleware(run_limit=max_tool_calls, exit_behavior="end")],
    )


def build_agent(model: BaseChatModel, tools: Sequence[BaseTool], *,
                max_tool_calls: int = DEFAULT_MAX_STEPS) -> CompiledStateGraph:
    """The read-only investigator's harness."""
    return build_loop_agent(model, tools, charter=CHARTER, schema=Artifact,
                            max_tool_calls=max_tool_calls)


async def _report(model: BaseChatModel, transcript: Sequence[BaseMessage], *,
                  charter: str, schema: type[BaseModel], instruction: str) -> BaseModel | None:
    """Ask the model for the artifact over the transcript it already has.

    Same schema, same validator: the fallback cannot produce a weaker answer
    than the loop would have. Failures propagate; the caller classifies them.
    """
    history = [m for m in transcript if getattr(m, "type", "") != "system"]
    reporter = model.with_structured_output(schema, method="function_calling")
    artifact = await reporter.ainvoke([
        SystemMessage(content=charter + instruction),
        *history,
    ])
    return artifact if isinstance(artifact, schema) else None


async def run_loop(model: BaseChatModel, task: str, *, tools: Sequence[BaseTool], charter: str,
                   schema: type[BaseModel], instruction: str = REPORT_INSTRUCTION,
                   max_tool_calls: int = DEFAULT_MAX_STEPS,
                   on_step: StepSink | None = None,
                   trajectory: TrajectoryWriter | None = None) -> LoopResult:
    """Run one loop until it reports, runs out of budget, or fails.

    With a trajectory the run is recorded as it happens: the header before the
    first model call, every message the loop sees, and an end entry on every
    exit - including the ones that raise - so a reader gets the run whether it
    finished or not.
    """
    if trajectory is not None:
        await trajectory.start(charter=charter, tools=tools, max_tool_calls=max_tool_calls)
    try:
        result = await _loop(model, task, tools=tools, charter=charter, schema=schema,
                             instruction=instruction, max_tool_calls=max_tool_calls,
                             on_step=on_step, trajectory=trajectory)
    except BaseException as exc:
        if trajectory is not None:
            trajectory.finish_now(stopped="error", error=f"{type(exc).__name__}: {exc}",
                                  artifact=None)
        raise
    if trajectory is not None:
        await trajectory.finish(stopped=result.stopped, error=result.error,
                                artifact=result.artifact)
    return result


async def _loop(model: BaseChatModel, task: str, *, tools: Sequence[BaseTool], charter: str,
                schema: type[BaseModel], instruction: str, max_tool_calls: int,
                on_step: StepSink | None,
                trajectory: TrajectoryWriter | None) -> LoopResult:
    agent = build_loop_agent(model, tools, charter=charter, schema=schema,
                             max_tool_calls=max_tool_calls)

    steps: list[StepRecord] = []
    transcript: list[AnyMessage] = []
    structured: BaseModel | None = None
    seen = 0
    exhausted = False
    attempted = 0  # tool calls the model asked for, run or refused
    limited = False  # the budget is spent; from here the harness is talking

    try:
        async for state in agent.astream(
            {"messages": [HumanMessage(content=task)]},
            stream_mode="values",
            # Measured, not guessed: every model call costs two supersteps (the
            # model and the limiter's after_model hook) and every tool execution
            # one, so a budget of N calls plus the report call is 3N + 2. The
            # extra 8 is headroom; a loop that never calls a tool hits it and is
            # reported as max_steps rather than running forever.
            config={"recursion_limit": 3 * max_tool_calls + 8},
        ):
            transcript = list(state.get("messages") or [])
            candidate = state.get("structured_response")
            if isinstance(candidate, schema):
                structured = candidate
            for offset, message in enumerate(transcript[seen:]):
                if trajectory is not None:
                    await trajectory.message(seen + offset, message)
                record = describe(message)
                if record is None:
                    continue
                if isinstance(record, ToolCallStep):
                    attempted += len(record.tools)
                elif isinstance(record, ToolResultStep | AnswerStep) and (
                        limited or _was_refused(message, record, attempted, max_tool_calls)):
                    limited = True
                    record = _budget_note(record)
                steps.append(record)
                if on_step is not None:
                    result = on_step(record)
                    if inspect.isawaitable(result):
                        await result
            seen = len(transcript)
    except GraphRecursionError:
        exhausted = True
    except Exception as exc:  # noqa: BLE001 - a transport failure is not a capability verdict
        return LoopResult(steps=steps, artifact=None,
                          stopped="context_exhausted" if _is_context_overflow(exc) else "error",
                          error=f"{type(exc).__name__}: {exc}")

    fallback: BaseModel | None = None
    if structured is None:
        try:
            fallback = await _report(model, transcript, charter=charter, schema=schema,
                                     instruction=instruction)
        except Exception as exc:  # noqa: BLE001 - the report must never mask the run
            return LoopResult(steps=steps, artifact=None,
                              stopped="context_exhausted" if _is_context_overflow(exc) else "error",
                              error=f"structured output failed: {type(exc).__name__}: {exc}")
        structured = fallback

    if fallback is not None and trajectory is not None:
        # The fallback reporter's answer is a model call the transcript never
        # saw. Recorded, and named, so a reader can tell it from an artifact the
        # agent reported itself - which is already in the transcript, as the
        # report tool call that produced it.
        await trajectory.message(len(transcript), AIMessage(
            content=fallback.model_dump_json(), name="fallback_report"))

    if structured is not None:
        return LoopResult(steps=steps, artifact=structured, stopped="answered", error=None)
    return LoopResult(steps=steps, artifact=None,
                      stopped="max_steps" if exhausted else "unstructured", error=None)


async def run_agent(model: BaseChatModel, task: str, root: Path, *,
                    max_steps: int = DEFAULT_MAX_STEPS,
                    on_step: StepSink | None = None,
                    trajectory: TrajectoryWriter | None = None) -> AgentRun:
    """Investigate, then report. The report is structured; the investigation is not."""
    result = await run_loop(model, task, tools=repo_tools(root), charter=CHARTER,
                            schema=Artifact, max_tool_calls=max_steps, on_step=on_step,
                            trajectory=trajectory)
    artifact = result.artifact if isinstance(result.artifact, Artifact) else None
    return AgentRun(task=task, steps=result.steps, artifact=artifact,
                    stopped=result.stopped, error=result.error)
