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
change and the ChangeArtifact schema. Everything else - the budgets, the
recursion backstop, the fallback report, the stop reasons - is identical, and
it should be: a second copy of this loop is a second set of bugs.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

from langchain.agents import create_agent
from langchain.agents.middleware.types import AgentMiddleware
from langchain.agents.structured_output import ToolStrategy
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    AnyMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel

from istari.tokens import DEFAULT_MAX_TOKENS
from istari.tools.edit import CONTENT_TOOLS
from istari.tools.repo import (
    MAX_READ_BYTES,
    RESULT_SHARE,
    repo_tools,
    result_budget_bytes,
)

from .budget import (
    HARNESS_NOTE,
    SLACK_TOKENS,
    ContextBudgetMiddleware,
    InvestigationBudgetMiddleware,
    is_context_refusal,
    prompt_tokens,
)
from .charter import CHARTER, REPORT_INSTRUCTION
from .grounding import payload, proved_paths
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
from .stream import (
    CallFinished,
    CallStarted,
    ModelCallMiddleware,
    StreamEvent,
    StreamUsageMiddleware,
    Token,
    TokenSink,
    emit,
    pieces,
)
from .trace import result_outcome
from .trajectory import TrajectoryWriter, redact_tool_args, redact_tool_result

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
    """Journal entry for one message, or None for messages that carry no action.

    The entry is what a run record, a terminal and a journal all show, so it is
    redacted here rather than in each of them: content read from a secrets file
    is withheld from the record and from the screen, not only from the
    trajectory. What was withheld is named on the step, and so are the paths the
    result proves the run opened - the record has to carry the evidence for the
    verdict, because the verdict is read from the record.

    A message the harness wrote itself is journalled as a note about the budget,
    never as the agent's answer or as a tool result.
    """
    kind = getattr(message, "type", "")
    if kind == "ai":
        calls = getattr(message, "tool_calls", None) or []
        if calls:
            records: list[ToolCallRecord] = []
            for call in calls:
                args, withheld = redact_tool_args(dict(call.get("args") or {}))
                records.append(ToolCallRecord(name=str(call.get("name", "")), args=args,
                                              redacted=withheld))
            return ToolCallStep(tools=records)
        return AnswerStep(content=str(getattr(message, "content", ""))[:MAX_ANSWER_CHARS])
    if kind == "tool":
        name = str(getattr(message, "name", "") or "")
        content = str(message.content)
        result = payload(content)
        withheld: list[str] = []
        proved: list[str] = []
        outcome = ""
        if result is not None:
            scrubbed, withheld = redact_tool_result(result)
            proved = proved_paths(name, scrubbed)
            outcome = result_outcome(name, scrubbed, withheld=bool(withheld))
            if withheld:
                content = json.dumps(scrubbed, ensure_ascii=False, separators=(",", ":"))
        return ToolResultStep(name=name, content=content[:MAX_RESULT_CHARS], paths=proved,
                              redacted=withheld, outcome=outcome)
    if kind == "human" and getattr(message, "name", None) == HARNESS_NOTE:
        return LimitStep(detail=str(message.content)[:MAX_ANSWER_CHARS])
    return None


def _was_refused(message: BaseMessage, record: StepRecord, attempted: int, budget: int) -> bool:
    """Did a budget refuse this tool call?

    A tool message arrives with status="error" when a tool raised, when the
    model called it wrongly, and when a budget blocked it. The context budget
    says so in its own words. The investigation budget is told apart by the
    count: it blocks a call once the model has asked for more investigation
    calls than the budget allows, and the report call is never one of them.
    """
    return (isinstance(record, ToolResultStep)
            and getattr(message, "status", None) == "error"
            and (is_context_refusal(message) or attempted > budget))


def _budget_note(record: ToolResultStep | AnswerStep) -> LimitStep:
    """A message the budget wrote, recorded as a note.

    The budget's own words, under a kind that cannot be mistaken for a result
    or for the agent's answer.
    """
    if isinstance(record, ToolResultStep):
        return LimitStep(detail=f"{record.name}: {record.content}"[:MAX_RESULT_CHARS])
    return LimitStep(detail=record.content[:MAX_ANSWER_CHARS])


def build_loop_agent(model: BaseChatModel, tools: Sequence[BaseTool], *, charter: str,
                     schema: type[BaseModel],
                     max_tool_calls: int = DEFAULT_MAX_STEPS,
                     ctx_per_slot: int | None = None,
                     max_tokens: int = DEFAULT_MAX_TOKENS,
                     on_token: TokenSink | None = None) -> CompiledStateGraph:
    """One agent: a charter, native tool calling, the budgets, a typed report.

    The call budget is exact: max_tool_calls investigation calls, then the
    report, which is never counted against it. If the loop ends without a
    report, _report asks for the artifact over the transcript instead. Either
    way a run ends with a report or an error. With ctx_per_slot the context
    budget watches the slot as well, holding back what one call may produce;
    without it, nothing does.

    With on_token the run is watched as it happens: the sink is told when each
    model call starts and finishes, and is given its output as it arrives. A
    stream may report no usage, so the context budget then measures the
    transcript itself. Without a sink nothing streams and nothing is estimated:
    the model is called as it always was.
    """
    names = [tool.name for tool in tools]
    middleware: list[AgentMiddleware[Any, Any, Any]] = [
        InvestigationBudgetMiddleware(names, max_tool_calls)]
    if ctx_per_slot is not None:
        # The report's own output, plus the one result a call may still produce.
        reserve = max_tokens + int(ctx_per_slot * RESULT_SHARE) + SLACK_TOKENS
        middleware.append(ContextBudgetMiddleware(
            ctx_per_slot, names, reserve_tokens=reserve,
            overhead_tokens=prompt_tokens(charter, tools, schema),
            estimate=on_token is not None))
    if on_token is not None:
        middleware += [ModelCallMiddleware(on_token), StreamUsageMiddleware()]
    return create_agent(
        model,
        list(tools),
        system_prompt=charter,
        response_format=ToolStrategy(schema),
        middleware=middleware,
    )


def build_agent(model: BaseChatModel, tools: Sequence[BaseTool], *,
                max_tool_calls: int = DEFAULT_MAX_STEPS,
                ctx_per_slot: int | None = None,
                max_tokens: int = DEFAULT_MAX_TOKENS) -> CompiledStateGraph:
    """The read-only investigator's harness."""
    return build_loop_agent(model, tools, charter=CHARTER, schema=Artifact,
                            max_tool_calls=max_tool_calls, ctx_per_slot=ctx_per_slot,
                            max_tokens=max_tokens)


def _recursion_limit(agent: CompiledStateGraph, max_tool_calls: int) -> int:
    """How many supersteps one run may take before the graph is stopped.

    Counted from the compiled graph rather than assumed: one model call runs the
    model and every middleware hook around it, and one tool execution is a
    superstep more. A run that spends its whole budget, is refused once and then
    reports needs N + 2 calls and N tool executions; the last 4 are headroom. A
    loop that never calls a tool hits the limit and is reported as max_steps
    rather than running forever.

    The count is not a constant, and that is the point. Adding the context
    budget put two more hook nodes around every call, and a limit written for
    the bare loop's two supersteps stopped a full-budget run between a tool call
    and its result - before the model could report.
    """
    nodes = agent.get_graph().nodes
    per_call = sum(1 for name in nodes if name not in {"__start__", "__end__", "tools"})
    return (max_tool_calls + 2) * per_call + max_tool_calls + 4


def _answerable(transcript: Sequence[BaseMessage]) -> list[BaseMessage]:
    """The transcript with every tool call answered, so a model will accept it.

    A run cut off between a tool call and its result - by the backstop, by an
    interruption - leaves an assistant message whose tool calls nothing answers,
    and llama-server refuses that conversation outright: "Cannot continue an
    assistant message that contains tool calls". The fallback reporter exists for
    exactly those runs, so it tells the model what happened to each unanswered
    call instead of sending a conversation no model can read.
    """
    answered = {message.tool_call_id for message in transcript
                if isinstance(message, ToolMessage)}
    out: list[BaseMessage] = []
    for message in transcript:
        out.append(message)
        for call in getattr(message, "tool_calls", None) or []:
            if call["id"] not in answered:
                out.append(ToolMessage(
                    content="not run: the run stopped before this tool call",
                    tool_call_id=call["id"], name=call.get("name"), status="error"))
    return out


async def _report(model: BaseChatModel, transcript: Sequence[BaseMessage], *,
                  charter: str, schema: type[BaseModel], instruction: str,
                  on_token: TokenSink | None = None) -> BaseModel | None:
    """Ask the model for the artifact over the transcript it already has.

    Same schema, same validator: the fallback cannot produce a weaker answer
    than the loop would have. Failures propagate; the caller classifies them.

    This is a model call too, and as silent as any other, so a sink is told
    when it starts and when it is over. What it produces is not streamed - the
    structured-output runnable returns the artifact whole - and is given to the
    sink as the one piece it is, so a screen is shown the report whichever path
    produced it.
    """
    history = [m for m in _answerable(transcript) if getattr(m, "type", "") != "system"]
    reporter = model.with_structured_output(schema, method="function_calling")
    await emit(on_token, CallStarted())
    try:
        artifact = await reporter.ainvoke([
            SystemMessage(content=charter + instruction),
            *history,
        ])
        if isinstance(artifact, schema):
            await emit(on_token, Token(text=artifact.model_dump_json(), tool=schema.__name__))
    finally:
        await emit(on_token, CallFinished())
    return artifact if isinstance(artifact, schema) else None


async def run_loop(model: BaseChatModel, task: str, *, tools: Sequence[BaseTool], charter: str,
                   schema: type[BaseModel], instruction: str = REPORT_INSTRUCTION,
                   max_tool_calls: int = DEFAULT_MAX_STEPS,
                   on_step: StepSink | None = None,
                   on_token: TokenSink | None = None,
                   trajectory: TrajectoryWriter | None = None,
                   ctx_per_slot: int | None = None,
                   max_tokens: int = DEFAULT_MAX_TOKENS) -> LoopResult:
    """Run one loop until it reports, runs out of budget, or fails.

    With a trajectory the run is recorded as it happens: the header before the
    first model call, every message the loop sees, and an end entry on every
    exit - including the ones that raise - so a reader gets the run whether it
    finished or not.

    on_step is given the journal of the run, one entry per message. on_token is
    given the model as it works - when a call starts, what it produces as it
    arrives, when it is over - and nothing it is given is recorded: a token is
    for a screen. A sink that raises ends the run as an error, whichever sink
    it is, because a display that failed is a failure of the caller.
    """
    if trajectory is not None:
        await trajectory.start(charter=charter, tools=tools, max_tool_calls=max_tool_calls,
                               max_tokens=max_tokens)
    try:
        result = await _loop(model, task, tools=tools, charter=charter, schema=schema,
                             instruction=instruction, max_tool_calls=max_tool_calls,
                             on_step=on_step, on_token=on_token, trajectory=trajectory,
                             ctx_per_slot=ctx_per_slot, max_tokens=max_tokens)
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
                schema: type[BaseModel], instruction: str,
                max_tool_calls: int,
                on_step: StepSink | None,
                on_token: TokenSink | None,
                trajectory: TrajectoryWriter | None,
                ctx_per_slot: int | None,
                max_tokens: int) -> LoopResult:
    names = {tool.name for tool in tools}

    # The calls the current model call has named, so each name is sent once.
    # The notice that the next call has started clears them.
    named: dict[int, str] = {}

    async def tokens(event: StreamEvent) -> None:
        if isinstance(event, CallStarted):
            named.clear()
        await emit(on_token, event)

    sink = tokens if on_token is not None else None
    agent = build_loop_agent(model, tools, charter=charter, schema=schema,
                             max_tool_calls=max_tool_calls, ctx_per_slot=ctx_per_slot,
                             max_tokens=max_tokens, on_token=sink)
    held = CONTENT_TOOLS & names

    steps: list[StepRecord] = []
    transcript: list[AnyMessage] = []
    structured: BaseModel | None = None
    seen = 0
    exhausted = False
    attempted = 0  # investigation calls the model asked for, run or refused

    try:
        async for item in agent.astream(
            {"messages": [HumanMessage(content=task)]},
            stream_mode=["values", "messages"] if sink is not None else "values",
            config={"recursion_limit": _recursion_limit(agent, max_tool_calls)},
        ):
            state = item
            if sink is not None:
                mode, data = item
                if mode == "messages":
                    # The mode carries what the nodes wrote, not only the model:
                    # a tool result has no token, and a note the harness wrote is
                    # the harness's rather than the model's.
                    chunk, _ = data
                    if (isinstance(chunk, (AIMessage, AIMessageChunk))
                            and getattr(chunk, "name", None) != HARNESS_NOTE):
                        for token in pieces(chunk, named, held):
                            await emit(sink, token)
                    continue
                # With two modes every event is a (mode, data) pair, and a
                # values event's data is the state one mode yields whole.
                state = cast(dict[str, Any], data)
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
                    attempted += sum(1 for tool in record.tools if tool.name in names)
                elif isinstance(record, ToolResultStep) and _was_refused(
                        message, record, attempted, max_tool_calls):
                    record = _budget_note(record)
                elif isinstance(record, AnswerStep) and getattr(message, "name", None) == HARNESS_NOTE:
                    record = _budget_note(record)
                steps.append(record)
                await emit(on_step, record)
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
                                     instruction=instruction, on_token=sink)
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
                    on_token: TokenSink | None = None,
                    trajectory: TrajectoryWriter | None = None,
                    ctx_per_slot: int | None = None,
                    max_tokens: int = DEFAULT_MAX_TOKENS,
                    deny: Sequence[str] = ()) -> AgentRun:
    """Investigate, then report. The report is structured; the investigation is not.

    ctx_per_slot sizes the run to its slot: it caps what one tool result may
    return and turns on the context budget. A caller with no slot to size
    against gets the largest result the tools allow and no context budget.
    max_tokens is what one call may produce, and so what the context budget
    holds back for the report. on_step and on_token are the two things a caller
    is shown: what the run did, and what the model is doing.

    deny names repo-relative paths this run may not read at all, on top of the
    ones every run is denied: an evaluation withholds the answer key it
    measures against, because a key the agent can open is not a key.
    """
    budget = result_budget_bytes(ctx_per_slot) if ctx_per_slot is not None else MAX_READ_BYTES
    result = await run_loop(model, task, tools=repo_tools(root, result_budget=budget, deny=deny),
                            charter=CHARTER, schema=Artifact, max_tool_calls=max_steps,
                            on_step=on_step, on_token=on_token, trajectory=trajectory,
                            ctx_per_slot=ctx_per_slot, max_tokens=max_tokens)
    artifact = result.artifact if isinstance(result.artifact, Artifact) else None
    return AgentRun(task=task, steps=result.steps, artifact=artifact,
                    stopped=result.stopped, error=result.error)
