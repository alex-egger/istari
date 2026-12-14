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
from collections.abc import Awaitable, Callable, Iterable, Sequence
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
    InvalidToolCall,
    SystemMessage,
    ToolCall,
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
    ContextReading,
    InvestigationBudgetMiddleware,
    is_checkpoint_stop,
    is_context_refusal,
    prompt_tokens,
    transcript_tokens,
)
from .charter import CHARTER, CHECKPOINT_INSTRUCTION, REPORT_INSTRUCTION
from .grounding import payload, proved_paths
from .schema import (
    AgentRun,
    AnswerStep,
    Artifact,
    CheckpointSummary,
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

MAX_SEGMENTS: Final[int] = 3
"""How many contexts one run may be given.

A run that would not fit in one slot is carried into a second, and a third. The
fourth would be a summary of summaries, which is where a small model's account
of what it found stops being worth a model call; past this the run behaves as it
always did, and is refused when its slot is full.
"""

CHECKPOINT_NOTE: Final[str] = "checkpoint"
"""The name on the message one segment carries into the next."""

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


def describe(message: BaseMessage, root: Path | None = None) -> StepRecord | None:
    """Journal entry for one message, or None for messages that carry no action.

    The entry is what a run record, a terminal and a journal all show, so it is
    redacted here rather than in each of them: content read from a secrets file
    is withheld from the record and from the screen, not only from the
    trajectory. root is the repository the run works in, when the caller knows
    it: a call's path is then judged as it resolves there, so a write through
    an ordinary-looking alias to a secrets file is withheld as the secrets file
    itself would be. What was withheld is named on the step, and so are the paths the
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
                args, withheld = redact_tool_args(dict(call.get("args") or {}), root=root)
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


def _reserve(ctx_per_slot: int, max_tokens: int) -> int:
    """What a run holds back for the call after next: its output, one more result, slack."""
    return max_tokens + int(ctx_per_slot * RESULT_SHARE) + SLACK_TOKENS


def build_loop_agent(model: BaseChatModel, tools: Sequence[BaseTool], *, charter: str,
                     schema: type[BaseModel],
                     max_tool_calls: int = DEFAULT_MAX_STEPS,
                     ctx_per_slot: int | None = None,
                     max_tokens: int = DEFAULT_MAX_TOKENS,
                     on_token: TokenSink | None = None,
                     investigation: InvestigationBudgetMiddleware | None = None,
                     context: ContextBudgetMiddleware | None = None) -> CompiledStateGraph:
    """One agent: a charter, native tool calling, the budgets, a typed report.

    The call budget is exact: max_tool_calls investigation calls, then the
    report, which is never counted against it. If the loop ends without a
    report, _report asks for the artifact over the transcript instead. Either
    way a run ends with a report or an error. With ctx_per_slot the context
    budget watches the slot as well, holding back what one call may produce;
    without it, nothing does.

    With on_token the run is watched as it happens: the sink is told when each
    model call starts and finishes, and is given its output as it arrives.
    Without a sink nothing streams, and the model is called as it always was.
    Either way a call that reports no usage leaves the context budget on its
    own measurement of the transcript.

    investigation and context are budgets a caller already owns - a run that
    spans several contexts shares one call budget and gives each context its own
    - and replace the ones this would otherwise build. A context budget given
    here is used whatever ctx_per_slot says, because its owner has sized it.
    """
    names = [tool.name for tool in tools]
    middleware: list[AgentMiddleware[Any, Any, Any]] = [
        investigation or InvestigationBudgetMiddleware(names, max_tool_calls)]
    if context is None and ctx_per_slot is not None:
        context = ContextBudgetMiddleware(
            ctx_per_slot, names, reserve_tokens=_reserve(ctx_per_slot, max_tokens),
            overhead_tokens=prompt_tokens(charter, tools, schema))
    if context is not None:
        middleware.append(context)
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


def _asked(message: BaseMessage) -> list[ToolCall | InvalidToolCall]:
    """Every tool call a message carries: the ones that parsed, and the ones that did not.

    A call the model's output cap cut off arrives as an invalid tool call - half
    its arguments, no JSON - and the request still sends it. A transcript that
    leaves one unanswered is one no model will accept, and a reporter asked to
    continue a message that ends in one is refused outright.
    """
    return [*(getattr(message, "tool_calls", None) or []),
            *(getattr(message, "invalid_tool_calls", None) or [])]


def _answerable(transcript: Sequence[BaseMessage]) -> list[BaseMessage]:
    """The transcript with every tool call answered, so a model will accept it.

    A run cut off between a tool call and its result - by the backstop, by an
    interruption, by an output cap that stopped the report half way through its
    arguments - leaves an assistant message whose tool calls nothing answers,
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
        for call in _asked(message):
            if call.get("id") not in answered:
                out.append(ToolMessage(
                    content="not run: the run stopped before this tool call",
                    tool_call_id=str(call.get("id")), name=call.get("name"), status="error"))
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
                   max_tokens: int = DEFAULT_MAX_TOKENS,
                   checkpoint: bool = False,
                   root: Path | None = None) -> LoopResult:
    """Run one loop until it reports, runs out of budget, or fails.

    With checkpoint a run whose slot is nearly full is carried into a new
    context rather than refused: the segment is summarised in one model call,
    and the next starts with the task and that summary. At most three segments;
    a run with no slot to measure against is one.

    With a trajectory the run is recorded as it happens: the header before the
    first model call, every message the loop sees, and an end entry on every
    exit - including the ones that raise - so a reader gets the run whether it
    finished or not.

    on_step is given the journal of the run, one entry per message. on_token is
    given the model as it works - when a call starts, what it produces as it
    arrives, when it is over - and nothing it is given is recorded: a token is
    for a screen. A sink that raises ends the run as an error, whichever sink
    it is, because a display that failed is a failure of the caller.

    root is the repository the tools work in, when there is one: it is what a
    tool call's path is resolved against before the record decides whether to
    withhold what the call carried.
    """
    if trajectory is not None:
        await trajectory.start(charter=charter, tools=tools, max_tool_calls=max_tool_calls,
                               max_tokens=max_tokens, checkpoint=checkpoint)
    try:
        result = await _loop(model, task, tools=tools, charter=charter, schema=schema,
                             instruction=instruction, max_tool_calls=max_tool_calls,
                             on_step=on_step, on_token=on_token, trajectory=trajectory,
                             ctx_per_slot=ctx_per_slot, max_tokens=max_tokens,
                             checkpoint=checkpoint, root=root)
    except BaseException as exc:
        if trajectory is not None:
            trajectory.finish_now(stopped="error", error=f"{type(exc).__name__}: {exc}",
                                  artifact=None)
        raise
    if trajectory is not None:
        await trajectory.finish(stopped=result.stopped, error=result.error,
                                artifact=result.artifact)
    return result


@dataclass(slots=True)
class _Segment:
    """What one context's worth of a run produced."""

    steps: list[StepRecord]
    transcript: list[AnyMessage]
    artifact: BaseModel | None
    exhausted: bool
    failure: str | None
    overflow: bool
    attempted: int


async def _segment(agent: CompiledStateGraph, first: Sequence[BaseMessage], *,
                   schema: type[BaseModel], sink: TokenSink | None, on_step: StepSink | None,
                   trajectory: TrajectoryWriter | None, written: int,
                   names: frozenset[str], held: frozenset[str], named: dict[int, str],
                   budget: int, attempted: int, limit: int,
                   root: Path | None = None) -> _Segment:
    """Run one agent over the messages it starts with, and journal what it does.

    budget is the run's whole tool-call budget and attempted what it has asked
    for so far, both across segments: a refusal is recognised by the count, and
    a count that restarted in a new context would make a spent budget look
    fresh. A call a segment ended before it ran is taken back off the count,
    because the budget was never asked for it. written is how many messages
    earlier segments already put in the trajectory, so the indexes in the file
    run on rather than starting again.
    """
    steps: list[StepRecord] = []
    transcript: list[AnyMessage] = []
    structured: BaseModel | None = None
    seen = 0
    exhausted = False

    try:
        async for item in agent.astream(
            {"messages": list(first)},
            stream_mode=["values", "messages"] if sink is not None else "values",
            config={"recursion_limit": limit},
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
                    await trajectory.message(written + seen + offset, message)
                record = describe(message, root=root)
                if record is None:
                    continue
                if isinstance(record, ToolCallStep):
                    attempted += sum(1 for tool in record.tools if tool.name in names)
                elif isinstance(record, ToolResultStep) and is_checkpoint_stop(message):
                    # The segment ended before this call ran. The budget was
                    # never asked for it, so leaving it in the count would make
                    # a budget that still has room look spent in the next
                    # context, and a tool that fails there look like a refusal.
                    attempted -= 1
                    record = _budget_note(record)
                elif isinstance(record, ToolResultStep) and _was_refused(
                        message, record, attempted, budget):
                    record = _budget_note(record)
                elif isinstance(record, AnswerStep) and getattr(message, "name", None) == HARNESS_NOTE:
                    record = _budget_note(record)
                steps.append(record)
                await emit(on_step, record)
            seen = len(transcript)
    except GraphRecursionError:
        exhausted = True
    except Exception as exc:  # noqa: BLE001 - a transport failure is not a capability verdict
        return _Segment(steps=steps, transcript=transcript, artifact=None, exhausted=exhausted,
                        failure=f"{type(exc).__name__}: {exc}", overflow=_is_context_overflow(exc),
                        attempted=attempted)
    return _Segment(steps=steps, transcript=transcript, artifact=structured, exhausted=exhausted,
                    failure=None, overflow=False, attempted=attempted)


def _one_line(exc: BaseException, limit: int = 200) -> str:
    """An exception as one line of record-sized text: a server's message is neither."""
    return " ".join(f"{type(exc).__name__}: {exc}".split())[:limit]


def _proved(steps: Iterable[StepRecord]) -> list[str]:
    """Every path the run's results prove it opened, listed or matched, in the order first seen."""
    paths: dict[str, None] = {}
    for step in steps:
        if isinstance(step, ToolResultStep):
            paths.update(dict.fromkeys(step.paths))
    return list(paths)


async def _summarise(model: BaseChatModel, transcript: Sequence[BaseMessage], *,
                     charter: str,
                     on_token: TokenSink | None) -> tuple[CheckpointSummary | None, str | None]:
    """What one segment found, in one model call; None, and why, when the model could not say.

    A summary that does not fit the slot the segment filled, or a model that
    will not produce the schema, is not the end of the run: the harness carries
    what it knows instead, and says so. The call reads the segment through
    _answerable, so a segment cut between a tool call and its result is still a
    conversation a model will accept.
    """
    history = [m for m in _answerable(transcript) if getattr(m, "type", "") != "system"]
    summariser = model.with_structured_output(CheckpointSummary, method="function_calling")
    await emit(on_token, CallStarted())
    try:
        summary = await summariser.ainvoke([
            SystemMessage(content=charter + CHECKPOINT_INSTRUCTION),
            *history,
        ])
        if isinstance(summary, CheckpointSummary):
            await emit(on_token, Token(text=summary.model_dump_json(),
                                       tool=CheckpointSummary.__name__))
            return summary, None
        return None, "the model returned no summary"
    except Exception as exc:  # noqa: BLE001 - a summary that failed is carried around, not raised
        return None, _one_line(exc)
    finally:
        await emit(on_token, CallFinished())


def _carried(summary: CheckpointSummary | None, failure: str | None, *,
             paths: Sequence[str], spent: int, left: int,
             steps: Sequence[StepRecord]) -> HumanMessage:
    """What the next segment starts with, after the task: the summary, and what the harness knows.

    The paths matter most. The next segment cannot see the reads that proved
    them, and the run's steps still do: a path the model is not told about is a
    path it cannot cite.
    """
    lines = ["Harness checkpoint: this run has moved to a new context, because the old one no "
             "longer fit. What follows was carried forward from it.", ""]
    if summary is not None:
        lines.append(summary.model_dump_json(indent=2))
    else:
        results = [step for step in steps if isinstance(step, ToolResultStep)
                   and not step.outcome.startswith("error")]
        asked = [record for step in steps if isinstance(step, ToolCallStep) for record in step.tools]
        lines.append(f"The model could not summarise the segment ({failure}). "
                     "What the harness knows:")
        lines.append(f"  last result: {results[-1].name} · {results[-1].outcome}" if results
                     else "  no tool result yet")
        if asked:
            lines.append(f"  about to call: {asked[-1].name} "
                         f"{json.dumps(asked[-1].args, ensure_ascii=False)}")
    lines += ["",
              f"Paths opened so far, which you may cite: {', '.join(paths) or 'none'}",
              f"Tool calls spent: {spent}. Calls left: {left}.",
              "Continue from here. Read again only what the findings above do not already cover."]
    return HumanMessage(content="\n".join(lines), name=CHECKPOINT_NOTE)


async def _loop(model: BaseChatModel, task: str, *, tools: Sequence[BaseTool], charter: str,
                schema: type[BaseModel], instruction: str,
                max_tool_calls: int,
                on_step: StepSink | None,
                on_token: TokenSink | None,
                trajectory: TrajectoryWriter | None,
                ctx_per_slot: int | None,
                max_tokens: int,
                checkpoint: bool,
                root: Path | None = None) -> LoopResult:
    names = {tool.name for tool in tools}
    held = CONTENT_TOOLS & names

    # The calls the current model call has named, so each name is sent once.
    # The notice that the next call has started clears them.
    named: dict[int, str] = {}

    async def tokens(event: StreamEvent) -> None:
        if isinstance(event, CallStarted):
            named.clear()
        await emit(on_token, event)

    sink = tokens if on_token is not None else None
    # One call budget for the whole run, whatever context it is in: a call spent
    # in the first segment is still spent in the last.
    investigation = InvestigationBudgetMiddleware(names, max_tool_calls)
    # A checkpoint needs a slot to measure against, so a run with no slot is one segment.
    segments = MAX_SEGMENTS if checkpoint and ctx_per_slot is not None else 1
    overhead = prompt_tokens(charter, tools, schema) if ctx_per_slot is not None else 0

    steps: list[StepRecord] = []
    first: list[BaseMessage] = [HumanMessage(content=task)]
    written = 0
    attempted = 0
    segment = _Segment(steps=[], transcript=[], artifact=None, exhausted=False, failure=None,
                       overflow=False, attempted=0)

    for number in range(1, segments + 1):
        context: ContextBudgetMiddleware | None = None
        if ctx_per_slot is not None:
            context = ContextBudgetMiddleware(
                ctx_per_slot, names, reserve_tokens=_reserve(ctx_per_slot, max_tokens),
                overhead_tokens=overhead,
                # What the summary call needs below the reserve: its output cap,
                # the same cap every call has, and slack. The last segment has
                # no line: past it the run is refused as it always was.
                checkpoint_tokens=max_tokens + SLACK_TOKENS if number < segments else None,
                # A run that cannot call a tool again has nothing to carry: it
                # reports from the evidence still in this context.
                can_checkpoint=lambda: investigation.left > 0)
        agent = build_loop_agent(model, tools, charter=charter, schema=schema,
                                 ctx_per_slot=ctx_per_slot, max_tokens=max_tokens, on_token=sink,
                                 investigation=investigation, context=context)
        segment = await _segment(agent, first, schema=schema, sink=sink, on_step=on_step,
                                 trajectory=trajectory, written=written, names=frozenset(names),
                                 held=held, named=named, budget=max_tool_calls,
                                 attempted=attempted, root=root,
                                 limit=_recursion_limit(agent, investigation.left))
        steps.extend(segment.steps)
        written += len(segment.transcript)
        attempted = segment.attempted
        if segment.failure is not None:
            return LoopResult(steps=steps, artifact=None,
                              stopped="context_exhausted" if segment.overflow else "error",
                              error=segment.failure)
        if segment.artifact is not None:
            return LoopResult(steps=steps, artifact=segment.artifact, stopped="answered",
                              error=None)
        if context is None or not context.checkpointed:
            break

        paths = _proved(steps)
        summary, failure = await _summarise(model, segment.transcript, charter=charter,
                                            on_token=sink)
        carried = _carried(summary, failure, paths=paths, spent=investigation.spent,
                           left=investigation.left, steps=segment.steps)
        note = LimitStep(detail=f"checkpoint: segment {number + 1}, {len(paths)} path(s) carried"
                                + (f"; summarised without the model: {failure}" if failure else ""))
        steps.append(note)
        await emit(on_step, note)
        if trajectory is not None:
            reading: ContextReading | None = context.checkpoint_reading
            before = (reading.used if reading is not None
                      else overhead + transcript_tokens(segment.transcript))
            await trajectory.checkpoint(
                segment=number, summary=summary, carried=paths, tokens_before=before,
                tokens_after=overhead + transcript_tokens([*first, carried]), error=failure)
        first = [HumanMessage(content=task), carried]

    fallback: BaseModel | None = None
    try:
        fallback = await _report(model, segment.transcript, charter=charter, schema=schema,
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
        await trajectory.message(written, AIMessage(
            content=fallback.model_dump_json(), name="fallback_report"))

    if structured is not None:
        return LoopResult(steps=steps, artifact=structured, stopped="answered", error=None)
    return LoopResult(steps=steps, artifact=None,
                      stopped="max_steps" if segment.exhausted else "unstructured", error=None)


async def run_agent(model: BaseChatModel, task: str, root: Path, *,
                    max_steps: int = DEFAULT_MAX_STEPS,
                    on_step: StepSink | None = None,
                    on_token: TokenSink | None = None,
                    trajectory: TrajectoryWriter | None = None,
                    ctx_per_slot: int | None = None,
                    max_tokens: int = DEFAULT_MAX_TOKENS,
                    deny: Sequence[str] = (), checkpoint: bool = False) -> AgentRun:
    """Investigate, then report. The report is structured; the investigation is not.

    ctx_per_slot sizes the run to its slot: it caps what one tool result may
    return and turns on the context budget. A caller with no slot to size
    against gets the largest result the tools allow and no context budget.
    max_tokens is what one call may produce, and so what the context budget
    holds back for the report. on_step and on_token are the two things a caller
    is shown: what the run did, and what the model is doing. checkpoint lets a
    run that fills its slot continue in a new context, as run_loop describes.

    deny names repo-relative paths this run may not read at all, on top of the
    ones every run is denied: an evaluation withholds the answer key it
    measures against, because a key the agent can open is not a key.
    """
    budget = result_budget_bytes(ctx_per_slot) if ctx_per_slot is not None else MAX_READ_BYTES
    result = await run_loop(model, task, tools=repo_tools(root, result_budget=budget, deny=deny),
                            charter=CHARTER, schema=Artifact, max_tool_calls=max_steps,
                            on_step=on_step, on_token=on_token, trajectory=trajectory,
                            ctx_per_slot=ctx_per_slot, max_tokens=max_tokens,
                            checkpoint=checkpoint, root=root)
    artifact = result.artifact if isinstance(result.artifact, Artifact) else None
    return AgentRun(task=task, steps=result.steps, artifact=artifact,
                    stopped=result.stopped, error=result.error)
