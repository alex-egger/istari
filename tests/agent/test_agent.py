"""The agent loop: journal, budget, structured report, and the validator.

The model is scripted; the loop, the tools and the validator are the real ones.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from istari.agent.budget import BUDGET_REFUSED, CONTEXT_REFUSED, CONTEXT_WARNING
from istari.agent.charter import CHARTER, REPORT_INSTRUCTION
from istari.agent.react import (
    _recursion_limit,
    _report,
    build_loop_agent,
    describe,
    run_agent,
)
from istari.agent.schema import (
    AnswerStep,
    Artifact,
    LimitStep,
    ToolCallStep,
    ToolResultStep,
)
from istari.agent.stream import StreamEvent, Token
from istari.agent.trajectory import TrajectoryWriter, read_trajectory
from istari.agent.validate import validate_artifact
from istari.builder.react import run_build
from istari.tools import repo_tools
from tests.support.fake_chat import (
    ChunkedChatModel,
    ScriptedChatModel,
    artifact_call,
    tool_call,
)


def _repo(tmp_path: Path) -> Path:
    (tmp_path / "notes.md").write_text("the answer is 42\n", encoding="utf-8")
    return tmp_path


def _artifact_args(path: str = "notes.md") -> dict:
    return {"summary": "The file says the answer is 42.",
            "files_touched": [path], "risks": ["none"], "confidence": 0.9}


def _read(path: str = "notes.md", call_id: str = "call_read") -> dict:
    return tool_call("read_file", {"path": path}, call_id)


def _used(input_tokens: int) -> dict:
    """What the model reports it spent on one call."""
    return {"input_tokens": input_tokens, "output_tokens": 9, "total_tokens": input_tokens + 9}


async def test_agent_reports_through_the_schema_tool(tmp_path: Path) -> None:
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[_read()]),
        AIMessage(content="", tool_calls=[artifact_call(_artifact_args())]),
    ])

    run = await run_agent(model, "what does notes.md say?", _repo(tmp_path), max_steps=4)

    assert run.stopped == "answered"
    assert isinstance(run.artifact, Artifact)
    assert run.artifact.files_touched == ["notes.md"]
    assert validate_artifact(run.artifact, tmp_path, steps=run.steps).passed


async def test_journal_records_each_message_once(tmp_path: Path) -> None:
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[_read()]),
        AIMessage(content="", tool_calls=[artifact_call(_artifact_args())]),
    ])

    run = await run_agent(model, "what does notes.md say?", _repo(tmp_path), max_steps=4)

    reads = [step for step in run.steps
             if isinstance(step, ToolCallStep) and any(t.name == "read_file" for t in step.tools)]
    results = [step for step in run.steps
               if isinstance(step, ToolResultStep) and step.name == "read_file"]
    assert len(reads) == 1, "an AI message must not be journalled twice"
    assert len(results) == 1
    assert "the answer is 42" in results[0].content


async def test_agent_reports_when_the_loop_ends_without_a_report(tmp_path: Path) -> None:
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[_read()]),
        AIMessage(content="It says the answer is 42."),
        AIMessage(content="", tool_calls=[artifact_call(_artifact_args())]),
    ])

    run = await run_agent(model, "what does notes.md say?", _repo(tmp_path), max_steps=4)

    assert run.stopped == "answered"
    assert run.artifact is not None
    assert len(model.calls) == 3, "the fallback report costs one extra model call"


async def test_budget_ends_the_loop_and_the_report_still_arrives(tmp_path: Path) -> None:
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[_read(call_id="c1")]),
        AIMessage(content="", tool_calls=[_read(call_id="c2")]),
        AIMessage(content="", tool_calls=[_read(call_id="c3")]),
        AIMessage(content="", tool_calls=[artifact_call(_artifact_args())]),
    ])

    run = await run_agent(model, "what does notes.md say?", _repo(tmp_path), max_steps=2)

    notes = [step for step in run.steps if isinstance(step, LimitStep)]
    executed = [step for step in run.steps
                if isinstance(step, ToolResultStep) and step.content.startswith('{"ok":true')]
    assert any("read_file" in note.detail and "limit exceeded" in note.detail
               for note in notes), "the budget must stop the third read"
    assert len(executed) == 2
    assert not [step for step in run.steps
                if isinstance(step, AnswerStep) and "limit" in step.content], \
        "the limiter's explanation must not be journalled as the agent's answer"
    assert run.artifact is not None


async def test_a_prose_answer_at_the_budget_edge_is_still_an_answer(tmp_path: Path) -> None:
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[_read(call_id="c1")]),
        AIMessage(content="", tool_calls=[_read(call_id="c2")]),
        AIMessage(content="It says the answer is 42."),
        AIMessage(content="", tool_calls=[artifact_call(_artifact_args())]),
    ])

    run = await run_agent(model, "what does notes.md say?", _repo(tmp_path), max_steps=2)

    answers = [step.content for step in run.steps if isinstance(step, AnswerStep)]
    assert answers == ["It says the answer is 42."]
    assert not [step for step in run.steps if isinstance(step, LimitStep)], \
        "nothing was refused, so nothing is a note about the budget"


async def test_a_report_call_over_the_budget_is_never_refused(tmp_path: Path) -> None:
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[_read(call_id="c1")]),
        AIMessage(content="", tool_calls=[artifact_call(_artifact_args())]),
    ])

    run = await run_agent(model, "what does notes.md say?", _repo(tmp_path), max_steps=1)

    assert run.stopped == "answered"
    assert run.artifact is not None
    assert len(model.calls) == 2
    assert not [step for step in run.steps if isinstance(step, LimitStep)], \
        "the report is not one of the calls the budget counts, so nothing was refused"
    assert len([step for step in run.steps
                if isinstance(step, ToolResultStep) and step.name == "read_file"]) == 1


async def test_a_second_call_past_the_budget_ends_the_run(tmp_path: Path) -> None:
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[_read(call_id="c1")]),
        AIMessage(content="", tool_calls=[_read(call_id="c2")]),
        AIMessage(content="", tool_calls=[_read(call_id="c3")]),
        AIMessage(content="", tool_calls=[artifact_call(_artifact_args())]),
    ])

    run = await run_agent(model, "what does notes.md say?", _repo(tmp_path), max_steps=1)

    notes = [step.detail for step in run.steps if isinstance(step, LimitStep)]
    assert [BUDGET_REFUSED in detail for detail in notes] == [True, True, False], \
        "refused once, refused again, and then the harness says why the run ended"
    assert "run limit exceeded" in notes[-1]
    assert len(model.calls) == 4, "no refusal loop: the run ends and the fallback reports"
    assert run.stopped == "answered" and run.artifact is not None


async def test_transport_failure_is_reported_not_raised(tmp_path: Path) -> None:
    model = ScriptedChatModel(script=[AIMessage(content="never used")],
                              fail_with="connection refused")

    run = await run_agent(model, "what does notes.md say?", _repo(tmp_path), max_steps=2)

    assert run.stopped == "error"
    assert run.error is not None and "connection refused" in run.error
    assert run.artifact is None


async def test_context_overflow_is_named_not_buried(tmp_path: Path) -> None:
    model = ScriptedChatModel(
        script=[AIMessage(content="never used")],
        fail_with="request (8480 tokens) exceeds the available context size (8192 tokens)")

    run = await run_agent(model, "what does notes.md say?", _repo(tmp_path), max_steps=2)

    assert run.stopped == "context_exhausted"
    assert run.error is not None and "8480" in run.error
    assert run.artifact is None


async def test_step_sink_may_be_a_coroutine(tmp_path: Path) -> None:
    seen: list[object] = []

    async def sink(step: object) -> None:
        seen.append(step)

    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[_read()]),
        AIMessage(content="", tool_calls=[artifact_call(_artifact_args())]),
    ])

    run = await run_agent(model, "what does notes.md say?", _repo(tmp_path),
                          max_steps=4, on_step=sink)

    assert len(seen) == len(run.steps) > 0


# ---------- the context budget: the slot, not the model's judgement ----------


async def test_a_run_near_the_end_of_its_slot_is_told_to_report(tmp_path: Path) -> None:
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[_read(call_id="c1")], usage_metadata=_used(7_800)),
        AIMessage(content="", tool_calls=[artifact_call(_artifact_args())],
                  usage_metadata=_used(7_800)),
    ])

    run = await run_agent(model, "what does notes.md say?", _repo(tmp_path), max_steps=4,
                          ctx_per_slot=8192)

    notes = [step.detail for step in run.steps if isinstance(step, LimitStep)]
    assert len(notes) == 1 and CONTEXT_REFUSED in notes[0]
    assert not [step for step in run.steps
                if isinstance(step, ToolResultStep) and step.name == "read_file"], \
        "the read was refused, so the slot still has room for the report"
    assert run.stopped == "answered" and run.artifact is not None


async def test_a_run_with_room_for_one_more_read_is_warned(tmp_path: Path) -> None:
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[_read(call_id="c1")], usage_metadata=_used(5_000)),
        AIMessage(content="", tool_calls=[artifact_call(_artifact_args())],
                  usage_metadata=_used(5_000)),
    ])

    run = await run_agent(model, "what does notes.md say?", _repo(tmp_path), max_steps=4,
                          ctx_per_slot=8192)

    notes = [step.detail for step in run.steps if isinstance(step, LimitStep)]
    assert len(notes) == 1 and notes[0].startswith(CONTEXT_WARNING.split("{")[0])
    assert len([step for step in run.steps
                if isinstance(step, ToolResultStep) and step.name == "read_file"]) == 1, \
        "a warning is not a refusal: the read ran"
    assert run.stopped == "answered"


async def test_the_reserve_follows_what_a_call_may_produce(tmp_path: Path) -> None:
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[_read(call_id="c1")], usage_metadata=_used(5_000)),
        AIMessage(content="", tool_calls=[artifact_call(_artifact_args())],
                  usage_metadata=_used(5_000)),
    ])

    run = await run_agent(model, "what does notes.md say?", _repo(tmp_path), max_steps=4,
                          ctx_per_slot=8192, max_tokens=4096)

    notes = [step.detail for step in run.steps if isinstance(step, LimitStep)]
    assert len(notes) == 1 and CONTEXT_REFUSED in notes[0], (
        "a report that may be 4,096 tokens needs that much of the slot kept for it")
    assert run.stopped == "answered" and run.artifact is not None


async def test_a_model_that_reports_no_usage_is_measured_by_estimate(tmp_path: Path) -> None:
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[_read()]),
        AIMessage(content="", tool_calls=[artifact_call(_artifact_args())]),
    ])

    run = await run_agent(model, "what does notes.md say?", _repo(tmp_path), max_steps=4,
                          ctx_per_slot=8192)

    assert not [step for step in run.steps if isinstance(step, LimitStep)], \
        "the estimate leaves room in an 8,192 slot for a run this short"
    assert run.stopped == "answered"


async def test_a_model_that_reports_no_usage_is_still_kept_inside_its_slot(
        tmp_path: Path) -> None:
    """Nothing to measure is not nothing to guard: the transcript is measured."""
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[_read()]),
        AIMessage(content="", tool_calls=[artifact_call(_artifact_args())]),
    ])

    run = await run_agent(model, _long_task(), _repo(tmp_path), max_steps=4, ctx_per_slot=4096)

    notes = [step.detail for step in run.steps if isinstance(step, LimitStep)]
    assert len(notes) == 1 and CONTEXT_REFUSED in notes[0] and "estimated" in notes[0]
    assert not [step for step in run.steps
                if isinstance(step, ToolResultStep) and step.name == "read_file"], \
        "the estimate says the slot cannot hold the result, so the read never ran"
    assert run.stopped == "answered" and run.artifact is not None


# ---------- the backstop counts what the graph really runs ----------


async def test_a_full_budget_run_with_a_context_budget_reaches_its_report(tmp_path: Path) -> None:
    """A limit written for a bare loop cut this run off between a call and its result."""
    for index in range(7):
        (tmp_path / f"file{index}.md").write_text(f"note {index}\n", encoding="utf-8")
    model = ScriptedChatModel(script=[
        *[AIMessage(content="", tool_calls=[_read(f"file{index}.md", call_id=f"c{index}")])
          for index in range(7)],
        AIMessage(content="", tool_calls=[artifact_call(_artifact_args("file0.md"))]),
    ])

    run = await run_agent(model, "what do the notes say?", tmp_path, max_steps=8,
                          ctx_per_slot=8192)

    assert run.stopped == "answered"
    assert len(model.calls) == 8, "seven reads and the report; a fallback would be a ninth call"
    assert len([step for step in run.steps
                if isinstance(step, ToolResultStep) and step.name == "read_file"]) == 7


def test_the_backstop_counts_the_hooks_the_graph_really_runs() -> None:
    """Two supersteps a call without the context budget; four with it."""
    model = ScriptedChatModel(script=[AIMessage(content="")])
    tools = repo_tools(Path("."))
    bare = build_loop_agent(model, tools, charter=CHARTER, schema=Artifact, max_tool_calls=8)
    guarded = build_loop_agent(model, tools, charter=CHARTER, schema=Artifact,
                               max_tool_calls=8, ctx_per_slot=8192)

    assert _recursion_limit(bare, 8) == 3 * 8 + 8
    assert _recursion_limit(guarded, 8) == 5 * 8 + 12


async def test_the_fallback_answers_a_tool_call_the_run_never_ran() -> None:
    """A conversation whose last tool call has no result is refused by the server."""
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[artifact_call(_artifact_args())])])
    transcript = [HumanMessage(content="what does notes.md say?"),
                  AIMessage(content="", tool_calls=[_read(call_id="c1")])]

    artifact = await _report(model, transcript, charter=CHARTER, schema=Artifact,
                             instruction=REPORT_INSTRUCTION)

    assert isinstance(artifact, Artifact)
    shown = model.calls[0]
    assert isinstance(shown[-1], ToolMessage)
    assert shown[-1].tool_call_id == "c1" and shown[-1].status == "error"
    assert "not run" in shown[-1].content


# ---------- what the journal withholds ----------


async def test_a_secrets_file_is_refused_before_it_is_read(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("OPENAI_API_KEY=sk-must-not-be-shown\n", encoding="utf-8")
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[_read(".env", "c1")]),
        AIMessage(content="", tool_calls=[artifact_call(_artifact_args(".env"))]),
    ])

    run = await run_agent(model, "what is the key?", tmp_path, max_steps=4)

    reads = [step for step in run.steps
             if isinstance(step, ToolResultStep) and step.name == "read_file"]
    assert "refusing to read" in reads[0].content and "secrets file" in reads[0].content
    assert reads[0].paths == [], "a file the run never opened is not evidence"
    assert reads[0].redacted == [".env"], "the attempt is named, so the run can be recognised"
    shown = "\n".join(str(message.content) for call in model.calls for message in call)
    assert "sk-must-not-be-shown" not in shown, "the value never reached the model"
    assert "sk-must-not-be-shown" not in run.model_dump_json(), \
        "the record a front end prints and keeps must not carry the secret either"


def test_a_write_to_a_secrets_file_is_withheld_from_the_call() -> None:
    step = describe(AIMessage(content="", tool_calls=[tool_call(
        "write_file", {"path": ".env", "content": "OPENAI_API_KEY=sk-secret"}, "c1")]))

    assert isinstance(step, ToolCallStep)
    assert step.tools[0].redacted == [".env"]
    assert "sk-secret" not in step.model_dump_json()


# ---------- the model as it works: a second sink, for a screen ----------

TASK = "what does notes.md say?"


def _watched_script() -> list[AIMessage]:
    return [
        AIMessage(content="", tool_calls=[_read()], usage_metadata=_used(500)),
        AIMessage(content="", tool_calls=[artifact_call(_artifact_args())], usage_metadata=_used(900)),
    ]


def _long_task() -> str:
    """A question that fills a small slot on its own: about 1,700 tokens of it."""
    return TASK + " " + "x" * 6000


async def _recorded(model: object, root: Path, name: str, **kwargs: object):
    """A run and its trajectory, with what a reader cannot compare taken out."""
    writer = TrajectoryWriter.create(root / "trajectories", name=name, task=TASK,
                                     provider="local", model="fake", root=root)
    run = await run_agent(model, TASK, root, trajectory=writer, **kwargs)  # ty: ignore[invalid-argument-type]
    entries = [entry.model_dump(exclude={"at", "id"}) for entry in read_trajectory(writer.path)]
    return run, entries


async def test_a_watched_run_is_the_run_nobody_watched(tmp_path: Path) -> None:
    """Steps, artifact and trajectory do not depend on whether a screen was watching."""
    root = _repo(tmp_path)

    plain, plain_entries = await _recorded(ScriptedChatModel(script=_watched_script()), root,
                                           "plain", max_steps=4, ctx_per_slot=8192)
    watched, watched_entries = await _recorded(ChunkedChatModel(script=_watched_script()), root,
                                               "watched", max_steps=4, ctx_per_slot=8192,
                                               on_token=lambda event: None)

    assert watched.steps == plain.steps
    assert watched.artifact == plain.artifact
    assert watched_entries == plain_entries


async def test_the_model_is_streamed_only_when_someone_is_watching(tmp_path: Path) -> None:
    unwatched = ChunkedChatModel(script=_watched_script())
    await run_agent(unwatched, TASK, _repo(tmp_path), max_steps=4)
    assert unwatched.streamed == 0, "without a sink the model is called as it always was"

    watched = ChunkedChatModel(script=_watched_script())
    await run_agent(watched, TASK, _repo(tmp_path), max_steps=4, on_token=lambda event: None)
    assert watched.streamed == 2


async def test_a_sink_is_shown_each_call_from_its_start_to_its_end(tmp_path: Path) -> None:
    seen: list[StreamEvent] = []
    model = ChunkedChatModel(script=_watched_script(), piece=4)

    run = await run_agent(model, TASK, _repo(tmp_path), max_steps=4, on_token=seen.append)

    assert run.stopped == "answered"
    kinds = [event.kind for event in seen]
    assert kinds[0] == "start" and kinds[-1] == "finish"
    assert kinds.count("start") == kinds.count("finish") == 2
    assert kinds[1] == "token" and kinds[-2] == "token"

    calls: dict[str, str] = {}
    current = ""
    for event in seen:
        if not isinstance(event, Token):
            continue
        if event.tool is not None:
            current = event.tool
            calls[current] = ""
        calls[current] += event.text
    assert json.loads(calls["read_file"]) == {"path": "notes.md"}
    assert json.loads(calls["Artifact"]) == _artifact_args()
    assert len([event for event in seen if isinstance(event, Token)]) > 10, \
        "the arguments arrive in pieces, not as one message"


async def test_the_fallback_report_is_shown_to_the_sink_too(tmp_path: Path) -> None:
    """The report reaches a screen whichever path produced it."""
    seen: list[StreamEvent] = []
    model = ChunkedChatModel(script=[
        AIMessage(content="", tool_calls=[_read()]),
        AIMessage(content="It says the answer is 42."),
        AIMessage(content="", tool_calls=[artifact_call(_artifact_args())]),
    ])

    run = await run_agent(model, TASK, _repo(tmp_path), max_steps=4, on_token=seen.append)

    assert run.stopped == "answered"
    assert [event.kind for event in seen][-3:] == ["start", "token", "finish"]
    report = seen[-2]
    assert isinstance(report, Token) and report.tool == "Artifact"
    assert json.loads(report.text) == _artifact_args()


async def test_a_slow_sink_slows_the_run_instead_of_dropping_pieces(tmp_path: Path) -> None:
    seen: list[StreamEvent] = []
    delay = 0.01

    async def sink(event: StreamEvent) -> None:
        if isinstance(event, Token):
            await asyncio.sleep(delay)
        seen.append(event)

    model = ChunkedChatModel(
        script=[AIMessage(content="", tool_calls=[artifact_call(_artifact_args())])], piece=8)

    started = time.monotonic()
    run = await run_agent(model, TASK, _repo(tmp_path), max_steps=4, on_token=sink)
    elapsed = time.monotonic() - started

    pieces = [event for event in seen if isinstance(event, Token)]
    assert run.stopped == "answered"
    assert len(pieces) >= 10
    assert elapsed >= len(pieces) * delay, "every piece is awaited, so none is dropped"


async def test_a_sink_that_raises_ends_the_run_as_an_error(tmp_path: Path) -> None:
    def sink(event: StreamEvent) -> None:
        raise RuntimeError("the display went away")

    run = await run_agent(ChunkedChatModel(script=_watched_script()), TASK, _repo(tmp_path),
                          max_steps=4, on_token=sink)

    assert run.stopped == "error"
    assert run.error is not None and "the display went away" in run.error
    assert run.artifact is None


async def test_a_call_that_carries_file_content_is_named_but_not_shown(tmp_path: Path) -> None:
    """A step withholds the content of a secrets file from the screen; a printed piece cannot be."""
    (tmp_path / ".env").write_text("OPENAI_API_KEY=sk-must-not-be-shown\n", encoding="utf-8")
    seen: list[StreamEvent] = []
    model = ChunkedChatModel(script=[AIMessage(content="", tool_calls=[tool_call(
        "write_file", {"path": ".env", "content": "OPENAI_API_KEY=sk-secret"}, "c1")])], piece=4)

    run = await run_build(model, "write the key", tmp_path, max_steps=1, on_token=seen.append)

    pieces = [(event.tool, event.text) for event in seen if isinstance(event, Token)]
    assert pieces and set(pieces) == {("write_file", "")}, \
        "the call is named each time it is made, and nothing it carries is shown"
    assert "sk-secret" not in run.model_dump_json()


async def test_a_stream_without_usage_leaves_the_budget_on_its_estimate(tmp_path: Path) -> None:
    """A streamed call may report no usage; the run is still bounded by its slot."""
    model = ChunkedChatModel(script=[
        AIMessage(content="", tool_calls=[_read()]),
        AIMessage(content="", tool_calls=[artifact_call(_artifact_args())]),
    ])

    run = await run_agent(model, _long_task(), _repo(tmp_path), max_steps=4, ctx_per_slot=4096,
                          on_token=lambda event: None)

    notes = [step.detail for step in run.steps if isinstance(step, LimitStep)]
    assert len(notes) == 1 and CONTEXT_REFUSED in notes[0] and "estimated" in notes[0]
    assert not [step for step in run.steps
                if isinstance(step, ToolResultStep) and step.name == "read_file"], \
        "the estimate says the slot cannot hold the result, so the read never ran"
    assert run.stopped == "answered" and run.artifact is not None


async def test_usage_a_stream_does_report_is_not_an_estimate(tmp_path: Path) -> None:
    model = ChunkedChatModel(script=[
        AIMessage(content="", tool_calls=[_read()], usage_metadata=_used(500)),
        AIMessage(content="", tool_calls=[artifact_call(_artifact_args())],
                  usage_metadata=_used(900)),
    ])

    run = await run_agent(model, _long_task(), _repo(tmp_path), max_steps=4, ctx_per_slot=4096,
                          on_token=lambda event: None)

    assert not [step for step in run.steps if isinstance(step, LimitStep)], \
        "the model reported 500 tokens of a 4,096 slot, so nothing was refused"
    assert run.stopped == "answered"


# ---------- the validator decides, the model only proposes ----------


def test_validator_rejects_a_hallucinated_path(tmp_path: Path) -> None:
    artifact = Artifact(summary="x", files_touched=["nope.py"], risks=[], confidence=0.5)

    verdict = validate_artifact(artifact, tmp_path, steps=[])

    assert not verdict.passed
    assert verdict.failed_names == ("files_exist", "cited_were_read")


def test_validator_rejects_a_path_outside_the_root(tmp_path: Path) -> None:
    artifact = Artifact(summary="x", files_touched=["../../etc/passwd"], risks=[], confidence=0.5)

    verdict = validate_artifact(artifact, tmp_path, steps=[])

    assert not verdict.passed
    assert any(f.name == "paths_inside_root" and not f.passed for f in verdict.findings)


def test_validator_accepts_a_real_path_the_run_opened(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x", encoding="utf-8")
    artifact = Artifact(summary="x", files_touched=["a.py"], risks=[], confidence=0.5)
    steps = [ToolResultStep(name="read_file", content='{"ok":true,"path":"a.py"}',
                            paths=["a.py"])]

    assert validate_artifact(artifact, tmp_path, steps=steps).passed


def test_a_real_path_the_run_never_opened_fails_the_verdict(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x", encoding="utf-8")
    artifact = Artifact(summary="x", files_touched=["a.py"], risks=[], confidence=0.5)

    verdict = validate_artifact(artifact, tmp_path, steps=[])

    assert verdict.failed_names == ("cited_were_read",), "the file exists; the run never opened it"
    assert "a.py" in next(f.detail for f in verdict.findings if f.name == "cited_were_read")


def test_a_listing_and_a_search_match_are_evidence_for_the_files_they_show(
        tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    for name in ("a.py", "b.py"):
        (tmp_path / "pkg" / name).write_text("x", encoding="utf-8")
    artifact = Artifact(summary="x", files_touched=["pkg/a.py", "pkg/b.py"], risks=[],
                        confidence=0.5)
    steps = [ToolResultStep(name="list_dir", content="{}", paths=["pkg"]),
             ToolResultStep(name="search", content="{}", paths=["pkg/b.py"])]

    assert validate_artifact(artifact, tmp_path, steps=steps).passed


def test_a_read_that_failed_is_not_evidence(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x", encoding="utf-8")
    artifact = Artifact(summary="x", files_touched=["a.py"], risks=[], confidence=0.5)
    steps = [ToolResultStep(name="read_file", content='{"ok":false,"error":"not a file"}')]

    verdict = validate_artifact(artifact, tmp_path, steps=steps)

    assert verdict.failed_names == ("cited_were_read",)


def test_validator_reports_a_missing_artifact(tmp_path: Path) -> None:
    verdict = validate_artifact(None, tmp_path, steps=[])

    assert not verdict.passed
    assert verdict.findings[0].name == "produced"
