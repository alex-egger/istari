"""The agent loop: journal, budget, structured report, and the validator.

The model is scripted; the loop, the tools and the validator are the real ones.
"""

from __future__ import annotations

from pathlib import Path

from fake_chat import ScriptedChatModel, artifact_call, tool_call
from langchain_core.messages import AIMessage

from istari.agent.react import run_agent
from istari.agent.schema import (
    AnswerStep,
    Artifact,
    LimitStep,
    ToolCallStep,
    ToolResultStep,
)
from istari.agent.validate import validate_artifact


def _repo(tmp_path: Path) -> Path:
    (tmp_path / "notes.md").write_text("the answer is 42\n", encoding="utf-8")
    return tmp_path


def _artifact_args(path: str = "notes.md") -> dict:
    return {"summary": "The file says the answer is 42.",
            "files_touched": [path], "risks": ["none"], "confidence": 0.9}


def _read(path: str = "notes.md", call_id: str = "call_read") -> dict:
    return tool_call("read_file", {"path": path}, call_id)


async def test_agent_reports_through_the_schema_tool(tmp_path: Path) -> None:
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[_read()]),
        AIMessage(content="", tool_calls=[artifact_call(_artifact_args())]),
    ])

    run = await run_agent(model, "what does notes.md say?", _repo(tmp_path), max_steps=4)

    assert run.stopped == "answered"
    assert isinstance(run.artifact, Artifact)
    assert run.artifact.files_touched == ["notes.md"]
    assert validate_artifact(run.artifact, tmp_path).passed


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


async def test_a_report_call_over_the_budget_is_still_parsed(tmp_path: Path) -> None:
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[_read(call_id="c1")]),
        AIMessage(content="", tool_calls=[artifact_call(_artifact_args())]),
    ])

    run = await run_agent(model, "what does notes.md say?", _repo(tmp_path), max_steps=1)

    assert run.stopped == "answered"
    assert run.artifact is not None
    assert len(model.calls) == 2, "the harness parses the report before the limiter runs"
    assert [step for step in run.steps if isinstance(step, LimitStep)], \
        "the budget was still exceeded, and the journal says so"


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


# ---------- the validator decides, the model only proposes ----------


def test_validator_rejects_a_hallucinated_path(tmp_path: Path) -> None:
    artifact = Artifact(summary="x", files_touched=["nope.py"], risks=[], confidence=0.5)

    verdict = validate_artifact(artifact, tmp_path)

    assert not verdict.passed
    assert [f.name for f in verdict.findings if not f.passed] == ["files_exist"]


def test_validator_rejects_a_path_outside_the_root(tmp_path: Path) -> None:
    artifact = Artifact(summary="x", files_touched=["../../etc/passwd"], risks=[], confidence=0.5)

    verdict = validate_artifact(artifact, tmp_path)

    assert not verdict.passed
    assert any(f.name == "paths_inside_root" and not f.passed for f in verdict.findings)


def test_validator_accepts_a_real_path(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x", encoding="utf-8")
    artifact = Artifact(summary="x", files_touched=["a.py"], risks=[], confidence=0.5)

    assert validate_artifact(artifact, tmp_path).passed


def test_validator_reports_a_missing_artifact(tmp_path: Path) -> None:
    verdict = validate_artifact(None, tmp_path)

    assert not verdict.passed
    assert verdict.findings[0].name == "produced"
