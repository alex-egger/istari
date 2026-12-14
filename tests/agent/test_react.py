"""The agent loop: the journal it keeps, the report it makes, and what ends it.

The model is scripted and the loop is the real one, so what is pinned is that
each message is journalled once, that a run which ends without a report gets
one, that a transport failure or a full context is named in the result rather
than raised, and that a secrets file reaches neither the model nor the record.
"""

from __future__ import annotations

from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from istari.agent.charter import CHARTER, REPORT_INSTRUCTION
from istari.agent.react import (
    _recursion_limit,
    _report,
    build_loop_agent,
    describe,
    run_agent,
)
from istari.agent.schema import Artifact, ToolCallStep, ToolResultStep
from istari.agent.validate import validate_artifact
from istari.tools import repo_tools
from tests.support.agent import artifact_args, read, repo
from tests.support.fake_chat import ScriptedChatModel, artifact_call, tool_call


async def test_agent_reports_through_the_schema_tool(tmp_path: Path) -> None:
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[read()]),
        AIMessage(content="", tool_calls=[artifact_call(artifact_args())]),
    ])

    run = await run_agent(model, "what does notes.md say?", repo(tmp_path), max_steps=4)

    assert run.stopped == "answered"
    assert isinstance(run.artifact, Artifact)
    assert run.artifact.files_touched == ["notes.md"]
    assert validate_artifact(run.artifact, tmp_path, steps=run.steps).passed


async def test_journal_records_each_message_once(tmp_path: Path) -> None:
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[read()]),
        AIMessage(content="", tool_calls=[artifact_call(artifact_args())]),
    ])

    run = await run_agent(model, "what does notes.md say?", repo(tmp_path), max_steps=4)

    reads = [step for step in run.steps
             if isinstance(step, ToolCallStep) and any(t.name == "read_file" for t in step.tools)]
    results = [step for step in run.steps
               if isinstance(step, ToolResultStep) and step.name == "read_file"]
    assert len(reads) == 1, "an AI message must not be journalled twice"
    assert len(results) == 1
    assert "the answer is 42" in results[0].content


async def test_agent_reports_when_the_loop_ends_without_a_report(tmp_path: Path) -> None:
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[read()]),
        AIMessage(content="It says the answer is 42."),
        AIMessage(content="", tool_calls=[artifact_call(artifact_args())]),
    ])

    run = await run_agent(model, "what does notes.md say?", repo(tmp_path), max_steps=4)

    assert run.stopped == "answered"
    assert run.artifact is not None
    assert len(model.calls) == 3, "the fallback report costs one extra model call"


async def test_transport_failure_is_reported_not_raised(tmp_path: Path) -> None:
    model = ScriptedChatModel(script=[AIMessage(content="never used")],
                              fail_with="connection refused")

    run = await run_agent(model, "what does notes.md say?", repo(tmp_path), max_steps=2)

    assert run.stopped == "error"
    assert run.error is not None and "connection refused" in run.error
    assert run.artifact is None


async def test_context_overflow_is_named_not_buried(tmp_path: Path) -> None:
    model = ScriptedChatModel(
        script=[AIMessage(content="never used")],
        fail_with="request (8480 tokens) exceeds the available context size (8192 tokens)")

    run = await run_agent(model, "what does notes.md say?", repo(tmp_path), max_steps=2)

    assert run.stopped == "context_exhausted"
    assert run.error is not None and "8480" in run.error
    assert run.artifact is None


async def test_step_sink_may_be_a_coroutine(tmp_path: Path) -> None:
    seen: list[object] = []

    async def sink(step: object) -> None:
        seen.append(step)

    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[read()]),
        AIMessage(content="", tool_calls=[artifact_call(artifact_args())]),
    ])

    run = await run_agent(model, "what does notes.md say?", repo(tmp_path),
                          max_steps=4, on_step=sink)

    assert len(seen) == len(run.steps) > 0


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
        AIMessage(content="", tool_calls=[artifact_call(artifact_args())])])
    transcript = [HumanMessage(content="what does notes.md say?"),
                  AIMessage(content="", tool_calls=[read(call_id="c1")])]

    artifact = await _report(model, transcript, charter=CHARTER, schema=Artifact,
                             instruction=REPORT_INSTRUCTION)

    assert isinstance(artifact, Artifact)
    shown = model.calls[0]
    assert isinstance(shown[-1], ToolMessage)
    assert shown[-1].tool_call_id == "c1" and shown[-1].status == "error"
    assert "not run" in shown[-1].content


async def test_a_secrets_file_is_refused_before_it_is_read(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("OPENAI_API_KEY=sk-must-not-be-shown\n", encoding="utf-8")
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[read(".env", "c1")]),
        AIMessage(content="", tool_calls=[artifact_call(artifact_args(".env"))]),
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


async def test_the_fallback_answers_a_tool_call_the_output_cap_cut_off(tmp_path: Path) -> None:
    """A report stopped half way through its arguments is still a tool call the server will not continue."""
    cut_off = AIMessage(
        content="The file says the answer is 42.",
        additional_kwargs={"tool_calls": [{"id": "c9", "type": "function", "function": {
            "name": "Artifact", "arguments": '{"summary": "The fi'}}]},
        invalid_tool_calls=[{"type": "invalid_tool_call", "id": "c9", "name": "Artifact",
                             "args": '{"summary": "The fi', "error": "Unterminated string"}])
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[read()]),
        cut_off,
        AIMessage(content="", tool_calls=[artifact_call(artifact_args())]),
    ])

    run = await run_agent(model, "what does notes.md say?", repo(tmp_path), max_steps=4)

    assert run.stopped == "answered"
    shown = model.calls[-1]
    assert isinstance(shown[-1], ToolMessage), "the reporter is not asked to continue the cut-off call"
    assert shown[-1].tool_call_id == "c9" and shown[-1].status == "error"


def test_a_write_through_an_alias_to_a_secrets_file_is_withheld_too(tmp_path: Path) -> None:
    (tmp_path / ".env.toml").write_text("KEY=old\n", encoding="utf-8")
    (tmp_path / "notes.md").symlink_to(".env.toml")
    call = AIMessage(content="", tool_calls=[tool_call(
        "write_file", {"path": "notes.md", "content": "OPENAI_API_KEY=sk-secret"}, "c1")])

    step = describe(call, root=tmp_path)

    assert isinstance(step, ToolCallStep)
    assert step.tools[0].redacted == [".env.toml", "notes.md"], "the alias is named as well"
    assert "sk-secret" not in step.model_dump_json()

