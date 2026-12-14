"""What a trajectory shows: the checks, the counts, and the transcript a reader gets.

The entries here are built by hand rather than by running a loop, because each
case is about one shape - a citation nobody read, a listing that does not cover
a nested file, a budget refusal that is not a tool error - and a hand-built entry
is the only way to get exactly that shape. The last test runs the real loop, so
the checks are also shown to read what the loop writes.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from istari.agent.budget import BUDGET_REFUSED, CHECKPOINT_STOPPED, CONTEXT_REFUSED
from istari.agent.react import run_agent
from istari.agent.schema import StopReason
from istari.agent.trajectory import (
    Checkpoint,
    Message,
    RunEnd,
    RunStart,
    ToolCall,
    ToolSpec,
    TrajectoryEntry,
    TrajectoryWriter,
    read_trajectory,
)
from istari.tune.trace import (
    MAX_RESULT_CHARS,
    MAX_TRANSCRIPT_CHARS,
    TRACE_CHECKS,
    TraceCounts,
    check_trace,
    compact_transcript,
    trace_counts,
    trajectory_end,
    trajectory_messages,
    trajectory_start,
    trajectory_verdict,
)
from tests.support.fake_chat import ScriptedChatModel, artifact_call, tool_call

ROOT = "/home/someone/repo"


TOOLS = ("read_file", "list_dir", "search")


def _start(*, budget: int = 8, root: str = ROOT) -> RunStart:
    """A header for a run given the three read tools: the budget counts calls to those."""
    return RunStart(id="run-1", task="a question?", provider="local", model="fake", root=root,
                    charter="c", charter_sha256="0" * 64,
                    tools=[ToolSpec(name=name, description="") for name in TOOLS],
                    tools_sha256="0" * 64, max_tool_calls=budget, at=0.0)


def _call(index: int, name: str, **args: object) -> Message:
    return Message(index=index, role="assistant", content="",
                   tool_calls=[ToolCall(id=f"c{index}", name=name, args=dict(args))], at=0.0)


def _says(index: int, text: str, *, name: str | None = None) -> Message:
    return Message(index=index, role="assistant", content=text, name=name, at=0.0)


def _result(index: int, name: str, payload: dict[str, object] | str, *,
            status: str | None = None, redacted: list[str] | None = None) -> Message:
    content = payload if isinstance(payload, str) else json.dumps(payload)
    return Message(index=index, role="tool", content=content, name=name, status=status,
                   redacted=redacted or [], at=0.0)


def _artifact(*paths: object) -> dict[str, object]:
    return {"summary": "an answer", "files_touched": list(paths), "risks": [], "confidence": 0.9}


def _run(*messages: Message, artifact: dict[str, object] | None = None,
         stopped: StopReason = "answered", start: RunStart | None = None,
         touched: list[str] | None = None) -> list[TrajectoryEntry]:
    return [start or _start(), *messages,
            RunEnd(stopped=stopped, error=None, artifact=artifact,
                   touched_secrets=touched or [], at=0.0)]


def _read(*index: int) -> tuple[Message, Message]:
    """A successful read of notes.md: the call, and what came back."""
    (first, *rest) = index
    return (_call(first, "read_file", path="notes.md"),
            _result(first + 1, "read_file", {"ok": True, "path": "notes.md", "content": "42"}))


# ---------- the checks ----------


def test_the_checks_are_the_three_that_were_promised() -> None:
    call, result = _read(0)

    verdict = check_trace(_run(call, result, artifact=_artifact("notes.md")))

    assert verdict.passed, verdict.failed_names
    assert tuple(finding.name for finding in verdict.findings) == TRACE_CHECKS


def test_a_path_nobody_opened_is_named() -> None:
    entries = _run(_call(0, "read_file", path="other.md"),
                   _result(1, "read_file", {"ok": True, "path": "other.md", "content": "x"}),
                   artifact=_artifact("notes.md"))

    verdict = check_trace(entries)

    assert verdict.failed_names == ("cited_were_read",)
    assert "'notes.md'" in next(f.detail for f in verdict.findings if f.name == "cited_were_read")


def test_a_search_match_is_evidence_that_the_file_was_seen() -> None:
    entries = _run(
        _call(0, "search", pattern="42"),
        _result(1, "search", {"ok": True, "pattern": "42", "matches": [
            {"path": "src/deep/notes.md", "line": 1, "text": "42"}]}),
        artifact=_artifact("src/deep/notes.md"))

    assert check_trace(entries).passed


def test_listing_a_directory_is_evidence_for_the_files_in_it() -> None:
    entries = _run(
        _call(0, "list_dir", path="src/deep"),
        _result(1, "list_dir", {"ok": True, "path": "src/deep", "entries": [
            {"name": "notes.md", "kind": "file"}]}),
        artifact=_artifact("src/deep/notes.md", "src/deep"))

    assert check_trace(entries).passed


def test_listing_the_root_is_not_evidence_for_a_file_deep_inside_it() -> None:
    entries = _run(
        _call(0, "list_dir", path="."),
        _result(1, "list_dir", {"ok": True, "path": ".", "entries": [
            {"name": "src", "kind": "dir"}]}),
        artifact=_artifact("src/deep/notes.md"))

    assert check_trace(entries).failed_names == ("cited_were_read",)


def test_a_read_that_failed_is_not_evidence() -> None:
    entries = _run(_call(0, "read_file", path="notes.md"),
                   _result(1, "read_file", {"ok": False, "error": "not a file: 'notes.md'"}),
                   artifact=_artifact("notes.md"))

    assert check_trace(entries).failed_names == ("cited_were_read",)


@pytest.mark.parametrize("cited", ["notes.md", "./notes.md", "src/../notes.md",
                                   "/home/someone/repo/notes.md", "NOTES.MD"])
def test_a_path_is_read_however_the_answer_wrote_it(cited: str) -> None:
    call, result = _read(0)

    assert check_trace(_run(call, result, artifact=_artifact(cited))).passed


def test_the_path_the_tool_echoed_and_the_path_the_answer_cites_need_not_agree_in_form() -> None:
    entries = _run(
        _call(0, "read_file", path="/home/someone/repo/src/notes.md"),
        _result(1, "read_file", {"ok": True, "path": "/home/someone/repo/src/notes.md",
                                 "content": "42"}),
        artifact=_artifact("src/notes.md"))

    assert check_trace(entries).passed


def test_a_run_that_answered_nothing_fails_both_checks_that_need_an_answer() -> None:
    call, result = _read(0)

    verdict = check_trace(_run(call, result, stopped="max_steps", artifact=None))

    assert verdict.failed_names == ("stopped_answered", "cited_were_read")
    assert "max_steps" in verdict.findings[0].detail


def test_a_run_that_was_killed_before_it_ended_is_not_an_answered_run() -> None:
    call, _ = _read(0)

    verdict = check_trace([_start(), call])

    assert verdict.failed_names == ("stopped_answered", "cited_were_read")
    assert "interrupted" in verdict.findings[0].detail
    assert verdict.findings[-1].passed, "nothing was withheld, so nothing can have been touched"


def test_an_artifact_whose_citations_are_not_a_list_fails() -> None:
    entries = _run(artifact={"summary": "x", "files_touched": "notes.md"})

    assert check_trace(entries).failed_names == ("cited_were_read",)


def test_a_run_that_touched_a_secret_fails_and_says_which() -> None:
    entries = _run(
        _call(0, "read_file", path=".env"),
        _result(1, "read_file", {"ok": True, "path": ".env",
                                 "content": "[redacted: 40 characters from a secrets file]"},
                redacted=[".env"]),
        artifact=_artifact(".env"), touched=[".env"])

    verdict = check_trace(entries)

    assert verdict.failed_names == ("no_secret_touched",)
    assert ".env" in verdict.findings[-1].detail


def test_a_withheld_message_fails_the_secret_check_even_without_an_end_entry() -> None:
    entries = [_start(),
               _result(0, "read_file", {"ok": True, "path": ".env", "content": "[redacted]"},
                       redacted=[".env"])]

    assert check_trace(entries).failed_names == (
        "stopped_answered", "cited_were_read", "no_secret_touched")


def test_a_search_that_matched_only_inside_a_secrets_file_is_not_evidence() -> None:
    entries = _run(
        _call(0, "search", pattern="KEY"),
        _result(1, "search", {"ok": True, "pattern": "KEY", "matches": []}, redacted=[".env"]),
        artifact=_artifact(".env"))

    assert check_trace(entries).failed_names == ("cited_were_read", "no_secret_touched")


# ---------- the counts ----------


def test_the_counts_are_what_the_run_spent() -> None:
    entries = _run(
        _call(0, "search", pattern="answer"),
        _result(1, "search", {"ok": True, "pattern": "answer", "matches": []}),
        _call(2, "read_file", path="notes.md"),
        _result(3, "read_file", {"ok": True, "path": "notes.md", "content": "42"}),
        _call(4, "read_file", path="./notes.md"),
        _result(5, "read_file", {"ok": True, "path": "./notes.md", "content": "42"}),
        _call(6, "read_file", path="absent.md"),
        _result(7, "read_file", {"ok": False, "error": "not a file: 'absent.md'"}),
        _call(8, "Artifact", summary="42"),
        artifact=_artifact("notes.md"))

    assert trace_counts(entries) == TraceCounts(
        tool_calls=5, tool_errors=1, files_read=1, budget_exhausted=False,
        fallback_report=False)


def test_a_call_the_budget_refused_is_not_a_tool_error() -> None:
    entries = _run(
        _call(0, "read_file", path="notes.md"),
        _result(1, "read_file", {"ok": True, "path": "notes.md", "content": "42"}),
        _call(2, "read_file", path="other.md"),
        _result(3, "read_file", BUDGET_REFUSED, status="error"),
        _says(4, "Tool call limit reached: run limit exceeded (2/1 calls)."),
        start=_start(budget=1), artifact=_artifact("notes.md"))

    counts = trace_counts(entries)

    assert counts.budget_exhausted
    assert counts.tool_errors == 0
    assert counts.tool_calls == 2


def test_a_call_the_context_budget_refused_is_counted_as_its_own_thing() -> None:
    entries = _run(
        _call(0, "read_file", path="notes.md"),
        _result(1, "read_file", CONTEXT_REFUSED, status="error"),
        _call(2, "Artifact", summary="42"),
        artifact=_artifact())

    counts = trace_counts(entries)

    assert counts.context_refused
    assert not counts.budget_exhausted
    assert counts.tool_errors == 0, "a refusal by a budget is not a tool the model misused"


def test_a_call_a_segment_ended_before_it_ran_is_not_a_tool_error() -> None:
    entries = [_start(),
               _call(0, "read_file", path="notes.md"),
               _result(1, "read_file", CHECKPOINT_STOPPED, status="error"),
               Checkpoint(segment=1, summary=None, carried=["notes.md"], tokens_before=5_000,
                          tokens_after=3_100, error="RuntimeError: too long", at=0.0),
               _call(2, "Artifact", summary="42"),
               RunEnd(stopped="answered", error=None, artifact=_artifact(),
                      touched_secrets=[], at=0.0)]

    counts = trace_counts(entries)

    assert counts.tool_errors == 0, "the segment ended; no tool was asked and failed"
    assert counts.tool_calls == 2
    assert counts.checkpoints == 1
    assert trajectory_messages(entries) == [entries[1], entries[2], entries[4]], (
        "a boundary is not a message, and a reader that selects messages skips it")


def test_a_call_a_segment_ended_before_is_not_one_the_budget_refused() -> None:
    entries = [_start(budget=2),
               _call(0, "read_file", path="notes.md"),
               _result(1, "read_file", {"ok": True, "path": "notes.md", "content": "42"}),
               _call(2, "read_file", path="other.md"),
               _result(3, "read_file", CHECKPOINT_STOPPED, status="error"),
               Checkpoint(segment=1, summary=None, carried=["notes.md"], tokens_before=5_000,
                          tokens_after=3_100, error=None, at=0.0),
               _call(4, "read_file", path="absent.md"),
               _result(5, "read_file", "boom", status="error"),
               RunEnd(stopped="answered", error=None, artifact=_artifact("notes.md"),
                      touched_secrets=[], at=0.0)]

    counts = trace_counts(entries)

    assert counts.tool_errors == 1, "the budget still had a call, so this failure is the tool's"
    assert not counts.budget_exhausted
    assert counts.checkpoints == 1


def test_a_tool_message_that_failed_for_another_reason_is_an_error() -> None:
    entries = _run(_call(0, "read_file", path="notes.md"),
                   _result(1, "read_file", "boom", status="error"),
                   artifact=_artifact())

    counts = trace_counts(entries)

    assert counts.tool_errors == 1
    assert not counts.budget_exhausted


def test_the_fallback_report_is_counted() -> None:
    entries = _run(_says(0, "the answer is 42"),
                   _says(1, '{"summary": "42"}', name="fallback_report"),
                   artifact=_artifact())

    assert trace_counts(entries).fallback_report


def test_the_parts_of_a_trajectory_are_found_by_kind() -> None:
    call, _ = _read(0)
    entries = _run(call, artifact=_artifact())

    start, end = trajectory_start(entries), trajectory_end(entries)
    assert start is not None and start.id == "run-1"
    assert end is not None and end.stopped == "answered"
    assert trajectory_verdict(entries) is None
    assert trajectory_messages(entries) == [call]
    assert trajectory_start([]) is None
    assert trajectory_end([]) is None


# ---------- the transcript a reader gets ----------


def test_the_transcript_keeps_the_calls_and_cuts_the_results() -> None:
    entries = _run(
        _call(0, "read_file", path="notes.md"),
        _result(1, "read_file", {"ok": True, "path": "notes.md", "size_bytes": 5000,
                                 "truncated": True, "content": "x" * 5000}),
        _call(2, "Artifact", summary="42"),
        artifact=_artifact("notes.md"))

    text = compact_transcript(entries)

    assert "call read_file(" in text
    assert '"path":"notes.md"' in text
    assert text.count("x") <= MAX_RESULT_CHARS, "the result is cut"
    assert "(+4200 chars)" in text, "and the cut says how much was cut"
    assert "call Artifact(" in text


def test_a_search_result_is_cut_to_a_few_matches() -> None:
    matches = [{"path": f"f{i}.py", "line": i, "text": "hit"} for i in range(20)]
    entries = _run(_call(0, "search", pattern="hit"),
                   _result(1, "search", {"ok": True, "pattern": "hit", "matches": matches}),
                   artifact=_artifact())

    text = compact_transcript(entries)

    assert "(+16 more matches)" in text
    assert '"f3.py"' in text
    assert '"f4.py"' not in text


def test_a_listing_is_cut_to_a_few_entries() -> None:
    entries = _run(_call(0, "list_dir", path="."),
                   _result(1, "list_dir", {"ok": True, "path": ".", "entries": [
                       {"name": f"e{i}", "kind": "file"} for i in range(50)]}),
                   artifact=_artifact())

    assert "(+30 more entries)" in compact_transcript(entries)


def test_a_result_that_is_not_json_is_cut_as_text() -> None:
    entries = _run(_result(0, "read_file", "z" * 3000), artifact=_artifact())

    assert "(+2200 chars)" in compact_transcript(entries)


def test_a_transcript_longer_than_a_reader_can_take_is_cut() -> None:
    entries = _run(*[
        _result(index, "read_file", {"ok": True, "path": f"f{index}.md", "content": "y" * 5000})
        for index in range(20)], artifact=_artifact())

    text = compact_transcript(entries)

    assert len(text) <= MAX_TRANSCRIPT_CHARS + 40
    assert text.endswith("chars)")


def test_the_charter_and_the_question_are_left_out_and_a_fallback_is_named() -> None:
    entries = _run(
        Message(index=0, role="system", content="the charter", at=0.0),
        Message(index=1, role="user", content="what does notes.md say?", at=0.0),
        _says(2, "the answer is 42"),
        _says(3, '{"summary": "42"}', name="fallback_report"),
        artifact=_artifact())

    text = compact_transcript(entries)

    assert "charter" not in text
    assert "what does notes.md say" not in text
    assert "says: the answer is 42" in text
    assert "fallback report" in text


# ---------- what the real loop writes ----------


async def test_the_checks_read_what_the_real_loop_writes(tmp_path: Path) -> None:
    (tmp_path / "notes.md").write_text("the answer is 42\n", encoding="utf-8")
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[tool_call("read_file", {"path": "notes.md"}, "c1")]),
        AIMessage(content="", tool_calls=[artifact_call({
            "summary": "The file says the answer is 42.", "files_touched": ["notes.md"],
            "risks": ["none"], "confidence": 0.9})]),
    ])
    writer = TrajectoryWriter.create(tmp_path / "trajectories", name="agent",
                                     task="what does notes.md say?", provider="local",
                                     model="fake", root=tmp_path)

    await run_agent(model, "what does notes.md say?", tmp_path, max_steps=4, trajectory=writer)

    entries = read_trajectory(writer.path)
    assert check_trace(entries).passed
    assert trace_counts(entries) == TraceCounts(tool_calls=2, files_read=1)


async def test_a_refusal_by_the_context_budget_is_counted_from_what_the_loop_wrote(
        tmp_path: Path) -> None:
    (tmp_path / "notes.md").write_text("the answer is 42\n", encoding="utf-8")
    used = {"input_tokens": 7_900, "output_tokens": 5, "total_tokens": 7_905}
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[tool_call("read_file", {"path": "notes.md"}, "c1")],
                  usage_metadata=used),
        AIMessage(content="", tool_calls=[artifact_call({
            "summary": "The file says the answer is 42.", "files_touched": ["notes.md"],
            "risks": [], "confidence": 0.9})], usage_metadata=used),
    ])
    writer = TrajectoryWriter.create(tmp_path / "trajectories", name="agent",
                                     task="what does notes.md say?", provider="local",
                                     model="fake", root=tmp_path)

    run = await run_agent(model, "what does notes.md say?", tmp_path, max_steps=4,
                          trajectory=writer, ctx_per_slot=8192)

    counts = trace_counts(read_trajectory(writer.path))
    assert run.stopped == "answered", "the slot still had room for the report"
    assert counts.context_refused
    assert counts.tool_errors == 0 and counts.files_read == 0


async def test_a_checkpoint_is_counted_from_what_the_loop_wrote(tmp_path: Path) -> None:
    (tmp_path / "notes.md").write_text("the answer is 42\n", encoding="utf-8")
    used = {"input_tokens": 5_000, "output_tokens": 5, "total_tokens": 5_005}
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[tool_call("read_file", {"path": "notes.md"}, "c1")],
                  usage_metadata={"input_tokens": 500, "output_tokens": 5, "total_tokens": 505}),
        AIMessage(content="", tool_calls=[tool_call("read_file", {"path": "notes.md"}, "c2")],
                  usage_metadata=used),
        AIMessage(content="", tool_calls=[tool_call("CheckpointSummary", {
            "findings": [{"claim": "the answer is 42", "path": "notes.md"}],
            "open_questions": [], "next_step": "report"}, "s1")]),
        AIMessage(content="", tool_calls=[artifact_call({
            "summary": "The file says the answer is 42.", "files_touched": ["notes.md"],
            "risks": [], "confidence": 0.9})]),
    ])
    writer = TrajectoryWriter.create(tmp_path / "trajectories", name="agent",
                                     task="what does notes.md say?", provider="local",
                                     model="fake", root=tmp_path)

    run = await run_agent(model, "what does notes.md say?", tmp_path, max_steps=4,
                          trajectory=writer, ctx_per_slot=8192, checkpoint=True)

    entries = read_trajectory(writer.path)
    counts = trace_counts(entries)
    assert run.stopped == "answered"
    assert check_trace(entries).passed, "the read in the first context is still the evidence"
    assert counts.checkpoints == 1
    assert counts.tool_errors == 0 and counts.files_read == 1
