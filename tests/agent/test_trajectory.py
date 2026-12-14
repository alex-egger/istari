"""What a run did, step by step: capture, redaction, and reading it back.

The loop, the tools, the scheduler and the validator are the real ones; only the
model is scripted. A trajectory is worth having only if it survives the runs that
do not end well, so most of the cases here are the unhappy ones.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage
from pydantic import SecretStr

from istari.agent import cli as agent_cli
from istari.agent.charter import CHARTER
from istari.agent.provider import ProviderConfig
from istari.agent.react import run_agent
from istari.agent.schema import StepRecord, ToolResultStep
from istari.agent.trajectory import (
    Checkpoint,
    Message,
    RunEnd,
    RunStart,
    TrajectoryEntry,
    TrajectoryWriter,
    VerdictEntry,
    is_secret_path,
    read_trajectory,
    redact_tool_args,
    redact_tool_result,
    redact_url,
    serving_info,
)
from istari.bench.server import default_threads
from istari.builder import cli as build_cli
from istari.harness import RunResult, open_harness
from istari.results import trajectories_dir
from istari.swarm import cli as swarm_cli
from istari.tokens import DEFAULT_MAX_TOKENS
from istari.tui import cli as tui_cli
from tests.support.fake_chat import ScriptedChatModel, artifact_call, tool_call
from tests.support.fake_harness import PASSING, FakeHarness, passing_run
from tests.support.gitfixture import init_repo

SECRET = "sk-this-must-never-be-archived"
LONG = "x" * 900


def _repo(tmp_path: Path) -> Path:
    (tmp_path / "notes.md").write_text(f"the answer is 42\n{LONG}\n", encoding="utf-8")
    (tmp_path / ".env").write_text(f"OPENAI_API_KEY={SECRET}\n", encoding="utf-8")
    return tmp_path


def _artifact(path: str = "notes.md") -> dict[str, Any]:
    return {"summary": "The file says the answer is 42.", "files_touched": [path],
            "risks": ["none"], "confidence": 0.9}


def _writer(tmp_path: Path, *, task: str = "what does notes.md say?") -> TrajectoryWriter:
    return TrajectoryWriter.create(tmp_path / "trajectories", name="agent", task=task,
                                   provider="local", model="fake", root=tmp_path)


def _answering_model() -> ScriptedChatModel:
    """Reads the file, then reports - the shortest run that ends answered."""
    return ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[tool_call("read_file", {"path": "notes.md"}, "c1")]),
        AIMessage(content="", tool_calls=[artifact_call(_artifact())]),
    ])


def _config() -> ProviderConfig:
    """A local provider that already has a base URL, so open_harness starts nothing."""
    return ProviderConfig(provider="local", model="fake",
                          base_url="http://127.0.0.1:9/v1", api_key=SecretStr("not-needed"))


def _messages(entries: Sequence[TrajectoryEntry]) -> list[Message]:
    return [entry for entry in entries if isinstance(entry, Message)]


class DiesAfterOneCall(ScriptedChatModel):
    """A server that answers once and then goes away."""

    def _next(self, messages: list[BaseMessage], **kwargs: Any) -> AIMessage:
        if self.calls:
            self.calls.append(list(messages))
            self.bound.append([])
            raise RuntimeError("connection reset by peer")
        return super()._next(messages, **kwargs)


# ---------- what a finished run leaves ----------


async def test_every_message_the_loop_saw_is_kept_whole(tmp_path: Path) -> None:
    writer = _writer(tmp_path)

    run = await run_agent(_answering_model(), "what does notes.md say?", _repo(tmp_path),
                          max_steps=4, trajectory=writer)

    entries = read_trajectory(writer.path)
    start, end = entries[0], entries[-1]
    assert isinstance(start, RunStart)
    assert start.task == "what does notes.md say?"
    assert start.charter == CHARTER
    assert start.charter_sha256 == hashlib.sha256(CHARTER.encode()).hexdigest()
    assert start.max_tool_calls == 4
    assert [tool.name for tool in start.tools] == ["list_dir", "read_file", "search"]
    assert start.tools[1].parameters["required"] == ["path"], (
        "the header has to be enough to rebuild the prompt the model was shown")

    messages = _messages(entries)
    assert [m.index for m in messages] == list(range(len(messages))), (
        "one entry per message, in the order the loop saw them")
    assert messages[0].role == "user"
    assert messages[0].content == "what does notes.md say?"
    call = next(m for m in messages if m.tool_calls)
    assert call.tool_calls[0].name == "read_file"
    assert call.tool_calls[0].args == {"path": "notes.md"}

    result = next(m for m in messages if m.role == "tool" and m.name == "read_file")
    assert json.loads(result.content)["content"] == f"the answer is 42\n{LONG}\n"
    journalled = [step.content for step in run.steps
                  if isinstance(step, ToolResultStep) and step.name == "read_file"]
    assert journalled and len(journalled[0]) == 500, (
        "the record cuts a tool result to 500 characters; the trajectory keeps it whole")

    assert isinstance(end, RunEnd)
    assert end.stopped == "answered"
    assert end.error is None
    assert end.artifact is not None
    assert end.artifact["summary"] == "The file says the answer is 42."
    assert end.touched_secrets == []


async def test_a_fallback_report_is_recorded_and_named(tmp_path: Path) -> None:
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[tool_call("read_file", {"path": "notes.md"}, "c1")]),
        AIMessage(content="It says the answer is 42."),
        AIMessage(content="", tool_calls=[artifact_call(_artifact())]),
    ])
    writer = _writer(tmp_path)

    run = await run_agent(model, "what does notes.md say?", _repo(tmp_path),
                          max_steps=4, trajectory=writer)

    assert run.stopped == "answered"
    messages = _messages(read_trajectory(writer.path))
    fallback = messages[-1]
    assert fallback.name == "fallback_report"
    assert fallback.role == "assistant"
    assert json.loads(fallback.content)["summary"] == "The file says the answer is 42."
    assert fallback.index == len(messages) - 1, "it continues the transcript it was asked about"


async def test_a_report_the_agent_made_itself_is_not_relabelled(tmp_path: Path) -> None:
    writer = _writer(tmp_path)

    await run_agent(_answering_model(), "what does notes.md say?", _repo(tmp_path),
                    max_steps=4, trajectory=writer)

    named = [m for m in _messages(read_trajectory(writer.path)) if m.name == "fallback_report"]
    assert named == [], "the agent's own report is already in the transcript, as its tool call"


async def test_a_checkpoint_is_recorded_where_it_happened(tmp_path: Path) -> None:
    """The boundary is an entry of its own: what was carried, and what it cost."""
    used = {"input_tokens": 5_000, "output_tokens": 9, "total_tokens": 5_009}
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[tool_call("read_file", {"path": "notes.md"}, "c1")],
                  usage_metadata={"input_tokens": 500, "output_tokens": 9, "total_tokens": 509}),
        AIMessage(content="", tool_calls=[tool_call("read_file", {"path": "notes.md"}, "c2")],
                  usage_metadata=used),
        AIMessage(content="", tool_calls=[tool_call("CheckpointSummary", {
            "findings": [{"claim": "notes.md says the answer is 42", "path": "notes.md"}],
            "open_questions": [], "next_step": "report"}, "s1")]),
        AIMessage(content="", tool_calls=[artifact_call(_artifact())]),
    ])
    writer = _writer(tmp_path)

    run = await run_agent(model, "what does notes.md say?", _repo(tmp_path), max_steps=4,
                          ctx_per_slot=8192, checkpoint=True, trajectory=writer)

    assert run.stopped == "answered"
    entries = read_trajectory(writer.path)
    start = entries[0]
    assert isinstance(start, RunStart) and start.checkpoint
    boundary = next(entry for entry in entries if isinstance(entry, Checkpoint))
    assert boundary.segment == 1
    assert boundary.summary is not None
    assert boundary.summary["findings"][0]["path"] == "notes.md"
    assert boundary.carried == ["notes.md"]
    assert boundary.tokens_before == 5_000
    assert 0 < boundary.tokens_after < boundary.tokens_before
    assert boundary.error is None
    messages = _messages(entries)
    assert [m.index for m in messages] == list(range(len(messages))), (
        "the indexes run on across the boundary rather than starting again")
    reported = [m for m in messages if m.tool_calls and m.tool_calls[0].name == "Artifact"]
    assert len(reported) == 1, "the report is the last thing the second context did"


# ---------- the runs that do not end well ----------


async def test_a_run_that_dies_still_leaves_the_steps_before_it(tmp_path: Path) -> None:
    model = DiesAfterOneCall(script=[
        AIMessage(content="", tool_calls=[tool_call("read_file", {"path": "notes.md"}, "c1")]),
    ])
    writer = _writer(tmp_path)

    run = await run_agent(model, "what does notes.md say?", _repo(tmp_path),
                          max_steps=4, trajectory=writer)

    assert run.stopped == "error"
    entries = read_trajectory(writer.path)
    assert isinstance(entries[0], RunStart)
    end = entries[-1]
    assert isinstance(end, RunEnd)
    assert end.stopped == "error"
    assert end.error is not None and "connection reset" in end.error
    assert end.artifact is None
    assert any(m.role == "tool" and m.name == "read_file" for m in _messages(entries)), (
        "the step that did happen is the evidence a dead run leaves behind")


async def test_a_cancelled_run_is_closed_without_awaiting(tmp_path: Path) -> None:
    writer = _writer(tmp_path)

    def sink(step: StepRecord) -> None:
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await run_agent(_answering_model(), "what does notes.md say?", _repo(tmp_path),
                        max_steps=4, on_step=sink, trajectory=writer)

    entries = read_trajectory(writer.path)
    end = entries[-1]
    assert isinstance(end, RunEnd)
    assert end.stopped == "error"
    assert end.error is not None and "CancelledError" in end.error
    assert any(m.role == "user" for m in _messages(entries))


# ---------- redaction ----------


async def test_a_secret_the_agent_asks_for_is_refused_and_still_recorded(tmp_path: Path) -> None:
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[tool_call("read_file", {"path": ".env"}, "c1")]),
        AIMessage(content="", tool_calls=[artifact_call(_artifact(".env"))]),
    ])
    writer = _writer(tmp_path, task="what is the key?")

    run = await run_agent(model, "what is the key?", _repo(tmp_path), max_steps=4,
                          trajectory=writer)

    assert run.stopped == "answered", "a refusal is a result; the run goes on"
    assert SECRET not in writer.path.read_text(encoding="utf-8")
    entries = read_trajectory(writer.path)
    read = next(m for m in _messages(entries) if m.role == "tool" and m.name == "read_file")
    payload = json.loads(read.content)
    assert payload["ok"] is False
    assert "refusing to read '.env'" in payload["error"] and "secrets file" in payload["error"]
    assert payload["withheld"] == ".env"
    assert read.redacted == [".env"], "the attempt is named, though nothing was read"
    end = entries[-1]
    assert isinstance(end, RunEnd)
    assert end.touched_secrets == [".env"], (
        "a run that went after secrets can be recognised and kept out of a training set")


@pytest.mark.parametrize(("path", "secret"), [
    (".env", True),
    ("config/.env.toml", True),
    (".env.local", True),
    ("id_rsa", True),
    ("keys/server.pem", True),
    ("tls.key", True),
    (".env.example", False),
    (".env.sample", False),
    ("notes.md", False),
    ("src/istari/agent/react.py", False),
])
def test_which_paths_count_as_secret(path: str, secret: bool) -> None:
    assert is_secret_path(path) is secret


def test_a_search_hit_inside_a_secrets_file_is_dropped() -> None:
    payload = {"ok": True, "pattern": "KEY", "matches": [
        {"path": ".env", "line": 1, "text": f"OPENAI_API_KEY={SECRET}"},
        {"path": "notes.md", "line": 1, "text": "the key idea"},
    ]}

    scrubbed, withheld = redact_tool_result(payload)

    assert [match["path"] for match in scrubbed["matches"]] == ["notes.md"]
    assert withheld == [".env"]
    assert SECRET not in json.dumps(scrubbed)


def test_content_written_into_a_secrets_file_is_withheld() -> None:
    args, withheld = redact_tool_args({"path": ".env.toml", "content": f"KEY={SECRET}"})

    assert args["path"] == ".env.toml"
    assert SECRET not in args["content"]
    assert withheld == [".env.toml"]
    assert redact_tool_args({"path": "notes.md", "content": "hello"}) == (
        {"path": "notes.md", "content": "hello"}, [])


def test_a_write_through_an_alias_is_withheld_against_the_root(tmp_path: Path) -> None:
    (tmp_path / ".env.toml").write_text(f"KEY={SECRET}\n", encoding="utf-8")
    (tmp_path / "notes.md").symlink_to(tmp_path / ".env.toml")

    args, withheld = redact_tool_args(
        {"path": "notes.md", "content": f"KEY={SECRET}"}, root=tmp_path)

    assert args["path"] == "notes.md"
    assert SECRET not in args["content"]
    assert "notes.md" in withheld and ".env.toml" in withheld
    assert redact_tool_args({"path": "plain.md", "content": "hello"}, root=tmp_path) == (
        {"path": "plain.md", "content": "hello"}, [])


async def test_a_write_through_an_alias_has_its_content_withheld_from_the_trajectory(
        tmp_path: Path) -> None:
    (tmp_path / ".env.toml").write_text("KEY=old\n", encoding="utf-8")
    (tmp_path / "notes.md").symlink_to(tmp_path / ".env.toml")
    writer = _writer(tmp_path)
    message = AIMessage(content="", tool_calls=[tool_call(
        "write_file", {"path": "notes.md", "content": f"KEY={SECRET}"}, "c1")])

    await writer.message(0, message)
    await writer.finish(stopped="answered", error=None, artifact=None)

    entries = read_trajectory(writer.path)
    recorded = next(entry for entry in entries if isinstance(entry, Message))
    assert SECRET not in json.dumps(recorded.model_dump())
    assert "notes.md" in recorded.redacted
    end = entries[-1]
    assert isinstance(end, RunEnd)
    assert "notes.md" in end.touched_secrets


def test_a_refusal_names_the_path_it_kept_from_the_run() -> None:
    payload = {"ok": False, "error": "refusing to read '.env': it is a secrets file",
               "withheld": ".env"}

    scrubbed, withheld = redact_tool_result(payload)

    assert withheld == [".env"]
    assert scrubbed == payload, "a refusal carries no content, so there is nothing to replace"


def test_a_read_of_an_ordinary_file_is_left_alone() -> None:
    payload = {"ok": True, "path": "notes.md", "size_bytes": 3, "truncated": False,
               "content": "abc"}

    assert redact_tool_result(payload) == (payload, [])


def test_a_base_url_is_recorded_without_its_credentials() -> None:
    assert redact_url("https://user:token@gateway.example/v1") == "https://gateway.example/v1"
    assert redact_url("http://127.0.0.1:8080/v1") == "http://127.0.0.1:8080/v1"
    assert redact_url(None) is None
    assert serving_info(base_url="https://user:token@gateway.example/v1", slots=4,
                        threads=12, ctx_per_slot=8192) == {
        "base_url": "https://gateway.example/v1", "slots": 4, "threads": 12,
        "ctx_per_slot": 8192}


# ---------- reading one back ----------


def test_a_name_cannot_choose_where_the_trajectory_lands(tmp_path: Path) -> None:
    writer = TrajectoryWriter.create(tmp_path / "trajectories", name="../../escape",
                                     task="t", provider="local", model="fake", root=tmp_path)

    assert writer.path.parent == tmp_path / "trajectories"
    assert "/" not in writer.path.name, "one path component: the label cannot name a directory"
    assert writer.path.name.startswith("..-..-escape-"), "the label is kept, made safe"


def test_a_long_name_is_cut_to_what_a_file_system_takes(tmp_path: Path) -> None:
    writer = TrajectoryWriter.create(tmp_path / "trajectories", name="x" * 500, task="t",
                                     provider="local", model="fake", root=tmp_path)

    # 80 characters of label, a stamp, a suffix and the extension.
    assert len(writer.path.name) < 120


def test_a_missing_trajectory_is_empty(tmp_path: Path) -> None:
    assert read_trajectory(tmp_path / "nothing.jsonl") == []


def test_a_torn_final_line_is_skipped_and_the_rest_is_kept(tmp_path: Path) -> None:
    writer = _writer(tmp_path)
    writer.finish_now(stopped="error", error="boom", artifact=None)
    with writer.path.open("a", encoding="utf-8") as fh:
        fh.write('{"kind": "mess')

    entries = read_trajectory(writer.path)

    assert len(entries) == 1
    assert isinstance(entries[0], RunEnd)


def test_a_corrupt_line_is_an_error_that_names_the_file_and_line(tmp_path: Path) -> None:
    writer = _writer(tmp_path)
    writer.finish_now(stopped="error", error="boom", artifact=None)
    with writer.path.open("a", encoding="utf-8") as fh:
        fh.write("this is not json\n")

    with pytest.raises(ValueError, match=r"\.jsonl:2 is not a trajectory entry"):
        read_trajectory(writer.path)


# ---------- the harness owns capture ----------


async def test_the_harness_records_a_run_and_the_verdict_that_judged_it(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    directory = trajectories_dir(True)
    config = _config()

    async with open_harness(config, base_url=config.base_url, root=_repo(tmp_path),
                            model_factory=lambda _cfg: _answering_model(),
                            trajectories=directory) as harness:
        result = await harness.ask("what does notes.md say?")

    assert result.trajectory is not None
    assert result.trajectory.parent == directory
    entries = read_trajectory(result.trajectory)
    start, end, verdict = entries[0], entries[-2], entries[-1]
    assert isinstance(start, RunStart)
    assert start.serving == {"base_url": "http://127.0.0.1:9/v1", "slots": 4,
                             "threads": default_threads(), "ctx_per_slot": 8192}
    assert start.max_tokens == DEFAULT_MAX_TOKENS
    assert isinstance(end, RunEnd)
    assert isinstance(verdict, VerdictEntry)
    assert verdict.passed
    assert [finding["name"] for finding in verdict.findings] == [
        "produced", "summary_nonempty", "confidence_in_range", "files_exist",
        "paths_inside_root", "cited_were_read"]


async def test_nothing_is_recorded_unless_it_is_asked_for(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    config = _config()

    async with open_harness(config, base_url=config.base_url, root=_repo(tmp_path),
                            model_factory=lambda _cfg: _answering_model()) as harness:
        result = await harness.ask("what does notes.md say?")

    assert result.trajectory is None
    assert not (tmp_path / "results" / "trajectories").exists(), (
        "a front end that never asks writes exactly the bytes it wrote before")


async def test_every_swarm_task_gets_its_own_trajectory(tmp_path: Path) -> None:
    directory = tmp_path / "trajectories"
    config = _config()

    async with open_harness(config, base_url=config.base_url, root=_repo(tmp_path),
                            model_factory=lambda _cfg: _answering_model(), slots=2,
                            trajectories=directory) as harness:
        outcome = await harness.swarm(["first question", "second question"])

    assert sorted(outcome.trajectories) == ["task-1", "task-2"]
    assert len({path.name for path in outcome.trajectories.values()}) == 2
    for task_id, path in outcome.trajectories.items():
        entries = read_trajectory(path)
        start = entries[0]
        assert isinstance(start, RunStart)
        assert start.task == ("first question" if task_id == "task-1" else "second question")
        assert isinstance(entries[-1], VerdictEntry), "each task is judged, and each judge is recorded"


# ---------- where they go ----------


def test_capture_is_off_unless_a_front_end_asks(monkeypatch: pytest.MonkeyPatch,
                                                tmp_path: Path) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))

    assert trajectories_dir(False) is None
    assert not (tmp_path / "results").exists(), "asking for nothing must not create a directory"


def test_trajectories_go_beside_the_results_by_default(monkeypatch: pytest.MonkeyPatch,
                                                       tmp_path: Path) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))

    directory = trajectories_dir(True)

    assert directory == tmp_path / "results" / "trajectories"
    assert directory.is_dir()


def test_a_training_set_can_be_written_somewhere_else(monkeypatch: pytest.MonkeyPatch,
                                                      tmp_path: Path) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("ISTARI_TRAJECTORY_DIR", str(tmp_path / "training"))

    assert trajectories_dir(True) == tmp_path / "training"
    assert trajectories_dir(False) is None, "the variable says where, not whether"


# ---------- the front ends ----------


def test_every_front_end_takes_the_flag_and_defaults_to_off() -> None:
    assert agent_cli._parse(["ask", "a question"]).trajectory is False
    assert agent_cli._parse(["ask", "a question", "--trajectory"]).trajectory is True
    assert agent_cli._parse(["chat"]).trajectory is False
    assert agent_cli._parse(["chat", "--trajectory"]).trajectory is True
    assert swarm_cli._parse(["a question"]).trajectory is False
    assert swarm_cli._parse(["a question", "--trajectory"]).trajectory is True
    assert build_cli._parse(["a change"]).trajectory is False
    assert build_cli._parse(["a change", "--trajectory"]).trajectory is True
    assert tui_cli._parse([]).trajectory is False
    assert tui_cli._parse(["--trajectory"]).trajectory is True


async def test_the_agent_front_end_hands_the_harness_the_directory_it_was_asked_for(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    seen: dict[str, object] = {}

    @asynccontextmanager
    async def opener(*args: object, **kwargs: object):
        seen.update(kwargs)
        yield FakeHarness(tmp_path)

    monkeypatch.setattr(agent_cli, "open_harness", opener)
    argv = ["ask", "what is this?", "--root", str(tmp_path), "--provider", "local",
            "--model", "fake"]

    assert await agent_cli.cmd_ask(agent_cli._parse(argv)) == 0
    assert seen["trajectories"] is None

    assert await agent_cli.cmd_ask(agent_cli._parse([*argv, "--trajectory"])) == 0
    assert seen["trajectories"] == tmp_path / "results" / "trajectories"


def test_the_front_end_says_where_the_trajectory_went(monkeypatch: pytest.MonkeyPatch,
                                                      tmp_path: Path,
                                                      capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    result = RunResult(run=passing_run("what is this?"), verdict=PASSING,
                       trajectory=tmp_path / "run.jsonl")

    agent_cli._report("what is this?", ProviderConfig(provider="local", model="fake"),
                      tmp_path, result)

    assert f"trajectory: {tmp_path / 'run.jsonl'}" in capsys.readouterr().out


async def test_the_build_front_end_records_the_change_it_judged(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    repo = init_repo(tmp_path)
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[tool_call("read_file", {"path": "a.py"}, "c1")]),
        AIMessage(content="", tool_calls=[tool_call(
            "edit_file", {"path": "a.py", "old": "VALUE = 1", "new": "VALUE = 2"}, "c2")]),
        AIMessage(content="", tool_calls=[tool_call("ChangeArtifact", {
            "summary": "Raised VALUE to 2.", "files_changed": ["a.py"], "risks": ["none"],
            "confidence": 0.8}, "c3")]),
    ])
    monkeypatch.setattr(build_cli, "build_model", lambda *args, **kwargs: model)

    code = await build_cli._amain([
        "raise VALUE to 2", "--root", str(repo), "--provider", "local", "--model", "fake",
        "--base-url", "http://127.0.0.1:9/v1", "--agent", "builder-test", "--no-merge",
        "--trajectory"])

    assert code == 0
    files = sorted((tmp_path / "results" / "trajectories").glob("build-builder-test-*.jsonl"))
    assert len(files) == 1
    entries = read_trajectory(files[0])
    start, verdict = entries[0], entries[-1]
    assert isinstance(start, RunStart)
    assert [tool.name for tool in start.tools] == [
        "list_dir", "read_file", "search", "write_file", "edit_file"]
    assert isinstance(verdict, VerdictEntry)
    assert verdict.passed
    assert f"trajectory: {files[0]}" in capsys.readouterr().out
