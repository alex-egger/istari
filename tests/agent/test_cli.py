"""The agent front end: a bare question, four subcommands, and what each leaves behind."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from istari.agent import cli as agent_cli
from istari.agent.record import RunRecord
from istari.agent.schema import AgentRun, StopReason
from istari.agent.validate import Finding, Verdict
from istari.harness import RunResult
from istari.results import append_record, read_records, results_path
from tests.support.fake_harness import FakeHarness, passing_run

PASSING = Verdict.of([Finding(name="produced", passed=True, detail="structured artifact returned")])
FAILING = Verdict.of([Finding(name="produced", passed=False, detail="no structured artifact")])


class _SecondAnswer(FakeHarness):
    """The first question passes; every later one ends the way it is told."""

    def __init__(self, root: Path, *, stopped: StopReason, verdict: Verdict) -> None:
        super().__init__(root)
        self.stopped = stopped
        self.verdict = verdict

    async def ask(self, task: str, *, on_step=None, on_token=None) -> RunResult:
        await super().ask(task, on_step=on_step, on_token=on_token)
        if len(self.asked) == 1:
            return RunResult(run=passing_run(task), verdict=PASSING)
        return RunResult(run=AgentRun(task=task, stopped=self.stopped), verdict=self.verdict)


def _opener_for(harness: FakeHarness, opened: list[int]):
    """Stands in for open_harness: no server, and a count of how often it was opened."""

    @asynccontextmanager
    async def opener(*args: object, **kwargs: object):
        opened.append(1)
        yield harness

    return opener


def _record(task: str, at: float) -> RunRecord:
    return RunRecord(task=task, provider="local", model="occ-4b", root=".", steps=[],
                     artifact=None, stopped="answered", error=None, verdict=PASSING, at=at)


# ---------- which command ----------

def test_a_bare_question_is_the_ask_command() -> None:
    assert agent_cli._with_default_command(["which module owns the gate?"]) == [
        "ask", "which module owns the gate?"]
    assert agent_cli._with_default_command([]) == ["ask"]


def test_a_command_word_is_taken_as_written() -> None:
    for argv in (["ask", "a question"], ["chat"], ["tools"], ["show"], ["-h"], ["--help"]):
        assert agent_cli._with_default_command(argv) == argv


def test_a_question_that_begins_with_a_command_word_is_still_a_question() -> None:
    assert agent_cli._with_default_command(["show me the gate"]) == ["ask", "show me the gate"]


# ---------- ask ----------

def test_a_bare_question_runs_through_main(monkeypatch: pytest.MonkeyPatch,
                                           tmp_path: Path) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    harness = FakeHarness(tmp_path)
    monkeypatch.setattr(agent_cli, "open_harness", _opener_for(harness, []))

    code = agent_cli.main(["which module owns the gate?", "--root", str(tmp_path),
                           "--provider", "local", "--model", "fake"])

    assert code == 0
    assert harness.asked == ["which module owns the gate?"]


async def test_ask_leaves_a_record_and_exits_on_the_verdict(monkeypatch: pytest.MonkeyPatch,
                                                            tmp_path: Path,
                                                            capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    harness = FakeHarness(tmp_path)
    monkeypatch.setattr(agent_cli, "open_harness", _opener_for(harness, []))

    args = agent_cli._parse(["ask", "what is this?", "--root", str(tmp_path),
                             "--provider", "local", "--model", "fake"])
    code = await agent_cli.cmd_ask(args)

    assert code == 0
    assert "verdict: PASS" in capsys.readouterr().out
    assert harness.streamed == [], "without --stream nothing is streamed"
    records = read_records(results_path("agent-local-fake.jsonl"), RunRecord)
    assert [record.task for record in records] == ["what is this?"]
    assert records[0].verdict.passed


async def test_stream_shows_the_report_as_it_is_written_and_not_again(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    harness = FakeHarness(tmp_path)
    monkeypatch.setattr(agent_cli, "open_harness", _opener_for(harness, []))

    args = agent_cli._parse(["ask", "what is this?", "--root", str(tmp_path),
                             "--provider", "local", "--model", "fake", "--stream"])
    code = await agent_cli.cmd_ask(args)

    out = capsys.readouterr().out
    assert code == 0
    assert harness.streamed == ["what is this?"]
    assert out.count("calling the model") == 1
    assert 'Artifact {"summary": "the answer"}' in out
    assert out.count('"summary": "the answer"') == 1, \
        "the artifact was shown as it was written; printing it whole again is noise"
    records = read_records(results_path("agent-local-fake.jsonl"), RunRecord)
    assert [record.task for record in records] == ["what is this?"], \
        "a run that was watched leaves the record it always left"


# ---------- chat ----------

async def test_chat_asks_against_one_harness_until_the_input_ends(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    harness = FakeHarness(tmp_path)
    opened: list[int] = []
    monkeypatch.setattr(agent_cli, "open_harness", _opener_for(harness, opened))
    lines = iter(["first question", "", "second question", "/quit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(lines))

    args = agent_cli._parse(["chat", "--root", str(tmp_path), "--provider", "local",
                             "--model", "fake"])
    code = await agent_cli.cmd_chat(args)

    assert code == 0
    assert harness.asked == ["first question", "second question"], "a blank line is not a question"
    assert opened == [1], "the server start is the expensive part"
    records = read_records(results_path("agent-local-fake.jsonl"), RunRecord)
    assert [record.task for record in records] == ["first question", "second question"]


@pytest.mark.parametrize(("stopped", "verdict", "code"), [
    ("answered", PASSING, 0),
    ("answered", FAILING, 1),
    ("error", FAILING, 2),
    ("context_exhausted", PASSING, 2),
])
async def test_chat_exits_on_the_worst_answer_it_gave(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        stopped: StopReason, verdict: Verdict, code: int) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    harness = _SecondAnswer(tmp_path, stopped=stopped, verdict=verdict)
    monkeypatch.setattr(agent_cli, "open_harness", _opener_for(harness, []))
    lines = iter(["first question", "second question", "/quit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(lines))

    args = agent_cli._parse(["chat", "--root", str(tmp_path), "--provider", "local",
                             "--model", "fake"])

    assert await agent_cli.cmd_chat(args) == code


# ---------- tools ----------

async def test_tools_lists_what_an_agent_may_do_and_what_the_builder_adds(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = agent_cli._parse(["tools", "--root", str(tmp_path)])

    code = await agent_cli.cmd_tools(args)

    assert code == 0
    read_only, builder = capsys.readouterr().out.split("builder adds: write")
    assert "agent: read-only" in read_only
    for name in ("list_dir", "read_file", "search"):
        assert name in read_only
    for name in ("write_file", "edit_file"):
        assert name not in read_only, "an investigator must not be handed a way to write"
        assert name in builder


# ---------- show ----------

async def test_show_reads_back_the_records_a_run_left(monkeypatch: pytest.MonkeyPatch,
                                                      tmp_path: Path,
                                                      capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path))
    path = results_path("agent-local-occ-4b.jsonl")
    append_record(path, _record("first", 1.0))
    append_record(path, _record("second", 2.0))

    code = await agent_cli.cmd_show(agent_cli._parse(["show", "--last", "2"]))
    out = capsys.readouterr().out

    assert code == 0
    assert f"{path.name}: 2 record(s)" in out
    assert "task: first" in out and "task: second" in out
    assert "PASS  produced" in out


async def test_show_prints_json_lines_when_asked(monkeypatch: pytest.MonkeyPatch,
                                                 tmp_path: Path,
                                                 capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path))
    append_record(results_path("agent-local-occ-4b.jsonl"), _record("first", 1.0))
    append_record(results_path("agent-local-occ-4b.jsonl"), _record("second", 2.0))

    code = await agent_cli.cmd_show(agent_cli._parse(["show", "--json"]))
    lines = capsys.readouterr().out.splitlines()

    assert code == 0
    assert json.loads(lines[1])["task"] == "second", "--last defaults to the newest record"


async def test_show_reads_the_newest_file_unless_one_is_named(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path))
    older = results_path("agent-local-older.jsonl")
    newer = results_path("agent-local-newer.jsonl")
    append_record(older, _record("from the older file", 1.0))
    append_record(newer, _record("from the newer file", 2.0))
    os.utime(older, (1, 1))
    os.utime(newer, (2, 2))

    assert await agent_cli.cmd_show(agent_cli._parse(["show"])) == 0
    assert "from the newer file" in capsys.readouterr().out

    assert await agent_cli.cmd_show(agent_cli._parse(["show", "--model", "older"])) == 0
    assert "from the older file" in capsys.readouterr().out

    assert await agent_cli.cmd_show(agent_cli._parse(["show", "--model", "absent"])) == 2
    assert "no agent records" in capsys.readouterr().err


async def test_show_finds_the_record_of_a_gateway_model(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    """A model id with a slash is one file name, written and read back the same way."""
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path))
    append_record(results_path("agent-openai-openai/gpt-4o-mini.jsonl"),
                  _record("a hosted question", 1.0))

    for argv in (["show", "--provider", "openai", "--model", "openai/gpt-4o-mini"],
                 ["show", "--model", "openai/gpt-4o-mini"]):
        assert await agent_cli.cmd_show(agent_cli._parse(argv)) == 0
        assert "task: a hosted question" in capsys.readouterr().out


async def test_show_says_which_line_it_could_not_read(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path))
    path = results_path("agent-local-occ-4b.jsonl")
    append_record(path, _record("first", 1.0))
    with path.open("a", encoding="utf-8") as fh:
        fh.write("this is not a record\n")
    append_record(path, _record("third", 3.0))

    code = await agent_cli.cmd_show(agent_cli._parse(["show"]))

    assert code == 2
    assert "cannot read" in capsys.readouterr().err


async def test_show_with_nothing_to_read_says_so(monkeypatch: pytest.MonkeyPatch,
                                                 tmp_path: Path,
                                                 capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "empty"))

    code = await agent_cli.cmd_show(agent_cli._parse(["show"]))

    assert code == 2
    assert "no agent records" in capsys.readouterr().err
