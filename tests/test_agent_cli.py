"""The agent front end: a bare question, four subcommands, and what each leaves behind."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from fake_harness import FakeHarness

from istari.agent import cli as agent_cli
from istari.agent.record import RunRecord
from istari.agent.validate import Finding, Verdict
from istari.results import append_record, read_records, results_path

PASSING = Verdict.of([Finding(name="produced", passed=True, detail="structured artifact returned")])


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
    records = read_records(results_path("agent-local-fake.jsonl"), RunRecord)
    assert [record.task for record in records] == ["what is this?"]
    assert records[0].verdict.passed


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


async def test_show_with_nothing_to_read_says_so(monkeypatch: pytest.MonkeyPatch,
                                                 tmp_path: Path,
                                                 capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "empty"))

    code = await agent_cli.cmd_show(agent_cli._parse(["show"]))

    assert code == 2
    assert "no agent records" in capsys.readouterr().err
