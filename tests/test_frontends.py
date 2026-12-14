"""What the three front ends share: flags, verdict line, exit codes, records.

These were three copies of the same code until the refactor, and the copies were
untested. The assertions here are the contract the copies had to keep.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

import istari
from istari import cli as shared
from istari.agent import cli as agent_cli
from istari.agent.react import DEFAULT_MAX_STEPS
from istari.agent.record import RunRecord
from istari.agent.schema import AgentRun
from istari.agent.validate import Finding, Verdict
from istari.bench import fetch as fetch_mod
from istari.bench.server import default_threads
from istari.builder import cli as build_cli
from istari.builder.record import BuildRecord
from istari.swarm import cli as swarm_cli
from istari.tokens import DEFAULT_MAX_TOKENS
from istari.tui import cli as tui_cli

PASSING = Verdict.of([Finding(name="produced", passed=True, detail="structured artifact returned")])
FAILING = Verdict.of([Finding(name="produced", passed=False, detail="no structured artifact")])


# ---------- flags ----------

def test_the_three_front_ends_share_their_model_and_serving_defaults() -> None:
    parsed = [agent_cli._parse(["ask", "a question"]),
              build_cli._parse(["a change"]),
              swarm_cli._parse(["q1", "q2"])]

    for args in parsed:
        assert (args.provider, args.model, args.base_url) == (None, None, None)
        assert args.steps == DEFAULT_MAX_STEPS
        assert (args.slots, args.threads, args.ctx_per_slot) == (4, default_threads(), 8192)
        assert (args.max_tokens, args.temperature) == (DEFAULT_MAX_TOKENS, 0.0)
    assert swarm_cli._parse(["q1", "q2"]).task == ["q1", "q2"]


async def test_a_configuration_error_is_a_message_and_exit_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    args = agent_cli._parse(["ask", "a question", "--provider", "openai"])

    assert await agent_cli.cmd_ask(args) == 2
    assert "cannot reach a model" in capsys.readouterr().err
    assert await swarm_cli._amain(["q1", "--provider", "openai"]) == 2
    assert "cannot reach a model" in capsys.readouterr().err
    assert await build_cli._amain(["a change", "--provider", "openai"]) == 2
    assert "cannot reach a model" in capsys.readouterr().err


def test_the_tui_does_not_start_without_a_model(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(tui_cli, "IstariApp",
                        lambda *args, **kwargs: pytest.fail("no app without a model"))

    assert tui_cli.main(["--provider", "openai"]) == 2
    assert "cannot reach a model" in capsys.readouterr().err


def test_checkpointing_is_off_unless_a_run_asks_for_it() -> None:
    """The default is a measured decision: the slice did not show a gain, so it stays off."""
    plain = [agent_cli._parse(["ask", "a question"]),
             build_cli._parse(["a change"]),
             swarm_cli._parse(["q1", "q2"])]
    asked = [agent_cli._parse(["ask", "a question", "--checkpoint"]),
             build_cli._parse(["a change", "--checkpoint"]),
             swarm_cli._parse(["q1", "q2", "--checkpoint"])]

    assert all(args.checkpoint is False for args in plain)
    assert all(args.checkpoint is True for args in asked)


def test_a_flag_helper_keeps_the_help_it_is_given() -> None:
    parser = argparse.ArgumentParser()
    shared.add_model_args(parser, steps_help="tool-call budget per task")
    shared.add_serving_args(parser, slots_help="agents in flight at once")

    args = parser.parse_args([])
    text = parser.format_help()

    assert args.steps == DEFAULT_MAX_STEPS and args.slots == 4
    assert "tool-call budget per task" in text
    assert "agents in flight at once" in text


def test_the_dispatcher_prints_usage_without_a_command(capsys: pytest.CaptureFixture[str]) -> None:
    assert istari.main([]) == 0
    assert "usage: istari <command>" in capsys.readouterr().out


# ---------- verdict and exit code ----------

def test_print_verdict_reports_the_stop_and_every_finding(capsys: pytest.CaptureFixture[str]) -> None:
    run = AgentRun(task="t", stopped="max_steps", error="boom")
    verdict = Verdict.of([Finding(name="produced", passed=True, detail="ok"),
                          Finding(name="files_exist", passed=False, detail="not found: x")])

    shared.print_verdict(run, verdict)

    lines = capsys.readouterr().out.splitlines()
    assert lines[1] == "stopped: max_steps"
    assert lines[2] == "  boom"
    assert lines[3].startswith("  PASS  produced") and lines[3].endswith("ok")
    assert lines[4].startswith("  FAIL  files_exist") and lines[4].endswith("not found: x")
    assert lines[5] == "verdict: FAIL"


def test_exit_code_separates_a_broken_run_from_a_failed_verdict() -> None:
    for stopped in ("error", "context_exhausted"):
        # A transport failure is not a verdict on the model, whatever the
        # validator made of the empty artifact.
        assert shared.exit_code(AgentRun(task="t", stopped=stopped), PASSING) == 2
        assert shared.exit_code(AgentRun(task="t", stopped=stopped), FAILING) == 2

    answered = AgentRun(task="t", stopped="answered")
    assert shared.exit_code(answered, PASSING) == 0
    assert shared.exit_code(answered, FAILING) == 1


def test_failed_names_lists_only_the_checks_that_did_not_pass() -> None:
    verdict = Verdict.of([Finding(name="produced", passed=True, detail="ok"),
                          Finding(name="files_exist", passed=False, detail="missing"),
                          Finding(name="paths_inside_root", passed=False, detail="escape")])

    assert verdict.failed_names == ("files_exist", "paths_inside_root")
    assert PASSING.failed_names == ()


# ---------- records ----------

def test_a_run_record_keeps_the_field_order_of_the_existing_files() -> None:
    record = RunRecord(task="t", provider="local", model="occ-4b", root=".", steps=[],
                       artifact=None, stopped="answered", error=None, verdict=PASSING, at=1.0)

    assert list(record.model_dump()) == ["task", "provider", "model", "root", "steps",
                                         "artifact", "stopped", "error", "verdict", "at"]


def test_a_build_record_carries_no_machine_path() -> None:
    record = BuildRecord(task="t", provider="local", model="occ-4b", agent="builder-1",
                         branch="istari/builder-1", steps=[], artifact=None,
                         stopped="answered", error=None, verdict=PASSING, merge=None, at=1.0)

    dumped = record.model_dump_json()
    assert "worktree" not in dumped
    assert "/home/" not in dumped, "a committed record must not carry a home directory"


# ---------- ordering ----------

async def test_missing_weights_cost_a_message_not_a_worktree(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The builder resolves weights before it creates anything."""

    class _NoWorktrees:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        async def acquire(self, *args: object, **kwargs: object) -> None:
            pytest.fail("a missing manifest must not leave a worktree behind")

    def missing(*args: object, **kwargs: object) -> Path:
        raise SystemExit("occ-4b is not in the manifest - run 'python -m istari.bench fetch' first")

    monkeypatch.delenv("ISTARI_PROVIDER", raising=False)
    monkeypatch.delenv("ISTARI_LOCAL_MODEL", raising=False)
    monkeypatch.setattr(fetch_mod, "resolve", missing)
    monkeypatch.setattr(build_cli, "WorktreePool", _NoWorktrees)

    with pytest.raises(SystemExit, match="not in the manifest"):
        await build_cli._amain(["make it work", "--root", str(tmp_path)])
