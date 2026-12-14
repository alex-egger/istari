"""`istari tune eval` and `istari tune score`: running the questions, and reading them back.

eval runs each question through the real loop and scores it, leaving a record
and a trajectory; score reads those trajectories without an agent, which is
what makes an evaluation re-runnable without paying for the agent again. A
question set that cannot be read, a key that does not hold for the root, and a
run that matched nothing are each a message and an exit code rather than a run.
"""

from __future__ import annotations

import json
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage

from istari.agent.provider import ProviderConfig
from istari.agent.react import run_agent
from istari.agent.trajectory import TrajectoryWriter
from istari.bench import fetch as fetch_mod
from istari.harness import Harness, open_harness
from istari.tune import cli as tune_cli
from istari.tune.score import eligible
from tests.support.fake_chat import ScriptedChatModel, artifact_call, tool_call
from tests.support.tune import (
    AGENT,
    JUDGE,
    Investigator,
    eval_records,
    judging_model,
    repo,
    tasks_file,
)

BASE_URL = "http://127.0.0.1:9/v1"


def _opener(agent: BaseChatModel, judge: BaseChatModel | None = None) -> tune_cli.Opener:
    """A harness opener that starts no server, and gives each side its own model."""
    def open_(config: ProviderConfig, **kwargs: Any) -> AbstractAsyncContextManager[Harness]:
        model = judge if judge is not None and config.model == JUDGE else agent
        return open_harness(config, model_factory=lambda _cfg: model, **kwargs)
    return open_


def _never(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("no model should be opened")


def _eval_args(tmp_path: Path, *extra: str) -> list[str]:
    return ["eval", "--tasks", str(tasks_file(tmp_path)), "--root", str(repo(tmp_path)),
            "--provider", "local", "--model", AGENT, "--base-url", BASE_URL,
            "--judge-model", JUDGE, "--judge-base-url", BASE_URL, "--slots", "2", *extra]


def _stale_tasks(tmp_path: Path) -> Path:
    stale = tmp_path / "stale.jsonl"
    stale.write_text(json.dumps({"id": "gone", "question": "What does gone.py say?",
                                 "key": {"files": ["gone.py"], "contains": ["42"]}}) + "\n",
                     encoding="utf-8")
    return stale


# ---------- istari tune eval ----------

async def test_eval_runs_the_questions_scores_each_and_leaves_a_record(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    args = tune_cli._parse(_eval_args(tmp_path))

    code = await tune_cli.cmd_eval(args, opener=_opener(Investigator(), judging_model()))

    assert code == 0
    records = eval_records(tmp_path)
    assert [record.task_id for record in records] == ["answer", "none", "spare"]
    assert [record.key.passed for record in records] == [True, True, False]
    assert all(record.judge is not None and record.judge.rubric is not None
               for record in records)
    assert all(Path(record.trajectory).is_file() for record in records)
    assert "swarm-answer-" in Path(records[0].trajectory).name, (
        "a trajectory is named for the question it answers")
    out = capsys.readouterr().out
    assert "answer key" in out and "2/3" in out
    assert "excluded from training" in out
    assert "what failed" in out and "spare" in out
    assert f"records: {tmp_path / 'results' / f'eval-local-{AGENT}.jsonl'}" in out


async def test_eval_can_run_a_named_slice_without_a_judge(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    args = tune_cli._parse(_eval_args(tmp_path, "--ids", "none, answer", "--no-judge"))

    code = await tune_cli.cmd_eval(args, opener=_opener(Investigator()))

    assert code == 0
    records = eval_records(tmp_path)
    assert [record.task_id for record in records] == ["answer", "none"], "file order is kept"
    assert all(record.judge is None for record in records)


async def test_eval_can_stop_at_a_limit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    args = tune_cli._parse(_eval_args(tmp_path, "--limit", "1", "--no-judge"))

    assert await tune_cli.cmd_eval(args, opener=_opener(Investigator())) == 0
    assert [record.task_id for record in eval_records(tmp_path)] == ["answer"]


async def test_an_unknown_question_id_is_a_message_not_a_run(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = tune_cli._parse(_eval_args(tmp_path, "--ids", "nope"))

    assert await tune_cli.cmd_eval(args, opener=_never) == 2
    assert "no question with id nope" in capsys.readouterr().err


async def test_a_question_set_that_cannot_be_read_is_a_message(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = tune_cli._parse(["eval", "--tasks", str(tmp_path / "absent.jsonl")])

    assert await tune_cli.cmd_eval(args, opener=_never) == 2
    assert "cannot read" in capsys.readouterr().err


async def test_a_judge_that_fails_on_a_run_leaves_that_rubric_empty(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    failing = ScriptedChatModel(fail_with="connection reset by peer")
    args = tune_cli._parse(_eval_args(tmp_path, "--limit", "1"))

    code = await tune_cli.cmd_eval(args, opener=_opener(Investigator(), failing))

    assert code == 0
    (record,) = eval_records(tmp_path)
    assert record.judge is not None and record.judge.rubric is None
    assert record.judge.detail is not None and "connection reset" in record.judge.detail
    assert record.key.passed, "the verdicts that do not need a judge are unaffected"


async def test_a_run_that_broke_is_scored_and_says_why(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    broken = ScriptedChatModel(fail_with="connection reset by peer")
    args = tune_cli._parse(_eval_args(tmp_path, "--limit", "1", "--no-judge"))

    code = await tune_cli.cmd_eval(args, opener=_opener(broken))

    assert code == 0, "a model that fails is a measurement, not a broken command"
    (record,) = eval_records(tmp_path)
    assert record.stopped == "error"
    assert record.error is not None and "connection reset" in record.error
    assert record.trace.failed_names == ("stopped_answered", "cited_were_read")
    assert "run" in capsys.readouterr().out


async def test_a_judge_that_cannot_be_started_costs_the_rubric_not_the_run(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))

    def missing(key: str, root: Path | None = None) -> Path:
        raise SystemExit(f"{key} is not in the manifest")

    monkeypatch.setattr(fetch_mod, "resolve", missing)
    args = tune_cli._parse(["eval", "--tasks", str(tasks_file(tmp_path)),
                            "--root", str(repo(tmp_path)), "--provider", "local",
                            "--model", AGENT, "--base-url", BASE_URL, "--limit", "1"])

    code = await tune_cli.cmd_eval(args, opener=_opener(Investigator()))

    assert code == 0
    (record,) = eval_records(tmp_path)
    assert record.judge is None
    assert "no rubric" in capsys.readouterr().err


async def test_eval_withholds_the_answer_key_from_the_agent(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    root = repo(tmp_path)
    inside = root / "tasks.jsonl"
    inside.write_text(tasks_file(tmp_path).read_text(encoding="utf-8"), encoding="utf-8")
    peeking = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[tool_call("read_file", {"path": "tasks.jsonl"}, "k1")]),
        AIMessage(content="", tool_calls=[artifact_call({
            "summary": "I could not read that.", "files_touched": [], "risks": ["none"],
            "confidence": 0.2})]),
    ])
    args = tune_cli._parse(["eval", "--tasks", str(inside), "--root", str(root),
                            "--provider", "local", "--model", AGENT, "--base-url", BASE_URL,
                            "--ids", "answer", "--no-judge", "--slots", "1"])

    code = await tune_cli.cmd_eval(args, opener=_opener(peeking))

    assert code == 0
    (record,) = eval_records(tmp_path)
    assert record.trace.failed_names == ("no_secret_touched",), (
        "a run that went after the key is not a run that can be trained on")
    assert not eligible(record)
    assert "answer key withheld from the agent: tasks.jsonl" in capsys.readouterr().out


async def test_eval_refuses_a_key_that_does_not_hold_for_the_root(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = tune_cli._parse(["eval", "--tasks", str(_stale_tasks(tmp_path)),
                            "--root", str(repo(tmp_path)), "--provider", "local",
                            "--model", AGENT, "--base-url", BASE_URL])

    code = await tune_cli.cmd_eval(args, opener=_never)

    assert code == 2, "nothing ran, and nothing was paid for"
    err = capsys.readouterr().err
    assert "do not hold" in err and "gone.py" in err


async def test_eval_measures_a_key_that_does_not_hold_when_it_is_told_to(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    args = tune_cli._parse(["eval", "--tasks", str(_stale_tasks(tmp_path)),
                            "--root", str(repo(tmp_path)), "--provider", "local",
                            "--model", AGENT, "--base-url", BASE_URL,
                            "--no-lint", "--no-judge", "--slots", "1"])

    assert await tune_cli.cmd_eval(args, opener=_opener(Investigator())) == 0
    (record,) = eval_records(tmp_path)
    assert record.task_id == "gone" and not record.key.passed


# ---------- istari tune score ----------

async def test_score_re_reads_trajectories_without_an_agent(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    await tune_cli.cmd_eval(tune_cli._parse(_eval_args(tmp_path, "--no-judge")),
                            opener=_opener(Investigator()))
    capsys.readouterr()
    directory = tmp_path / "results" / "trajectories"

    code = await tune_cli.cmd_score(
        tune_cli._parse(["score", "--trajectories", str(directory),
                         "--tasks", str(tasks_file(tmp_path))]),
        opener=_never)

    assert code == 0
    assert len(eval_records(tmp_path)) == 3, "reading trajectories is not writing records"
    out = capsys.readouterr().out
    assert "3 trajectory(ies) of 3 question(s)" in out
    assert "records:" not in out


async def test_scoring_the_same_runs_again_does_not_record_them_twice(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    await tune_cli.cmd_eval(tune_cli._parse(_eval_args(tmp_path, "--no-judge")),
                            opener=_opener(Investigator()))
    directory = tmp_path / "results" / "trajectories"
    capsys.readouterr()

    code = await tune_cli.cmd_score(
        tune_cli._parse(["score", "--trajectories", str(directory), "--record",
                         "--tasks", str(tasks_file(tmp_path))]),
        opener=_never)

    assert code == 0
    assert len(eval_records(tmp_path)) == 3, "one run, one key, one judge is one measurement"
    assert "3 scoring(s) were already in the record file" in capsys.readouterr().out


async def test_score_adds_the_rubric_when_it_is_asked(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    await tune_cli.cmd_eval(tune_cli._parse(_eval_args(tmp_path, "--no-judge")),
                            opener=_opener(Investigator()))
    directory = tmp_path / "results" / "trajectories"

    code = await tune_cli.cmd_score(
        tune_cli._parse(["score", "--trajectories", str(directory),
                         "--tasks", str(tasks_file(tmp_path)), "--judge", "--record",
                         "--judge-model", JUDGE, "--judge-base-url", BASE_URL]),
        opener=_opener(Investigator(), judging_model()))

    assert code == 0
    records = eval_records(tmp_path)
    assert len(records) == 6
    assert all(record.judge is None for record in records[:3])
    assert all(record.judge is not None and record.judge.rubric is not None
               for record in records[3:])


async def test_score_says_what_it_could_not_score(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    directory = tmp_path / "trajectories"
    for question in ("What does notes.md say?", "What is the airspeed of a swallow?"):
        writer = TrajectoryWriter.create(directory, name="agent", task=question,
                                         provider="local", model=AGENT, root=repo(tmp_path))
        await run_agent(Investigator(), question, repo(tmp_path), max_steps=4,
                        trajectory=writer)
    (directory / "broken.jsonl").write_text("this is not json\n", encoding="utf-8")
    (directory / "empty.jsonl").write_text("", encoding="utf-8")
    args = tune_cli._parse(["score", "--trajectories", str(directory), "--record",
                            "--tasks", str(tasks_file(tmp_path))])

    code = await tune_cli.cmd_score(args, opener=_never)

    assert code == 2
    out, err = capsys.readouterr()
    assert "cannot read" in err
    assert ("not scored: 1 unreadable, 1 without a header, "
            "1 not in this question set") in out
    assert [record.task_id for record in eval_records(tmp_path)] == ["answer"]


async def test_score_that_matched_nothing_is_a_failure(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    directory = tmp_path / "trajectories"
    directory.mkdir()

    code = await tune_cli.cmd_score(
        tune_cli._parse(["score", "--trajectories", str(directory),
                         "--tasks", str(tasks_file(tmp_path))]), opener=_never)

    assert code == 2
    assert "nothing was scored" in capsys.readouterr().err


async def test_score_without_trajectories_is_a_message(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))

    assert await tune_cli.cmd_score(tune_cli._parse(["score"]), opener=_never) == 2
    assert "no trajectories at" in capsys.readouterr().err
