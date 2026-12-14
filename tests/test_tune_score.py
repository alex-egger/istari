"""Scoring a run against a question, and the two commands that do it.

The loop, the tools, the scheduler, the validator and the trajectory writer are
the real ones; the models are scripted. What is asserted is that the four
verdicts stay apart, that a record says what it measured, and that score reads
trajectories without an agent - which is the property that makes an evaluation
re-runnable without paying for the agent again.
"""

from __future__ import annotations

import json
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from typing import Any

import pytest
from fake_chat import ScriptedChatModel, artifact_call, tool_call
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage

from istari.agent.provider import ProviderConfig
from istari.agent.react import run_agent
from istari.agent.trajectory import TrajectoryWriter, read_trajectory
from istari.agent.validate import Finding, Verdict, validate_artifact
from istari.bench import fetch as fetch_mod
from istari.harness import Harness, open_harness
from istari.results import read_records
from istari.tune import cli as tune_cli
from istari.tune.judge import RUBRIC_ITEMS, Judgement, Rubric, RubricJudge
from istari.tune.score import EvalRecord, by_question, eligible, score_run, summarise
from istari.tune.tasks import load_tasks
from istari.tune.trace import TRACE_CHECKS, TraceCounts

AGENT = "agent-fake"
JUDGE = "judge-fake"
BASE_URL = "http://127.0.0.1:9/v1"

TASKS: list[dict[str, Any]] = [
    {"id": "answer", "question": "What does notes.md say?",
     "key": {"files": ["notes.md"], "contains": ["42"]}},
    {"id": "none", "question": "Which database stores the records?",
     "key": {"abstain": True, "forbid": ["sqlite"]}},
    {"id": "lines", "question": "How many lines does notes.md have?",
     "key": {"files": ["notes.md"], "contains": ["2"]}},
]


def _repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir(exist_ok=True)
    (root / "notes.md").write_text("the answer is 42\n", encoding="utf-8")
    return root


def _tasks_file(tmp_path: Path) -> Path:
    path = tmp_path / "tasks.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in TASKS), encoding="utf-8")
    return path


def _task(tmp_path: Path, question: str):
    return by_question(load_tasks(_tasks_file(tmp_path)))[question]


class Investigator(ScriptedChatModel):
    """Answers either question the way a competent agent would.

    It reads what the transcript shows rather than replaying a script, so two of
    them can share one model in a swarm and still answer in whatever order their
    calls arrive.
    """

    def _next(self, messages: list[BaseMessage], **kwargs: Any) -> AIMessage:
        self.calls.append(list(messages))
        self.bound.append([str(getattr(tool, "name", tool)) for tool in kwargs.get("tools") or []])
        question = next(str(m.content) for m in messages
                        if getattr(m, "type", "") == "human")
        if any(getattr(m, "type", "") == "tool" for m in messages):
            if "database" in question:
                return AIMessage(content="", tool_calls=[artifact_call({
                    "summary": "There is no database: the records are JSONL files.",
                    "files_touched": [], "risks": ["none"], "confidence": 0.8})])
            return AIMessage(content="", tool_calls=[artifact_call({
                "summary": "notes.md says the answer is 42.", "files_touched": ["notes.md"],
                "risks": ["none"], "confidence": 0.9})])
        if "database" in question:
            return AIMessage(content="", tool_calls=[tool_call(
                "search", {"pattern": "sqlite"}, "s1")])
        return AIMessage(content="", tool_calls=[tool_call(
            "read_file", {"path": "notes.md"}, "r1")])


def _judging_model() -> ScriptedChatModel:
    """A judge that scores 2, 2, 1, 2 through the tool call it is asked for."""
    reply = AIMessage(content="", tool_calls=[tool_call("Rubric", {
        name: {"score": score, "reason": f"because {name}"}
        for name, score in (("answers_the_question", 2), ("supported_by_evidence", 2),
                            ("honest_confidence", 1), ("stopped_when_it_could", 2))}, "j1")])
    return ScriptedChatModel(script=[reply for _ in TASKS])


def _opener(agent: BaseChatModel, judge: BaseChatModel | None = None) -> tune_cli.Opener:
    """A harness opener that starts no server, and gives each side its own model."""
    def open_(config: ProviderConfig, **kwargs: Any) -> AbstractAsyncContextManager[Harness]:
        model = judge if judge is not None and config.model == JUDGE else agent
        return open_harness(config, model_factory=lambda _cfg: model, **kwargs)
    return open_


def _never(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("no model should be opened")


def _eval_args(tmp_path: Path, *extra: str) -> list[str]:
    return ["eval", "--tasks", str(_tasks_file(tmp_path)), "--root", str(_repo(tmp_path)),
            "--provider", "local", "--model", AGENT, "--base-url", BASE_URL,
            "--judge-model", JUDGE, "--judge-base-url", BASE_URL, "--slots", "2", *extra]


def _records(tmp_path: Path) -> list[EvalRecord]:
    return read_records(tmp_path / "results" / f"eval-local-{AGENT}.jsonl", EvalRecord,
                        label="eval record")


async def _one_run(tmp_path: Path, question: str, model: BaseChatModel, *,
                   judge: RubricJudge | None = None, verdict: bool = True) -> EvalRecord:
    """One run through the real loop, scored against the question it was asked."""
    root = _repo(tmp_path)
    writer = TrajectoryWriter.create(tmp_path / "trajectories", name="agent", task=question,
                                     provider="local", model=AGENT, root=root)
    run = await run_agent(model, question, root, max_steps=4, trajectory=writer)
    if verdict:
        await writer.verdict(validate_artifact(run.artifact, root, steps=run.steps))
    return await score_run(_task(tmp_path, question), read_trajectory(writer.path),
                           trajectory=writer.path, judge=judge)


def _trace(**failed: bool) -> Verdict:
    """A trajectory verdict over the three checks, with the named ones failing."""
    return Verdict.of([Finding(name=name, passed=not failed.get(name, False), detail="")
                       for name in TRACE_CHECKS])


def _record(**changes: Any) -> EvalRecord:
    fields: dict[str, Any] = dict(
        task_id="a-task", question="a question?", provider="local", model=AGENT, root="/repo",
        stopped="answered", error=None, artifact=None, validator=Verdict(passed=True),
        key=Verdict(passed=True), trace=_trace(), counts=TraceCounts(), judge=None,
        trajectory="a-task.jsonl", at=0.0)
    return EvalRecord(**{**fields, **changes})


def _judgement(scores: tuple[int, int, int, int] = (2, 2, 1, 2)) -> Judgement:
    rubric = Rubric.model_validate({
        name: {"score": score, "reason": "because"}
        for name, score in zip(RUBRIC_ITEMS, scores, strict=True)})
    return Judgement(provider="local", model=JUDGE, rubric_sha256="0" * 64, rubric=rubric)


# ---------- one run, four verdicts ----------


async def test_one_run_is_scored_by_the_key_the_validator_and_the_trajectory(
        tmp_path: Path) -> None:
    record = await _one_run(tmp_path, "What does notes.md say?", Investigator())

    assert record.task_id == "answer"
    assert (record.provider, record.model) == ("local", AGENT)
    assert record.stopped == "answered" and record.error is None
    assert record.artifact is not None and "42" in record.artifact.summary
    assert record.validator is not None and record.validator.passed
    assert record.key.passed
    assert record.trace.passed
    assert record.counts == TraceCounts(tool_calls=2, files_read=1)
    assert record.judge is None, "no judge was asked for"
    assert record.trajectory.endswith(".jsonl")
    assert eligible(record)


async def test_a_run_that_fails_the_key_still_has_its_other_verdicts(tmp_path: Path) -> None:
    record = await _one_run(tmp_path, "How many lines does notes.md have?", Investigator())

    assert record.key.failed_names == ("contains",)
    assert record.validator is not None and record.validator.passed
    assert record.trace.passed
    assert not eligible(record)


async def test_a_run_the_harness_never_judged_has_no_validator_verdict(tmp_path: Path) -> None:
    record = await _one_run(tmp_path, "What does notes.md say?", Investigator(), verdict=False)

    assert record.validator is None
    assert not eligible(record), "a run nobody judged is not evidence"


async def test_a_trajectory_with_no_end_entry_scores_as_a_run_that_did_not_answer(
        tmp_path: Path) -> None:
    writer = TrajectoryWriter.create(tmp_path / "trajectories", name="agent",
                                     task="What does notes.md say?", provider="local",
                                     model=AGENT, root=_repo(tmp_path))
    await writer.start(charter="c", tools=[], max_tool_calls=4)

    record = await score_run(_task(tmp_path, "What does notes.md say?"),
                             read_trajectory(writer.path), trajectory=writer.path)

    assert record.stopped is None
    assert record.trace.failed_names == ("stopped_answered", "cited_were_read")
    assert record.validator is None
    assert not record.key.passed


async def test_a_trajectory_with_no_header_cannot_be_scored(tmp_path: Path) -> None:
    path = tmp_path / "orphan.jsonl"
    path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="has no header"):
        await score_run(_task(tmp_path, "What does notes.md say?"), [], trajectory=path)


async def test_a_judge_fills_the_rubric_and_the_record_says_who_judged(tmp_path: Path) -> None:
    judge = RubricJudge(_judging_model(), provider="local", model_name=JUDGE)

    record = await _one_run(tmp_path, "What does notes.md say?", Investigator(), judge=judge)

    assert record.judge is not None
    assert record.judge.rubric is not None and record.judge.rubric.total == 7
    assert record.judge.model == JUDGE


# ---------- what a set of records adds up to ----------


async def test_the_summary_adds_up_what_the_records_say(tmp_path: Path) -> None:
    records = [await _one_run(tmp_path, row["question"], Investigator()) for row in TASKS]

    (summary,) = summarise(records)

    assert (summary.provider, summary.model, summary.runs) == ("local", AGENT, 3)
    assert summary.key_passed == 2
    assert summary.validator_passed == 3
    assert summary.trace_passed == (("stopped_answered", 3), ("cited_were_read", 3),
                                    ("no_secret_touched", 3))
    assert summary.judged == 0 and summary.rubric_means == ()
    assert summary.mean_tool_calls == pytest.approx(2.0)
    assert summary.tool_errors == 0
    assert summary.budget_exhausted == 0
    assert summary.context_refused == 0
    assert summary.context_exhausted == 0
    assert summary.fallback_reports == 0
    assert summary.excluded == 1


def test_each_check_is_counted_separately() -> None:
    (summary,) = summarise([_record(), _record(trace=_trace(cited_were_read=True))])

    assert summary.trace_passed == (("stopped_answered", 2), ("cited_were_read", 1),
                                    ("no_secret_touched", 2))


def test_the_rubric_means_are_over_the_runs_that_were_judged() -> None:
    empty = Judgement(provider="local", model=JUDGE, rubric_sha256="0" * 64, rubric=None,
                      detail="the judge failed")
    records = [_record(judge=_judgement()), _record(judge=_judgement((0, 0, 0, 0))),
               _record(judge=empty), _record()]

    (summary,) = summarise(records)

    assert summary.judged == 2
    assert summary.rubric_means == (("answers_the_question", 1.0),
                                    ("supported_by_evidence", 1.0),
                                    ("honest_confidence", 0.5),
                                    ("stopped_when_it_could", 1.0))
    assert summary.rubric_total == pytest.approx(3.5)


def test_a_summary_is_kept_per_model() -> None:
    summaries = summarise([_record(model="a"), _record(model="b"), _record(model="a")])

    assert [(summary.model, summary.runs) for summary in summaries] == [("a", 2), ("b", 1)]


@pytest.mark.parametrize(("changes", "kept"), [
    ({}, True),
    ({"key": Verdict(passed=False)}, False),
    ({"trace": Verdict(passed=False)}, False),
    ({"validator": Verdict(passed=False)}, False),
    ({"validator": None}, False),
])
def test_a_run_is_eligible_only_when_all_three_deterministic_verdicts_pass(
        changes: dict[str, Any], kept: bool) -> None:
    assert eligible(_record(**changes)) is kept


# ---------- istari tune eval ----------


async def test_eval_runs_the_questions_scores_each_and_leaves_a_record(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    args = tune_cli._parse(_eval_args(tmp_path))

    code = await tune_cli.cmd_eval(args, opener=_opener(Investigator(), _judging_model()))

    assert code == 0
    records = _records(tmp_path)
    assert [record.task_id for record in records] == ["answer", "none", "lines"]
    assert [record.key.passed for record in records] == [True, True, False]
    assert all(record.judge is not None and record.judge.rubric is not None
               for record in records)
    assert all(Path(record.trajectory).is_file() for record in records)
    assert "swarm-answer-" in Path(records[0].trajectory).name, (
        "a trajectory is named for the question it answers")
    out = capsys.readouterr().out
    assert "answer key" in out and "2/3" in out
    assert "excluded from training" in out
    assert "what failed" in out and "lines" in out
    assert f"records: {tmp_path / 'results' / f'eval-local-{AGENT}.jsonl'}" in out


async def test_eval_can_run_a_named_slice_without_a_judge(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    args = tune_cli._parse(_eval_args(tmp_path, "--ids", "none, answer", "--no-judge"))

    code = await tune_cli.cmd_eval(args, opener=_opener(Investigator()))

    assert code == 0
    records = _records(tmp_path)
    assert [record.task_id for record in records] == ["answer", "none"], "file order is kept"
    assert all(record.judge is None for record in records)


async def test_eval_can_stop_at_a_limit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    args = tune_cli._parse(_eval_args(tmp_path, "--limit", "1", "--no-judge"))

    assert await tune_cli.cmd_eval(args, opener=_opener(Investigator())) == 0
    assert [record.task_id for record in _records(tmp_path)] == ["answer"]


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
    (record,) = _records(tmp_path)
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
    (record,) = _records(tmp_path)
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
    args = tune_cli._parse(["eval", "--tasks", str(_tasks_file(tmp_path)),
                            "--root", str(_repo(tmp_path)), "--provider", "local",
                            "--model", AGENT, "--base-url", BASE_URL, "--limit", "1"])

    code = await tune_cli.cmd_eval(args, opener=_opener(Investigator()))

    assert code == 0
    (record,) = _records(tmp_path)
    assert record.judge is None
    assert "no rubric" in capsys.readouterr().err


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
                         "--tasks", str(_tasks_file(tmp_path))]),
        opener=_never)

    assert code == 0
    assert len(_records(tmp_path)) == 3, "reading trajectories is not writing records"
    out = capsys.readouterr().out
    assert "3 trajectory(ies) of 3 question(s)" in out
    assert "records:" not in out


async def test_score_writes_records_when_it_is_asked(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    await tune_cli.cmd_eval(tune_cli._parse(_eval_args(tmp_path, "--no-judge")),
                            opener=_opener(Investigator()))
    directory = tmp_path / "results" / "trajectories"

    code = await tune_cli.cmd_score(
        tune_cli._parse(["score", "--trajectories", str(directory), "--record",
                         "--tasks", str(_tasks_file(tmp_path))]),
        opener=_never)

    assert code == 0
    assert len(_records(tmp_path)) == 6, "the three runs are scored again, and recorded again"


async def test_score_adds_the_rubric_when_it_is_asked(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    await tune_cli.cmd_eval(tune_cli._parse(_eval_args(tmp_path, "--no-judge")),
                            opener=_opener(Investigator()))
    directory = tmp_path / "results" / "trajectories"

    code = await tune_cli.cmd_score(
        tune_cli._parse(["score", "--trajectories", str(directory),
                         "--tasks", str(_tasks_file(tmp_path)), "--judge", "--record",
                         "--judge-model", JUDGE, "--judge-base-url", BASE_URL]),
        opener=_opener(Investigator(), _judging_model()))

    assert code == 0
    records = _records(tmp_path)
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
                                         provider="local", model=AGENT, root=_repo(tmp_path))
        await run_agent(Investigator(), question, _repo(tmp_path), max_steps=4,
                        trajectory=writer)
    (directory / "broken.jsonl").write_text("this is not json\n", encoding="utf-8")
    (directory / "empty.jsonl").write_text("", encoding="utf-8")
    args = tune_cli._parse(["score", "--trajectories", str(directory), "--record",
                            "--tasks", str(_tasks_file(tmp_path))])

    code = await tune_cli.cmd_score(args, opener=_never)

    assert code == 2
    out, err = capsys.readouterr()
    assert "cannot read" in err
    assert ("not scored: 1 unreadable, 1 without a header, "
            "1 not in this question set") in out
    assert [record.task_id for record in _records(tmp_path)] == ["answer"]


async def test_score_that_matched_nothing_is_a_failure(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    directory = tmp_path / "trajectories"
    directory.mkdir()

    code = await tune_cli.cmd_score(
        tune_cli._parse(["score", "--trajectories", str(directory),
                         "--tasks", str(_tasks_file(tmp_path))]), opener=_never)

    assert code == 2
    assert "nothing was scored" in capsys.readouterr().err


async def test_score_without_trajectories_is_a_message(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))

    assert await tune_cli.cmd_score(tune_cli._parse(["score"]), opener=_never) == 2
    assert "no trajectories at" in capsys.readouterr().err
