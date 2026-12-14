"""Scoring a run against a question, and what a set of records adds up to.

The loop, the tools, the validator and the trajectory writer are the real ones;
the models are scripted. What is asserted is that the four verdicts stay apart,
that a record says what it measured, and that a run scored the same way twice
is one measurement rather than two.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage

from istari.agent.react import run_agent
from istari.agent.trajectory import TrajectoryWriter, read_trajectory
from istari.agent.validate import Finding, Verdict, validate_artifact
from istari.tune.judge import RUBRIC_ITEMS, Judgement, Rubric, RubricJudge
from istari.tune.score import (
    EvalRecord,
    append_eval,
    by_question,
    eligible,
    key_digest,
    score_run,
    summarise,
)
from istari.tune.tasks import AnswerKey, Task, load_tasks
from istari.tune.trace import TRACE_CHECKS, TraceCounts
from tests.support.fake_chat import ScriptedChatModel, artifact_call, tool_call
from tests.support.tune import (
    AGENT,
    JUDGE,
    TASKS,
    Investigator,
    eval_records,
    judging_model,
    repo,
    tasks_file,
)


def _task(tmp_path: Path, question: str):
    return by_question(load_tasks(tasks_file(tmp_path)))[question]


async def _one_run(tmp_path: Path, question: str, model: BaseChatModel, *,
                   judge: RubricJudge | None = None, verdict: bool = True) -> EvalRecord:
    """One run through the real loop, scored against the question it was asked."""
    root = repo(tmp_path)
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
    record = await _one_run(tmp_path, "What is the spare value in notes.md?", Investigator())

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
                                     model=AGENT, root=repo(tmp_path))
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
    judge = RubricJudge(judging_model(), provider="local", model_name=JUDGE)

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
    ({"counts": TraceCounts(fallback_report=True)}, False),
])
def test_a_run_is_eligible_only_when_every_deterministic_check_passes(
        changes: dict[str, Any], kept: bool) -> None:
    assert eligible(_record(**changes)) is kept


async def test_a_record_says_which_run_and_which_key_it_scored(tmp_path: Path) -> None:
    record = await _one_run(tmp_path, "What does notes.md say?", Investigator())

    assert record.run_id == Path(record.trajectory).stem
    assert record.key_sha256 == key_digest(_task(tmp_path, "What does notes.md say?"))


def test_a_key_digest_follows_the_key() -> None:
    one = Task(id="a", question="q?", key=AnswerKey(contains=["42"]))
    same = Task(id="a", question="q?", key=AnswerKey(contains=["42"]))
    other = Task(id="a", question="q?", key=AnswerKey(contains=["7"]))

    assert key_digest(one) == key_digest(same)
    assert key_digest(one) != key_digest(other)


def test_the_same_run_scored_the_same_way_is_not_recorded_twice(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    scored = _record(run_id="run-1", key_sha256="a" * 64)

    assert append_eval(scored) is not None
    assert append_eval(scored) is None, "one run, one key, one judge is one measurement"
    assert append_eval(_record(run_id="run-1", key_sha256="b" * 64)) is not None
    assert append_eval(_record(run_id="run-1", key_sha256="a" * 64,
                               judge=_judgement())) is not None
    assert append_eval(_record(run_id="run-2", key_sha256="a" * 64)) is not None
    assert append_eval(_record(run_id="", key_sha256="a" * 64)) is not None
    assert append_eval(_record(run_id="", key_sha256="a" * 64)) is not None

    assert len(eval_records(tmp_path)) == 6, "a record with no run id is never a duplicate"


async def test_a_run_answered_by_the_fallback_reporter_is_not_eligible(tmp_path: Path) -> None:
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[tool_call("read_file", {"path": "notes.md"}, "r1")]),
        AIMessage(content="It says the answer is 42."),
        AIMessage(content="", tool_calls=[artifact_call({
            "summary": "notes.md says the answer is 42.", "files_touched": ["notes.md"],
            "risks": ["none"], "confidence": 0.9})]),
    ])

    record = await _one_run(tmp_path, "What does notes.md say?", model)

    assert record.counts.fallback_report
    assert record.validator is not None and record.validator.passed
    assert record.key.passed and record.trace.passed
    assert not eligible(record), "the answer is the reporter's, not the agent's"


class Lister(ScriptedChatModel):
    """Lists the root, then says there is no database and cites the root."""

    def _next(self, messages: list[BaseMessage], **kwargs: Any) -> AIMessage:
        if any(getattr(m, "type", "") == "tool" for m in messages):
            return AIMessage(content="", tool_calls=[artifact_call({
                "summary": "There is no database: the records are JSONL files.",
                "files_touched": ["."], "risks": ["none"], "confidence": 0.8})])
        return AIMessage(content="", tool_calls=[tool_call("list_dir", {"path": "."}, "l1")])


async def test_an_abstention_that_only_listed_a_directory_is_not_evidence(
        tmp_path: Path) -> None:
    record = await _one_run(tmp_path, "Which database stores the records?", Lister())

    assert record.key.failed_names == ("evidence",)
    assert record.validator is not None and "files_exist" in record.validator.failed_names
    assert record.trace.passed, "the root was listed, which is what the trace check sees"
    assert not eligible(record)

