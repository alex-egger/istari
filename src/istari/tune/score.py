"""One question, one run, and four verdicts that stay apart.

A measurement that collapses its judges into one number cannot be argued with.
This one keeps them separate, because they fail for different reasons and a
later step will treat them differently:

  validator  the harness's own check of the artifact against the filesystem
  key        the answer key for the question: cites, strings, abstention
  trace      what the trajectory shows: answered, cited what it read, no secrets
  judge      the rubric, for what none of the three can decide

Only the first three are deterministic. The record is what an evaluation leaves
behind, one line per question in bench-results/eval-<provider>-<model>.jsonl, and
the summary is what a set of records adds up to.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from istari.agent.schema import Artifact, StopReason
from istari.agent.trajectory import RunEnd, TrajectoryEntry
from istari.agent.validate import Finding, Verdict
from istari.results import append_record, read_records, results_path

from .judge import RUBRIC_ITEMS, Judgement, RubricJudge
from .tasks import Task, check_answer
from .trace import (
    TRACE_CHECKS,
    TraceCounts,
    check_trace,
    read_evidence,
    trace_counts,
    trajectory_end,
    trajectory_messages,
    trajectory_start,
    trajectory_verdict,
)


class EvalRecord(BaseModel):
    """One line of bench-results/eval-<provider>-<model>.jsonl.

    stopped is None for a trajectory with no end entry: the run was killed
    before it could say how it ended, which is not the same as its having ended
    in error.
    """

    model_config = ConfigDict(extra="forbid")

    task_id: str
    question: str
    provider: str
    model: str
    root: str
    run_id: str = Field(
        default="",
        description="The trajectory's run id. Empty in a record written before runs "
                    "were identified; such a record is never taken for a duplicate.")
    stopped: StopReason | None
    error: str | None
    artifact: Artifact | None
    validator: Verdict | None
    key: Verdict
    key_sha256: str = Field(
        default="",
        description="Digest of the answer key this run was scored against, so a re-score "
                    "after the keys changed is a different record, not a second copy.")
    trace: Verdict
    counts: TraceCounts
    judge: Judgement | None
    trajectory: str
    at: float


@dataclass(frozen=True, slots=True)
class Summary:
    """What a set of records adds up to, for one model."""

    provider: str
    model: str
    runs: int
    key_passed: int
    validator_passed: int
    trace_passed: tuple[tuple[str, int], ...]
    judged: int
    rubric_means: tuple[tuple[str, float], ...]
    rubric_total: float
    mean_tool_calls: float
    tool_errors: int
    budget_exhausted: int
    context_refused: int
    context_exhausted: int
    fallback_reports: int
    checkpoints: int
    excluded: int


def key_digest(task: Task) -> str:
    """The digest of the key this task is scored with."""
    return hashlib.sha256(task.key.model_dump_json().encode("utf-8")).hexdigest()


def by_question(tasks: Sequence[Task]) -> dict[str, Task]:
    """The set keyed by the question as a trajectory records it."""
    return {task.question.strip(): task for task in tasks}


def _artifact(end: RunEnd | None) -> Artifact | None:
    """The end entry's artifact as the model the loop produced, or None."""
    if end is None or end.artifact is None:
        return None
    try:
        return Artifact.model_validate(end.artifact)
    except ValidationError:
        return None


def _validator(entries: Sequence[TrajectoryEntry]) -> Verdict | None:
    """The verdict the harness recorded in the trajectory, or None if it never judged."""
    entry = trajectory_verdict(entries)
    if entry is None:
        return None
    return Verdict(passed=entry.passed,
                   findings=[Finding.model_validate(finding) for finding in entry.findings])


async def score_run(task: Task, entries: Sequence[TrajectoryEntry], *, trajectory: Path,
                    judge: RubricJudge | None = None) -> EvalRecord:
    """Judge one run against one question, and leave the four verdicts apart.

    The validator's verdict is read back from the trajectory rather than
    recomputed: it is what the harness decided about the repository as it was
    when the run happened, and a later checkout is not evidence about that.
    """
    start, end = trajectory_start(entries), trajectory_end(entries)
    if start is None:
        raise ValueError(f"{trajectory} has no header: there is no run to score")
    artifact = _artifact(end)
    judgement = await judge.judge(task.question, entries) if judge is not None else None
    return EvalRecord(
        task_id=task.id, question=task.question, provider=start.provider, model=start.model,
        root=start.root, run_id=start.id, stopped=end.stopped if end is not None else None,
        error=end.error if end is not None else None, artifact=artifact,
        validator=_validator(entries),
        key=check_answer(task, artifact,
                         evidence=read_evidence(trajectory_messages(entries), start.root)),
        key_sha256=key_digest(task),
        trace=check_trace(entries), counts=trace_counts(entries), judge=judgement,
        trajectory=str(trajectory), at=time.time())


def eligible(record: EvalRecord) -> bool:
    """Whether a rejection sampler would keep this run on the evidence here.

    The deterministic verdicts only: a run a judge liked is still a run that
    cited a file it never read. Nor is a run whose answer came from the fallback
    reporter the agent's answer: the reporter is a second model call over the
    transcript, and keeping the run would train on that call instead. What
    rubric score a run needs is a later step's decision, and is not made here.
    """
    return (record.validator is not None and record.validator.passed
            and record.key.passed and record.trace.passed
            and not record.counts.fallback_report)


def _passed(verdict: Verdict, name: str) -> bool:
    return any(finding.name == name and finding.passed for finding in verdict.findings)


def summarise(records: Sequence[EvalRecord]) -> list[Summary]:
    """What the records add up to, one summary per model, in the order first seen.

    A directory of trajectories can hold runs of more than one model, and a mean
    over both would describe neither.
    """
    grouped: dict[tuple[str, str], list[EvalRecord]] = {}
    for record in records:
        grouped.setdefault((record.provider, record.model), []).append(record)
    return [_summarise(provider, model, group)
            for (provider, model), group in grouped.items()]


def _summarise(provider: str, model: str, records: Sequence[EvalRecord]) -> Summary:
    runs = len(records)
    judged = [record.judge.rubric for record in records
              if record.judge is not None and record.judge.rubric is not None]
    return Summary(
        provider=provider, model=model, runs=runs,
        key_passed=sum(1 for record in records if record.key.passed),
        validator_passed=sum(1 for record in records
                             if record.validator is not None and record.validator.passed),
        trace_passed=tuple(
            (name, sum(1 for record in records if _passed(record.trace, name)))
            for name in TRACE_CHECKS),
        judged=len(judged),
        rubric_means=tuple(
            (name, sum(getattr(rubric, name).score for rubric in judged) / len(judged))
            for name in RUBRIC_ITEMS) if judged else (),
        rubric_total=sum(rubric.total for rubric in judged) / len(judged) if judged else 0.0,
        mean_tool_calls=sum(record.counts.tool_calls for record in records) / runs if runs else 0.0,
        tool_errors=sum(record.counts.tool_errors for record in records),
        budget_exhausted=sum(1 for record in records if record.counts.budget_exhausted),
        context_refused=sum(1 for record in records if record.counts.context_refused),
        context_exhausted=sum(1 for record in records if record.stopped == "context_exhausted"),
        fallback_reports=sum(1 for record in records if record.counts.fallback_report),
        checkpoints=sum(record.counts.checkpoints for record in records),
        excluded=sum(1 for record in records if not eligible(record)),
    )


def _judged_by(record: EvalRecord) -> tuple[str, str, str] | None:
    judge = record.judge
    return None if judge is None else (judge.provider, judge.model, judge.rubric_sha256)


def already_recorded(record: EvalRecord, path: Path) -> bool:
    """Whether this exact scoring is already in the file at path.

    One run, one key, one judge is one measurement. Scoring the same
    trajectories again and appending the result would count every run twice in
    anything that reads the file, so the second copy is not written. A re-score
    against a changed key, or by a different judge, is a different measurement
    and is kept.
    """
    if not record.run_id:
        return False
    identity = (record.run_id, record.key_sha256, _judged_by(record))
    return any((other.run_id, other.key_sha256, _judged_by(other)) == identity
               for other in read_records(path, EvalRecord, label="eval record"))


def append_eval(record: EvalRecord) -> Path | None:
    """Append one record to the file for the model that ran, unless it is already there.

    Returns the path, or None when the file already held this scoring.
    """
    path = results_path(f"eval-{record.provider}-{record.model}.jsonl")
    if already_recorded(record, path):
        return None
    append_record(path, record)
    return path
