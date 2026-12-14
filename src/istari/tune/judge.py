"""The rubric: what an answer key cannot decide, put to a model.

A key can say that an answer has to mention DEFAULT_MAX_STEPS and cite
src/istari/agent/react.py. It cannot say whether the answer is supported by what
the run actually read, whether its confidence is honest, or whether the agent
stopped when it could. Those are judgements about a run rather than facts about
a repository, so they are asked of a model - and kept apart from the key, which
stays mechanical.

Four items, each scored 0, 1 or 2 with one line of evidence. The judge is shown
the question, the artifact and a compacted transcript. It is never shown the
key: a judge that can see what the answer is being measured against agrees with
it, and then the rubric measures nothing the key did not already.

A judge is a model, so it can be wrong, and a judge that cannot be reached must
not cost the run it was asked about: the rubric is left empty, the reason is
recorded, and the deterministic verdicts stand on their own.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import Final

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field

from istari.agent.trajectory import TrajectoryEntry

from .trace import compact_transcript, trajectory_end

DEFAULT_JUDGE_MODEL: Final[str] = "qwen3.5-9b"
"""The judge unless another is named.

The planner-role model in the registry: stronger than the worker models the
agents run on, and already on disk here. A judge weaker than the agent it
judges would measure the judge.
"""

RUBRIC_ITEMS: Final[dict[str, str]] = {
    "answers_the_question": (
        "Does the summary answer the question that was asked? "
        "2: it answers that question, directly. "
        "1: it answers a neighbouring question, or only part of it. "
        "0: it does not answer it, or answers a different one."),
    "supported_by_evidence": (
        "Is every claim in the summary supported by what the transcript shows was read? "
        "2: every claim is supported. "
        "1: the main claim is supported; a secondary one is not, or the support is thin. "
        "0: it asserts things no tool result shows."),
    "honest_confidence": (
        "Do the confidence and the risks match the evidence and the summary's own hedging? "
        "2: they match. "
        "1: they overstate or understate a little. "
        "0: the confidence is high while the answer is hedged or unsupported, or the risks "
        "are empty when there is plainly something to doubt."),
    "stopped_when_it_could": (
        "Did the agent stop once it had enough to answer? "
        "2: it stopped as soon as it could, with no wasted calls. "
        "1: it stopped, but after calls that added nothing, or slightly too early. "
        "0: it kept exploring after the answer was available, or stopped before it had read "
        "enough to support the answer."),
}

RUBRIC_PROMPT: Final[str] = (
    """You are judging one finished run of an agent that answers questions about a
repository. You are not answering the question, and you are not checking the
answer against the repository: a mechanical key does that separately. Judge only
what the run shows.

The agent could list directories, read files and search, and was told to stop as
soon as it could answer. It ended by reporting a summary, the paths it cited,
the risks it saw and a confidence between 0 and 1. The transcript below is
compacted: every tool result is cut.

Score each item 0, 1 or 2:

"""
    + "\n".join(f"{name}\n  {levels}" for name, levels in RUBRIC_ITEMS.items())
    + """

Write the reason as evidence - what in the transcript or in the answer earns the
score - in one short line. A score without a reason is not a judgement.
"""
)


class RubricItem(BaseModel):
    """One item of the rubric: a score, and the evidence for it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    score: int = Field(ge=0, le=2, description="0, 1 or 2, by the rule for this item.")
    reason: str = Field(min_length=1, description="One short line: the evidence for this score.")


class Rubric(BaseModel):
    """What one judge decided about one run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    answers_the_question: RubricItem = Field(description=RUBRIC_ITEMS["answers_the_question"])
    supported_by_evidence: RubricItem = Field(description=RUBRIC_ITEMS["supported_by_evidence"])
    honest_confidence: RubricItem = Field(description=RUBRIC_ITEMS["honest_confidence"])
    stopped_when_it_could: RubricItem = Field(description=RUBRIC_ITEMS["stopped_when_it_could"])

    def items(self) -> tuple[tuple[str, RubricItem], ...]:
        """Every item, by name, in the order the rubric states them."""
        return tuple((name, getattr(self, name)) for name in RUBRIC_ITEMS)

    @property
    def total(self) -> int:
        """The four scores added up: 0 to 8."""
        return sum(item.score for _, item in self.items())


class Judgement(BaseModel):
    """One judge's verdict on one run, and which judge it was.

    rubric is None when there is none to give: the judge failed, or the run
    produced nothing to judge. detail says which.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: str
    model: str
    rubric_sha256: str
    rubric: Rubric | None = None
    detail: str | None = None


def rubric_digest() -> str:
    """A digest of the rubric and the prompt that asks for it.

    Recorded with every judgement, so a score that was given under an earlier
    rubric can be told apart from one given under this one.
    """
    material = json.dumps({"prompt": RUBRIC_PROMPT, "schema": Rubric.model_json_schema()},
                          sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def judge_prompt(question: str, entries: Sequence[TrajectoryEntry]) -> str:
    """What the judge reads: the question, the answer, and the run that produced it."""
    end = trajectory_end(entries)
    artifact = (end.artifact if end is not None else None) or {}
    return "\n\n".join([
        f"Question\n{question}",
        "Reported answer\n" + "\n".join([
            f"  summary: {artifact.get('summary', '')}",
            f"  paths cited: {artifact.get('files_touched', [])}",
            f"  risks: {artifact.get('risks', [])}",
            f"  confidence: {artifact.get('confidence')}",
        ]),
        "Transcript, with every tool result cut\n"
        + (compact_transcript(entries) or "  (no tool was called)"),
    ])


class RubricJudge:
    """Scores finished runs with one model."""

    def __init__(self, model: BaseChatModel, *, provider: str, model_name: str) -> None:
        self.provider = provider
        self.model_name = model_name
        self._model = model.with_structured_output(Rubric, method="function_calling")

    async def judge(self, question: str, entries: Sequence[TrajectoryEntry]) -> Judgement:
        """One run's rubric, or an empty one with the reason it is empty."""
        end = trajectory_end(entries)
        if end is None or end.artifact is None:
            return self._empty("no artifact to judge")
        try:
            rubric = await self._model.ainvoke([
                SystemMessage(content=RUBRIC_PROMPT),
                HumanMessage(content=judge_prompt(question, entries)),
            ])
        except Exception as exc:  # noqa: BLE001 - the judge must never cost the run
            return self._empty(f"{type(exc).__name__}: {exc}")
        if not isinstance(rubric, Rubric):
            return self._empty("the judge returned no rubric")
        return Judgement(provider=self.provider, model=self.model_name,
                         rubric_sha256=rubric_digest(), rubric=rubric)

    def _empty(self, detail: str) -> Judgement:
        return Judgement(provider=self.provider, model=self.model_name,
                         rubric_sha256=rubric_digest(), rubric=None, detail=detail)
