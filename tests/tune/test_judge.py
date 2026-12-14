"""The rubric judge: what it is shown, what it answers, and what it does when it fails.

The judge is a model, so it is a scripted one here. What is real is everything
around it: the prompt, the typed rubric its answer is parsed into, and the rule
that a judge which fails leaves the rubric empty instead of failing the run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from istari.agent.react import run_agent
from istari.agent.trajectory import TrajectoryEntry, TrajectoryWriter, read_trajectory
from istari.tune import judge as judge_mod
from istari.tune.judge import (
    RUBRIC_ITEMS,
    Rubric,
    RubricJudge,
    judge_prompt,
    rubric_digest,
)
from istari.tune.trace import MAX_RESULT_CHARS
from tests.support.fake_chat import ScriptedChatModel, artifact_call, tool_call

QUESTION = "what does notes.md say?"
LONG = "x" * 3000


def _repo(tmp_path: Path) -> Path:
    (tmp_path / "notes.md").write_text(f"the answer is 42\n{LONG}\n", encoding="utf-8")
    return tmp_path


def _answering_model() -> ScriptedChatModel:
    """Reads the file, then reports - the shortest run that ends answered."""
    return ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[tool_call("read_file", {"path": "notes.md"}, "c1")]),
        AIMessage(content="", tool_calls=[artifact_call({
            "summary": "The file says the answer is 42.", "files_touched": ["notes.md"],
            "risks": ["none"], "confidence": 0.9})]),
    ])


async def _trajectory(tmp_path: Path, model: ScriptedChatModel) -> list[TrajectoryEntry]:
    writer = TrajectoryWriter.create(tmp_path / "trajectories", name="agent", task=QUESTION,
                                     provider="local", model="fake", root=_repo(tmp_path))
    await run_agent(model, QUESTION, tmp_path, max_steps=4, trajectory=writer)
    return read_trajectory(writer.path)


def _rubric(**overrides: int) -> dict[str, Any]:
    scores = {"answers_the_question": 2, "supported_by_evidence": 2,
              "honest_confidence": 1, "stopped_when_it_could": 2}
    return {name: {"score": overrides.get(name, score), "reason": f"because {name}"}
            for name, score in scores.items()}


def _judging_model(**overrides: int) -> ScriptedChatModel:
    """A judge that answers with the tool call it is asked for."""
    return ScriptedChatModel(script=[AIMessage(
        content="", tool_calls=[tool_call("Rubric", _rubric(**overrides), "j1")])])


def _judge(model: ScriptedChatModel) -> RubricJudge:
    return RubricJudge(model, provider="local", model_name="judge-fake")


# ---------- the rubric itself ----------


def test_the_rubric_has_four_items_scored_zero_to_two() -> None:
    assert tuple(RUBRIC_ITEMS) == ("answers_the_question", "supported_by_evidence",
                                   "honest_confidence", "stopped_when_it_could")

    rubric = Rubric.model_validate(_rubric())

    assert rubric.total == 7
    assert [name for name, _ in rubric.items()] == list(RUBRIC_ITEMS)


@pytest.mark.parametrize("score", [-1, 3])
def test_a_score_outside_the_scale_is_not_a_rubric(score: int) -> None:
    with pytest.raises(ValidationError):
        Rubric.model_validate(_rubric(answers_the_question=score))


def test_a_score_without_a_reason_is_not_a_rubric() -> None:
    payload = _rubric()
    payload["honest_confidence"]["reason"] = ""

    with pytest.raises(ValidationError):
        Rubric.model_validate(payload)


def test_the_digest_changes_when_the_prompt_does(monkeypatch: pytest.MonkeyPatch) -> None:
    before = rubric_digest()

    monkeypatch.setattr(judge_mod, "RUBRIC_PROMPT", "something else")

    assert rubric_digest() != before
    assert rubric_digest() == rubric_digest()


# ---------- what the judge is shown ----------


async def test_the_judge_is_shown_the_question_the_answer_and_a_cut_transcript(
        tmp_path: Path) -> None:
    entries = await _trajectory(tmp_path, _answering_model())

    prompt = judge_prompt(QUESTION, entries)

    assert QUESTION in prompt
    assert "The file says the answer is 42." in prompt
    assert "paths cited: ['notes.md']" in prompt
    assert "confidence: 0.9" in prompt
    assert "call read_file(" in prompt
    assert prompt.count("x") <= MAX_RESULT_CHARS, "the file the agent read is cut"
    assert "charter" not in prompt.lower(), "the charter is the same on every run"


async def test_the_judge_is_asked_for_the_rubric_as_a_typed_tool_call(tmp_path: Path) -> None:
    entries = await _trajectory(tmp_path, _answering_model())
    model = _judging_model()

    judgement = await _judge(model).judge(QUESTION, entries)

    assert model.bound == [[str(Rubric)]], "the rubric is asked for as a tool call"
    system, human = model.calls[0]
    assert system.content == judge_mod.RUBRIC_PROMPT
    assert human.content == judge_prompt(QUESTION, entries)
    assert judgement.rubric is not None
    assert judgement.rubric.total == 7
    assert (judgement.provider, judgement.model) == ("local", "judge-fake")
    assert judgement.rubric_sha256 == rubric_digest()
    assert judgement.detail is None


# ---------- when the judge fails ----------


async def test_a_judge_that_fails_leaves_the_rubric_empty_and_says_why(tmp_path: Path) -> None:
    entries = await _trajectory(tmp_path, _answering_model())

    judgement = await _judge(ScriptedChatModel(fail_with="connection reset by peer")).judge(
        QUESTION, entries)

    assert judgement.rubric is None
    assert judgement.detail is not None and "connection reset" in judgement.detail
    assert judgement.rubric_sha256 == rubric_digest()


async def test_a_judge_that_scores_outside_the_scale_leaves_the_rubric_empty(
        tmp_path: Path) -> None:
    entries = await _trajectory(tmp_path, _answering_model())

    judgement = await _judge(_judging_model(answers_the_question=5)).judge(QUESTION, entries)

    assert judgement.rubric is None
    assert judgement.detail is not None


async def test_a_judge_that_answers_with_prose_leaves_the_rubric_empty(tmp_path: Path) -> None:
    entries = await _trajectory(tmp_path, _answering_model())
    model = ScriptedChatModel(script=[AIMessage(content="I think it was fine.")])

    judgement = await _judge(model).judge(QUESTION, entries)

    assert judgement.rubric is None
    assert judgement.detail == "the judge returned no rubric"


async def test_a_run_with_nothing_to_judge_is_not_sent_to_the_judge(tmp_path: Path) -> None:
    entries = await _trajectory(tmp_path, ScriptedChatModel(fail_with="connection reset"))
    model = _judging_model()

    judgement = await _judge(model).judge(QUESTION, entries)

    assert model.calls == []
    assert judgement.rubric is None
    assert judgement.detail == "no artifact to judge"


async def test_the_same_run_is_judged_the_same_way_twice(tmp_path: Path) -> None:
    entries = await _trajectory(tmp_path, _answering_model())

    first = await _judge(_judging_model()).judge(QUESTION, entries)
    second = await _judge(_judging_model()).judge(QUESTION, entries)

    assert first == second
