"""One endpoint for ask and swarm, driven by a scripted model.

The loop, the tools, the scheduler and the validator are the real ones; only the
model is replaced, and a base URL is given so no server is started.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fake_chat import ScriptedChatModel, artifact_call, tool_call
from langchain_core.messages import AIMessage
from pydantic import SecretStr

import istari.harness as harness_mod
from istari.agent.provider import ProviderConfig
from istari.agent.schema import StepRecord
from istari.harness import Harness, open_harness
from istari.swarm.journal import Journal


def _repo(tmp_path: Path) -> Path:
    (tmp_path / "notes.md").write_text("the answer is 42\n", encoding="utf-8")
    return tmp_path


def _answering_model() -> ScriptedChatModel:
    """Reads the file, then reports - the shortest run that ends answered."""
    return ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[tool_call("read_file", {"path": "notes.md"}, "c1")]),
        AIMessage(content="", tool_calls=[artifact_call(
            {"summary": "The file says the answer is 42.", "files_touched": ["notes.md"],
             "risks": ["none"], "confidence": 0.9})]),
    ])


def _config() -> ProviderConfig:
    """A local provider that already has a base URL, so open_harness starts nothing."""
    return ProviderConfig(provider="local", model="fake",
                          base_url="http://127.0.0.1:9/v1", api_key=SecretStr("not-needed"))


def _harness(model: ScriptedChatModel, root: Path, *, slots: int = 4,
             ctx_per_slot: int = 8192, journal: Journal | None = None):
    config = _config()
    return open_harness(config, base_url=config.base_url, root=root,
                        model_factory=lambda _cfg: model, slots=slots,
                        ctx_per_slot=ctx_per_slot, journal=journal)


async def test_ask_returns_the_run_its_steps_and_the_verdict(tmp_path: Path) -> None:
    model = _answering_model()
    steps: list[StepRecord] = []

    async with _harness(model, _repo(tmp_path)) as harness:
        result = await harness.ask("what does notes.md say?", on_step=steps.append)

    assert result.run.stopped == "answered"
    assert result.run.artifact is not None
    assert result.run.artifact.summary == "The file says the answer is 42."
    assert result.verdict.passed, result.verdict.findings
    assert steps, "the front end is shown every step as it happens"


async def test_swarm_runs_every_task_and_reports_a_verdict_for_each(tmp_path: Path) -> None:
    model = _answering_model()
    started: list[str] = []
    finished: list[str] = []
    seen: list[str] = []

    async with _harness(model, _repo(tmp_path), slots=2) as harness:
        outcome = await harness.swarm(
            ["first question", "second question"],
            on_step=lambda task_id, step: seen.append(task_id),
            on_start=lambda task: started.append(task.id),
            on_finish=lambda result: finished.append(result.task.id))

    assert [result.task.id for result in outcome.results] == ["task-1", "task-2"]
    assert [result.task.state for result in outcome.results] == ["answered", "answered"]
    assert set(outcome.runs) == {"task-1", "task-2"}
    assert all(verdict.passed for verdict in outcome.verdicts.values())
    assert sorted(started) == ["task-1", "task-2"]
    assert sorted(finished) == ["task-1", "task-2"]
    assert set(seen) == {"task-1", "task-2"}, "interleaved steps stay labelled by task"


async def test_the_swarm_journal_records_what_the_scheduler_did(tmp_path: Path) -> None:
    journal = Journal(tmp_path / "journal.jsonl")

    async with _harness(_answering_model(), _repo(tmp_path), journal=journal) as harness:
        await harness.swarm(["a question"])

    entries = await journal.entries()
    assert [entry.detail for entry in entries if entry.kind == "task"] == [
        "queued: a question", "started", "answered: verdict PASS"]


async def test_a_task_that_cannot_fit_a_slot_is_refused_before_anything_runs(
        tmp_path: Path) -> None:
    model = _answering_model()

    async with _harness(model, _repo(tmp_path), ctx_per_slot=4096) as harness:
        with pytest.raises(ValueError, match="needs about"):
            await harness.swarm(["a question that will not fit"])

    assert model.calls == [], (
        "discovering it as a context overflow halfway through is the expensive way to learn it")


async def test_the_callers_timeout_and_retries_reach_the_model_it_builds(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: dict[str, object] = {}

    def recording_build(config: ProviderConfig, *, timeout_s: float, max_retries: int):
        seen.update(timeout_s=timeout_s, max_retries=max_retries)
        return _answering_model()

    monkeypatch.setattr(harness_mod, "build_model", recording_build)
    config = _config()

    async with open_harness(config, base_url=config.base_url, root=_repo(tmp_path),
                           timeout_s=12.5, max_retries=5) as harness:
        assert seen == {"timeout_s": 12.5, "max_retries": 5}
        assert isinstance(harness, Harness)


async def test_missing_weights_cost_a_message_before_anything_starts(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def missing(*args: object, **kwargs: object) -> Path:
        raise SystemExit("occ-4b is not in the manifest - run 'python -m istari.bench fetch' first")

    monkeypatch.setattr(harness_mod.fetch_mod, "resolve", missing)

    with pytest.raises(SystemExit, match="not in the manifest"):
        async with open_harness(ProviderConfig(provider="local", model="occ-4b"), root=tmp_path):
            pytest.fail("a missing manifest must not leave a half-started run")
