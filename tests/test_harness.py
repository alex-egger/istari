"""One endpoint for ask and swarm, driven by a scripted model.

The loop, the tools, the scheduler and the validator are the real ones; only the
model is replaced, and a base URL is given so no server is started.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage
from pydantic import SecretStr

import istari.harness as harness_mod
from istari.agent.provider import ProviderConfig
from istari.agent.schema import StepRecord
from istari.agent.stream import StreamEvent, Token
from istari.harness import Harness, open_harness
from istari.swarm.journal import Journal
from tests.support.fake_chat import ScriptedChatModel, artifact_call, tool_call


def _repo(tmp_path: Path) -> Path:
    (tmp_path / "notes.md").write_text("the answer is 42\n", encoding="utf-8")
    return tmp_path


class Answering(ScriptedChatModel):
    """Reads the file, then reports - the shortest run that ends answered.

    The reply follows what the model was shown rather than a script index,
    because the tasks of a swarm share one model and their calls interleave: a
    scripted model hands the second task its report before it has read
    anything, and the verdict then rightly fails it for citing what it never
    opened.
    """

    def _next(self, messages: list[BaseMessage], **kwargs: Any) -> AIMessage:
        self.calls.append(list(messages))
        self.bound.append([str(getattr(tool, "name", tool)) for tool in kwargs.get("tools") or []])
        if any(getattr(message, "type", "") == "tool" for message in messages):
            return AIMessage(content="", tool_calls=[artifact_call(
                {"summary": "The file says the answer is 42.", "files_touched": ["notes.md"],
                 "risks": ["none"], "confidence": 0.9})])
        return AIMessage(content="", tool_calls=[
            tool_call("read_file", {"path": "notes.md"}, "c1")])


def _answering_model() -> ScriptedChatModel:
    return Answering()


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


async def test_ask_shows_a_caller_what_the_model_is_doing(tmp_path: Path) -> None:
    seen: list[StreamEvent] = []

    async with _harness(_answering_model(), _repo(tmp_path)) as harness:
        result = await harness.ask("what does notes.md say?", on_token=seen.append)

    assert result.run.stopped == "answered"
    assert [event.kind for event in seen] == ["start", "token", "finish"] * 2
    assert [event.tool for event in seen if isinstance(event, Token)] == ["read_file", "Artifact"]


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


async def test_swarm_keeps_what_each_task_s_model_is_doing_labelled(tmp_path: Path) -> None:
    seen: list[tuple[str, str]] = []

    async def on_token(task_id: str, event: StreamEvent) -> None:
        seen.append((task_id, event.kind))

    async with _harness(_answering_model(), _repo(tmp_path), slots=2) as harness:
        await harness.swarm(["first question", "second question"], on_token=on_token)

    assert {task_id for task_id, kind in seen if kind == "token"} == {"task-1", "task-2"}
    assert all(kind in {"start", "token", "finish"} for _, kind in seen)


async def test_tasks_can_be_named_by_the_caller(tmp_path: Path) -> None:
    model = _answering_model()

    async with _harness(model, _repo(tmp_path), slots=2) as harness:
        outcome = await harness.swarm(["first question", "second question"],
                                      ids=["alpha", "beta"])

    assert [result.task.id for result in outcome.results] == ["alpha", "beta"]
    assert set(outcome.runs) == {"alpha", "beta"}
    assert set(outcome.verdicts) == {"alpha", "beta"}


async def test_ids_that_do_not_match_the_tasks_are_refused(tmp_path: Path) -> None:
    model = _answering_model()

    async with _harness(model, _repo(tmp_path)) as harness:
        with pytest.raises(ValueError, match="1 ids for 2 tasks"):
            await harness.swarm(["first question", "second question"], ids=["only-one"])

    assert model.calls == [], "a mismatch is found before anything runs"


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


async def test_a_refused_task_leaves_none_of_the_batch_queued(tmp_path: Path) -> None:
    journal = Journal(tmp_path / "journal.jsonl")
    model = _answering_model()

    async with _harness(model, _repo(tmp_path), journal=journal) as harness:
        with pytest.raises(ValueError, match="needs about"):
            await harness.swarm(["a question", "x" * 20_000])

    assert await journal.entries() == [], "the first task was not queued for a batch that was refused"
    assert model.calls == []


async def test_the_callers_settings_reach_the_model_it_builds(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: dict[str, object] = {}

    def recording_build(config: ProviderConfig, *, timeout_s: float, max_retries: int,
                        max_tokens: int, temperature: float):
        seen.update(timeout_s=timeout_s, max_retries=max_retries,
                    max_tokens=max_tokens, temperature=temperature)
        return _answering_model()

    monkeypatch.setattr(harness_mod, "build_model", recording_build)
    config = _config()

    async with open_harness(config, base_url=config.base_url, root=_repo(tmp_path),
                           timeout_s=12.5, max_retries=5, max_tokens=2048,
                           temperature=0.2) as harness:
        assert seen == {"timeout_s": 12.5, "max_retries": 5,
                        "max_tokens": 2048, "temperature": 0.2}
        assert isinstance(harness, Harness)


async def test_a_bigger_output_cap_is_held_back_before_a_task_is_admitted(
        tmp_path: Path) -> None:
    prompt = "x" * 7_000  # fits a slot under the default cap, not under a 4,096-token one

    async with _harness(_answering_model(), _repo(tmp_path)) as harness:
        outcome = await harness.swarm([prompt])

    assert [result.task.state for result in outcome.results] == ["answered"]

    config = _config()
    async with open_harness(config, base_url=config.base_url, root=_repo(tmp_path),
                            model_factory=lambda _cfg: _answering_model(),
                            max_tokens=4096) as harness:
        with pytest.raises(ValueError, match="needs about"):
            await harness.swarm([prompt])


async def test_missing_weights_cost_a_message_before_anything_starts(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def missing(*args: object, **kwargs: object) -> Path:
        raise SystemExit("occ-4b is not in the manifest - run 'python -m istari.bench fetch' first")

    monkeypatch.setattr(harness_mod.fetch_mod, "resolve", missing)

    with pytest.raises(SystemExit, match="not in the manifest"):
        async with open_harness(ProviderConfig(provider="local", model="occ-4b"), root=tmp_path):
            pytest.fail("a missing manifest must not leave a half-started run")
