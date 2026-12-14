"""The scheduler: admission, dispatch, the slot bound, and what came back.

The runners here are fakes, because the property under test is the queue and
the bound - not the model. The last test runs the real agent loop through the
scheduler, so the two are known to fit together.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.utils.function_calling import convert_to_openai_tool

from istari.agent.react import run_agent
from istari.agent.schema import Artifact
from istari.agent.validate import validate_artifact
from istari.swarm import Journal, Outcome, Scheduler, Task, TaskResult, estimate_tokens
from istari.swarm.scheduler import DEFAULT_OVERHEAD_TOKENS, DEFAULT_SCHEMA_TOKENS
from istari.tokens import DEFAULT_MAX_TOKENS
from istari.tools.repo import repo_tools
from tests.support.fake_chat import ScriptedChatModel, artifact_call, tool_call


def _task(index: int, root: Path, prompt: str = "what is this?") -> Task:
    return Task(id=f"task-{index}", prompt=prompt, root=str(root))


async def _answered(task: Task) -> Outcome:
    return Outcome(state="answered", detail="verdict PASS")


# ---------- admission ----------


def test_the_estimate_is_conservative_and_monotonic() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 2, "four characters at 3.5 per token rounds up"
    assert estimate_tokens("x" * 100) > estimate_tokens("x" * 50)


def test_required_tokens_adds_the_charter_the_prompt_the_overhead_and_the_scratchpad() -> None:
    scheduler = Scheduler(charter="x" * 35, scratchpad_tokens=100, overhead_tokens=50)

    assert scheduler.required_tokens("y" * 35) == 10 + 10 + 50 + 100


def test_the_overhead_is_the_schemas_and_what_one_call_may_produce() -> None:
    assert DEFAULT_OVERHEAD_TOKENS == DEFAULT_SCHEMA_TOKENS + DEFAULT_MAX_TOKENS
    assert Scheduler().overhead_tokens == DEFAULT_OVERHEAD_TOKENS


def test_the_schema_allowance_is_what_the_real_schemas_cost() -> None:
    schemas = [convert_to_openai_tool(tool) for tool in repo_tools(Path("."))]
    schemas.append(convert_to_openai_tool(Artifact))
    measured = estimate_tokens(json.dumps(schemas, ensure_ascii=False, separators=(",", ":")))

    assert abs(measured - DEFAULT_SCHEMA_TOKENS) <= DEFAULT_SCHEMA_TOKENS / 10, measured


async def test_a_prompt_that_cannot_fit_a_slot_is_refused_up_front(tmp_path: Path) -> None:
    scheduler = Scheduler(slots=1, ctx_per_slot=4096, scratchpad_tokens=2048)

    with pytest.raises(ValueError, match="needs about"):
        await scheduler.submit(_task(1, tmp_path, prompt="x" * 20_000))

    assert await scheduler.next() is None, "a refused task must not reach the queue"


async def test_submit_refuses_duplicates_strays_and_missing_roots(tmp_path: Path) -> None:
    scheduler = Scheduler(slots=2)
    await scheduler.submit(_task(1, tmp_path))

    with pytest.raises(ValueError, match="already submitted"):
        await scheduler.submit(_task(1, tmp_path))
    with pytest.raises(ValueError, match="not pending"):
        await scheduler.submit(Task(id="task-9", prompt="x", root=str(tmp_path),
                                    state="running"))
    with pytest.raises(ValueError, match="no directory"):
        await scheduler.submit(Task(id="task-8", prompt="x", root=str(tmp_path / "nope")))


# ---------- dispatch ----------


async def test_a_task_is_handed_out_once_and_marked_running(tmp_path: Path) -> None:
    scheduler = Scheduler(slots=2)
    await scheduler.submit(_task(1, tmp_path))

    first = await scheduler.next()
    second = await scheduler.next()

    assert first is not None and first.state == "running"
    assert second is None, "a task must not be dispatched twice"


async def test_finish_records_the_outcome(tmp_path: Path) -> None:
    scheduler = Scheduler(slots=1)
    await scheduler.submit(_task(1, tmp_path))
    task = await scheduler.next()
    assert task is not None

    result = await scheduler.finish(task.id, Outcome(state="answered", detail="verdict PASS"))

    assert result.task.state == "answered"
    assert result.detail == "verdict PASS"
    assert scheduler.results == [result]
    with pytest.raises(ValueError, match="not running"):
        await scheduler.finish(task.id, Outcome(state="failed"))


async def test_run_never_exceeds_the_slot_count(tmp_path: Path) -> None:
    scheduler = Scheduler(slots=2)
    for index in range(5):
        await scheduler.submit(_task(index, tmp_path))
    in_flight = 0
    peak = 0

    async def runner(task: Task) -> Outcome:
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.01)  # hold the slot long enough for the next one to start
        in_flight -= 1
        return Outcome(state="answered")

    results = await scheduler.run(runner)

    assert peak == 2, "two slots means two agents in flight - not one, and not five"
    assert [r.task.id for r in results] == [f"task-{i}" for i in range(5)], "submission order"
    assert all(r.task.state == "answered" for r in results)


async def test_one_agent_failing_does_not_stop_the_others(tmp_path: Path) -> None:
    scheduler = Scheduler(slots=2)
    for index in range(3):
        await scheduler.submit(_task(index, tmp_path))

    async def runner(task: Task) -> Outcome:
        if task.id == "task-1":
            raise RuntimeError("the model fell over")
        return Outcome(state="answered")

    results = await scheduler.run(runner)
    states = {r.task.id: (r.task.state, r.detail) for r in results}

    assert states["task-1"][0] == "failed"
    assert "the model fell over" in states["task-1"][1]
    assert states["task-0"][0] == "answered"
    assert states["task-2"][0] == "answered"


async def test_a_runner_may_report_failure_itself(tmp_path: Path) -> None:
    scheduler = Scheduler(slots=1)
    await scheduler.submit(_task(1, tmp_path))

    async def runner(task: Task) -> Outcome:
        return Outcome(state="failed", detail="verdict FAIL: files_exist")

    (result,) = await scheduler.run(runner)

    assert result.task.state == "failed"
    assert "files_exist" in result.detail


async def test_sinks_may_be_sync_or_async(tmp_path: Path) -> None:
    scheduler = Scheduler(slots=1)
    await scheduler.submit(_task(1, tmp_path))
    started: list[str] = []
    finished: list[str] = []

    async def on_start(task: Task) -> None:
        started.append(task.id)

    def on_finish(result: TaskResult) -> None:
        finished.append(result.task.id)

    await scheduler.run(_answered, on_start=on_start, on_finish=on_finish)

    assert started == ["task-1"]
    assert finished == ["task-1"]


async def test_the_scheduler_journals_what_it_did(tmp_path: Path) -> None:
    journal = Journal(tmp_path / "journal.jsonl")
    scheduler = Scheduler(slots=1, journal=journal)
    await scheduler.submit(_task(1, tmp_path))

    await scheduler.run(_answered)

    entries = await journal.entries()
    assert [e.kind for e in entries] == ["task", "task", "task"]
    assert [e.agent for e in entries] == ["task-1"] * 3
    assert entries[0].detail.startswith("queued:")
    assert entries[1].detail == "started"
    assert entries[2].detail.startswith("answered")


async def test_a_scheduler_without_a_journal_writes_nothing(tmp_path: Path) -> None:
    scheduler = Scheduler(slots=1)
    await scheduler.submit(_task(1, tmp_path))

    await scheduler.run(_answered)

    assert not (tmp_path / "journal.jsonl").exists()


async def test_a_refused_batch_leaves_nothing_queued_or_journalled(tmp_path: Path) -> None:
    journal = Journal(tmp_path / "journal" / "journal.jsonl")
    scheduler = Scheduler(slots=2, ctx_per_slot=4096, scratchpad_tokens=2048, journal=journal)
    await scheduler.submit(_task(0, tmp_path))
    too_big = _task(2, tmp_path, prompt="x" * 20_000)

    with pytest.raises(ValueError, match="needs about"):
        await scheduler.submit_many([_task(1, tmp_path), too_big])

    entries = await journal.entries()
    assert [entry.agent for entry in entries] == ["task-0"]
    assert (await scheduler.next()) is not None
    assert await scheduler.next() is None
    await scheduler.submit(_task(1, tmp_path))


async def test_a_raising_start_sink_still_finishes_the_task(tmp_path: Path) -> None:
    scheduler = Scheduler(slots=1)
    await scheduler.submit(_task(1, tmp_path))

    async def on_start(task: Task) -> None:
        raise RuntimeError("the display broke")

    (result,) = await scheduler.run(_answered, on_start=on_start)

    assert result.task.state == "failed"
    assert "on_start failed" in result.detail and "the display broke" in result.detail
    assert scheduler.results == [result]
    with pytest.raises(ValueError, match="not running"):
        await scheduler.finish("task-1", Outcome(state="answered"))


async def test_a_raising_finish_sink_does_not_wedge_the_scheduler(tmp_path: Path) -> None:
    scheduler = Scheduler(slots=1)
    await scheduler.submit(_task(1, tmp_path))
    await scheduler.submit(_task(2, tmp_path))

    async def on_finish(result: TaskResult) -> None:
        if result.task.id == "task-1":
            raise RuntimeError("the display broke")

    results = await scheduler.run(_answered, on_finish=on_finish)

    states = {result.task.id: (result.task.state, result.detail) for result in results}
    assert states["task-1"][0] == "failed"
    assert "on_finish failed" in states["task-1"][1] and "the display broke" in states["task-1"][1]
    assert states["task-2"][0] == "answered"
    assert len(scheduler.results) == 2


async def test_a_cancelled_run_records_the_in_flight_task_and_keeps_the_queue(tmp_path: Path) -> None:
    scheduler = Scheduler(slots=1)
    await scheduler.submit(_task(1, tmp_path))
    await scheduler.submit(_task(2, tmp_path))
    started = asyncio.Event()

    async def runner(task: Task) -> Outcome:
        started.set()
        await asyncio.Event().wait()
        return Outcome(state="answered")

    run_task = asyncio.create_task(scheduler.run(runner))
    await started.wait()
    run_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run_task

    (result,) = scheduler.results
    assert result.task.id == "task-1"
    assert result.task.state == "failed"
    assert "cancelled" in result.detail
    with pytest.raises(ValueError, match="not running"):
        await scheduler.finish("task-1", Outcome(state="answered"))
    next_task = await scheduler.next()
    assert next_task is not None and next_task.id == "task-2"


# ---------- the real loop, through the scheduler ----------


class Investigator(ScriptedChatModel):
    """Reads the file, then reports, by what it was shown rather than by a script index.

    Four tasks share one model here, so their calls interleave; a model that
    replayed a script would hand a task its report before it had read anything.
    """

    def _next(self, messages: list[BaseMessage], **kwargs: Any) -> AIMessage:
        self.calls.append(list(messages))
        self.bound.append([str(getattr(tool, "name", tool)) for tool in kwargs.get("tools") or []])
        if any(getattr(message, "type", "") == "tool" for message in messages):
            return AIMessage(content="", tool_calls=[artifact_call(
                {"summary": "The file says 42.", "files_touched": ["notes.md"],
                 "risks": [], "confidence": 0.9})])
        return AIMessage(content="", tool_calls=[
            tool_call("read_file", {"path": "notes.md"}, "r1")])


async def test_agents_share_one_model_and_stay_inside_the_slot_bound(tmp_path: Path) -> None:
    (tmp_path / "notes.md").write_text("the answer is 42\n", encoding="utf-8")
    model = Investigator()
    scheduler = Scheduler(slots=2)
    for index in range(4):
        await scheduler.submit(_task(index, tmp_path, prompt="what does notes.md say?"))
    in_flight = 0
    peak = 0

    async def runner(task: Task) -> Outcome:
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        run = await run_agent(model, task.prompt, Path(task.root), max_steps=2)
        in_flight -= 1
        verdict = validate_artifact(run.artifact, Path(task.root), steps=run.steps)
        return Outcome(state="answered" if verdict.passed else "failed",
                       detail="verdict PASS" if verdict.passed else "verdict FAIL")

    results = await scheduler.run(runner)

    assert peak == 2
    assert all(r.task.state == "answered" for r in results)
