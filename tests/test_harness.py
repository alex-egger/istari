"""One endpoint for ask and swarm, driven by a scripted model.

The loop, the tools, the scheduler and the validator are the real ones; only the
model is replaced, and a base URL is given so no server is started.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage
from pydantic import Field, SecretStr

import istari.builder.pipeline as pipeline_mod
import istari.harness as harness_mod
from istari.agent.provider import ProviderConfig
from istari.agent.schema import StepRecord
from istari.agent.stream import StreamEvent, Token
from istari.builder.pipeline import TaskBuild
from istari.harness import Harness, open_harness
from istari.swarm.journal import Journal
from tests.support.fake_chat import ScriptedChatModel, artifact_call, tool_call
from tests.support.gitfixture import init_repo, run_git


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


# ---------- a swarm of builders: one change per task, one integration branch ----------


class Building(ScriptedChatModel):
    """Reads the file its task names, edits it, then reports - following what it was shown.

    The reply follows the transcript rather than a script index, because the
    tasks of a swarm share one model and their calls interleave. changes maps a
    word in a task's prompt to the path it names and the edit to make there.
    """

    changes: dict[str, tuple[str, str, str]] = Field(default_factory=dict)

    def _next(self, messages: list[BaseMessage], **kwargs: Any) -> AIMessage:
        self.calls.append(list(messages))
        self.bound.append([str(getattr(tool, "name", tool)) for tool in kwargs.get("tools") or []])
        task = next((str(message.content) for message in messages
                     if getattr(message, "type", "") == "human"), "")
        marker = next((name for name in self.changes if name in task), None)
        if marker is None:
            return AIMessage(content="I was not told what to change.")
        path, old, new = self.changes[marker]
        done = [str(getattr(message, "name", "")) for message in messages
                if getattr(message, "type", "") == "tool"]
        if "read_file" not in done:
            return AIMessage(content="", tool_calls=[tool_call("read_file", {"path": path}, "c1")])
        if "edit_file" not in done:
            return AIMessage(content="", tool_calls=[tool_call(
                "edit_file", {"path": path, "old": old, "new": new}, "c2")])
        return AIMessage(content="", tool_calls=[tool_call("ChangeArtifact", {
            "summary": f"Changed {path}.", "files_changed": [path], "risks": ["none"],
            "confidence": 0.9}, "call_report")])


class Exploding(Building):
    """A builder whose endpoint goes away for the tasks that say so."""

    def _next(self, messages: list[BaseMessage], **kwargs: Any) -> AIMessage:
        task = next((str(message.content) for message in messages
                     if getattr(message, "type", "") == "human"), "")
        if "boom" in task:
            self.calls.append(list(messages))
            raise RuntimeError("the endpoint went away")
        return super()._next(messages, **kwargs)


class _FrozenClock:
    """A clock that does not tick: every name a run makes is stamped alike."""

    @staticmethod
    def strftime(_fmt: str) -> str:
        return "20260101-000000"


def _build_harness(model: ScriptedChatModel, repo: Path, monkeypatch: pytest.MonkeyPatch, *,
                   slots: int = 2, journal: Journal | None = None,
                   deny: Sequence[str] = ()):
    """A harness over a git repository, with the records it writes kept beside it."""
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(repo.parent / "results"))
    config = _config()
    return open_harness(config, base_url=config.base_url, root=repo,
                        model_factory=lambda _cfg: model, slots=slots, ctx_per_slot=8192,
                        journal=journal, deny=deny)


def _two_changes() -> dict[str, tuple[str, str, str]]:
    return {"first": ("a.py", "VALUE = 1", "VALUE = 2"),
            "second": ("b.py", "OTHER = 1", "OTHER = 2")}


def _branches(repo: Path) -> str:
    return run_git(repo, "branch", "--list")


async def test_a_build_swarm_integrates_two_changes_into_one_branch(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = init_repo(tmp_path, {"a.py": "VALUE = 1\n", "b.py": "OTHER = 1\n"})
    before = run_git(repo, "rev-parse", "main")
    model = Building(changes=_two_changes())
    lines: list[tuple[str, str]] = []

    async with _build_harness(model, repo, monkeypatch) as harness:
        outcome = await harness.build_swarm(
            ["make the first change", "make the second change"],
            on_line=lambda task_id, text: lines.append((task_id, text)))

    assert [result.task.state for result in outcome.results] == ["answered", "answered"]
    assert outcome.integration is not None
    assert run_git(repo, "show", f"{outcome.integration}:a.py").strip() == "VALUE = 2"
    assert run_git(repo, "show", f"{outcome.integration}:b.py").strip() == "OTHER = 2"
    assert run_git(repo, "rev-parse", "main") == before, "the target is never merged into"
    assert {build.code for build in outcome.builds.values()} == {0}
    assert [path.name for path in (repo / ".worktrees").iterdir()] == [], (
        "a merged change leaves no worktree, and the integration worktree is released")
    assert ("task-1", "verdict: PASS") in lines
    assert any(task_id == "task-1" and text.startswith("  merged ") for task_id, text in lines)
    assert any(task_id == "task-2" and text.startswith("committed ") for task_id, text in lines)


async def test_two_changes_to_one_file_conflict_and_the_first_stays(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = init_repo(tmp_path)
    model = Building(changes={"first": ("a.py", "VALUE = 1", "VALUE = 2"),
                              "second": ("a.py", "VALUE = 1", "VALUE = 3")})

    async with _build_harness(model, repo, monkeypatch) as harness:
        outcome = await harness.build_swarm(["make the first change", "make the second change"])

    by_state: dict[str, TaskBuild] = {}
    for build in outcome.builds.values():
        if build.record.merge is not None:
            by_state[build.record.merge.state] = build
    assert sorted(by_state) == ["conflict", "merged"]
    merged, conflicted = by_state["merged"], by_state["conflict"]
    assert merged.code == 0 and conflicted.code == 1
    assert conflicted.record.merge is not None and "CONFLICT" in conflicted.record.merge.detail
    assert conflicted.record.kept_at is not None, "a change that did not land is there to be read"
    assert outcome.integration is not None
    assert (run_git(repo, "show", f"{outcome.integration}:a.py")
            == run_git(repo, "show", f"{merged.record.branch}:a.py")), (
        "the branch holds the change that merged, whichever finished first")
    assert run_git(repo, "show", "main:a.py").strip() == "VALUE = 1"


async def test_a_suite_failure_after_a_merge_keeps_the_change_off_the_branch(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = init_repo(tmp_path, {"a.py": "VALUE = 1\n", "b.py": "OTHER = 1\n"})
    script = tmp_path / "suite.py"
    script.write_text(
        "import pathlib\n"
        "a = pathlib.Path('a.py').read_text(encoding='utf-8').strip()\n"
        "b = pathlib.Path('b.py').read_text(encoding='utf-8').strip()\n"
        "if a == 'VALUE = 2' and b == 'OTHER = 2':\n"
        "    print('both changes are present')\n"
        "    raise SystemExit(1)\n", encoding="utf-8")
    model = Building(changes=_two_changes())

    async with _build_harness(model, repo, monkeypatch) as harness:
        outcome = await harness.build_swarm(["make the first change", "make the second change"],
                                            test_cmd=[sys.executable, str(script)])

    assert sorted(result.task.state for result in outcome.results) == ["answered", "failed"]
    failed = next(build for build in outcome.builds.values() if build.code != 0)
    assert failed.code == 1
    assert failed.record.merge is not None and failed.record.merge.state == "tests_failed"
    assert "both changes are present" in failed.record.merge.detail
    assert failed.record.kept_at is not None
    # The tasks share the slots, so either may be the one that finished first. The
    # assertions name the files rather than the tasks: whichever merged first is the
    # change that stays, and the other is the one taken back.
    paths = {"task-1": "a.py", "task-2": "b.py"}
    changed = {"a.py": "VALUE = 2", "b.py": "OTHER = 2"}
    unchanged = {"a.py": "VALUE = 1", "b.py": "OTHER = 1"}
    failed_path = paths[failed.task.id]
    kept_path = next(path for task_id, path in paths.items() if task_id != failed.task.id)
    assert outcome.integration is not None
    assert run_git(repo, "show", f"{outcome.integration}:{kept_path}").strip() == changed[kept_path]
    assert run_git(repo, "show", f"{outcome.integration}:{failed_path}").strip() == unchanged[failed_path], (
        "the branch is back at the commit before the merge the suite failed")
    assert run_git(repo, "show", f"{failed.record.branch}:{failed_path}").strip() == changed[failed_path], (
        "the commit is kept; it is the merge that was taken back")


async def test_the_worktree_directory_holds_the_integration_worktree_too(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = init_repo(tmp_path, {"a.py": "VALUE = 1\n"})
    elsewhere = tmp_path / "elsewhere"
    model = Building(changes={"first": ("a.py", "VALUE = 1", "VALUE = 2")})
    during: list[list[str]] = []

    def on_line(_task_id: str, text: str) -> None:
        if text.startswith("  merged "):
            during.append(sorted(path.name for path in elsewhere.iterdir()))

    async with _build_harness(model, repo, monkeypatch) as harness:
        outcome = await harness.build_swarm(["make the first change"], worktrees=elsewhere,
                                            on_line=on_line)

    assert outcome.builds["task-1"].code == 0
    assert outcome.integration is not None
    assert len(during) == 1 and any(name.startswith("integration-") for name in during[0]), (
        f"the queue's scratch checkout is in the directory the caller named: {during}")
    assert not (repo / ".worktrees").exists(), "nothing was created in the repository"
    assert list(elsewhere.iterdir()) == [], "and both worktrees are released at the end"


async def test_a_broken_run_is_recorded_and_the_others_still_land(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = init_repo(tmp_path, {"a.py": "VALUE = 1\n", "b.py": "OTHER = 1\n"})
    model = Exploding(changes={"good": ("a.py", "VALUE = 1", "VALUE = 2"),
                               "boom": ("b.py", "OTHER = 1", "OTHER = 2")})

    async with _build_harness(model, repo, monkeypatch) as harness:
        outcome = await harness.build_swarm(["make the good change", "make the boom change"])

    states = {result.task.id: (result.task.state, result.detail) for result in outcome.results}
    assert states["task-1"] == ("answered", "verdict PASS, merged")
    assert states["task-2"] == ("failed", "stopped: error")
    broken = outcome.builds["task-2"]
    assert broken.code == 2
    assert broken.record.stopped == "error"
    assert broken.record.error is not None and "the endpoint went away" in broken.record.error
    assert outcome.integration is not None
    assert run_git(repo, "show", f"{outcome.integration}:a.py").strip() == "VALUE = 2"


async def test_a_task_that_cannot_get_a_worktree_fails_alone(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = init_repo(tmp_path, {"a.py": "VALUE = 1\n", "b.py": "OTHER = 1\n"})
    model = Building(changes=_two_changes())
    real = pipeline_mod.WorktreePool.acquire

    async def flaky(pool: pipeline_mod.WorktreePool, agent: str, branch: str, *,
                    base_ref: str = "HEAD") -> Any:
        if "-task-2-" in agent:
            raise ValueError(f"branch {branch!r} already exists; refusing to share it")
        return await real(pool, agent, branch, base_ref=base_ref)

    monkeypatch.setattr(pipeline_mod.WorktreePool, "acquire", flaky)

    async with _build_harness(model, repo, monkeypatch) as harness:
        outcome = await harness.build_swarm(["make the first change", "make the second change"])

    states = {result.task.id: (result.task.state, result.detail) for result in outcome.results}
    assert states["task-1"] == ("answered", "verdict PASS, merged")
    assert states["task-2"][0] == "failed"
    assert "WorktreeUnavailable" in states["task-2"][1] and "refusing to share it" in states["task-2"][1]
    assert set(outcome.builds) == {"task-1"}, "a task with no worktree has no record to keep"
    assert outcome.integration is not None
    assert run_git(repo, "show", f"{outcome.integration}:a.py").strip() == "VALUE = 2"


async def test_a_duplicate_id_and_an_oversized_task_are_refused_before_anything_runs(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = init_repo(tmp_path)
    model = Building(changes=_two_changes())

    async with _build_harness(model, repo, monkeypatch) as harness:
        with pytest.raises(ValueError, match="already submitted"):
            await harness.build_swarm(["make the first change", "make the second change"],
                                      ids=["same", "same"])
        with pytest.raises(ValueError, match="needs about"):
            await harness.build_swarm(["x" * 20_000])

    assert model.calls == [], "a refusal is found before anything runs"
    assert not (repo / ".worktrees").exists()
    assert "istari/" not in _branches(repo), "and before any branch is cut"


async def test_two_swarms_in_the_same_second_get_different_branches(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = init_repo(tmp_path, {"a.py": "VALUE = 1\n", "b.py": "OTHER = 1\n"})
    model = Building(changes=_two_changes())
    monkeypatch.setattr(harness_mod, "time", _FrozenClock)

    async with _build_harness(model, repo, monkeypatch) as harness:
        one = await harness.build_swarm(["make the first change"], ids=["alpha"])
        two = await harness.build_swarm(["make the second change"], ids=["alpha"])

    assert [result.task.state for result in two.results] == ["answered"], (
        "the second run would be refused a branch the first had already taken")
    assert one.builds["alpha"].record.branch != two.builds["alpha"].record.branch
    assert one.integration != two.integration


async def test_without_a_merge_each_change_stays_on_its_own_branch(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = init_repo(tmp_path, {"a.py": "VALUE = 1\n", "b.py": "OTHER = 1\n"})
    model = Building(changes=_two_changes())

    async with _build_harness(model, repo, monkeypatch) as harness:
        outcome = await harness.build_swarm(["make the first change", "make the second change"],
                                            merge=False)

    assert outcome.integration is None
    assert "integrate" not in _branches(repo)
    assert {build.code for build in outcome.builds.values()} == {0}
    for build in outcome.builds.values():
        assert build.record.merge is None
        assert build.record.kept_at is not None, "a change nobody integrated is there to be read"
    assert run_git(repo, "show", f"{outcome.builds['task-1'].record.branch}:a.py").strip() == "VALUE = 2"
    assert run_git(repo, "show", f"{outcome.builds['task-2'].record.branch}:b.py").strip() == "OTHER = 2"


async def test_a_denied_path_is_withheld_from_every_builder(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = init_repo(tmp_path)
    model = Building(changes={"first": ("a.py", "VALUE = 1", "VALUE = 2")})

    async with _build_harness(model, repo, monkeypatch, deny=("a.py",)) as harness:
        outcome = await harness.build_swarm(["make the first change"])

    build = outcome.builds["task-1"]
    assert build.code == 1 and not build.record.verdict.passed
    assert outcome.integration is None
    assert build.record.kept_at is not None
    assert (repo / build.record.kept_at / "a.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    assert run_git(repo, "show", "main:a.py").strip() == "VALUE = 1"


async def test_the_build_swarm_journal_is_keyed_by_task(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = init_repo(tmp_path, {"a.py": "VALUE = 1\n", "b.py": "OTHER = 1\n"})
    journal = Journal(tmp_path / "journal.jsonl")
    model = Building(changes=_two_changes())

    async with _build_harness(model, repo, monkeypatch, journal=journal) as harness:
        await harness.build_swarm(["make the first change", "make the second change"])

    entries = await journal.entries()
    assert {entry.agent for entry in entries} == {"task-1", "task-2"}
    first = [entry for entry in entries if entry.agent == "task-1"]
    assert [entry.detail for entry in first if entry.kind == "task"] == [
        "queued: make the first change", "started", "make the first change",
        "answered: verdict PASS, merged"]
    assert [entry.kind for entry in first][-3:] == ["verdict", "merge", "task"]
    assert [entry.detail for entry in first if entry.kind == "verdict"] == ["verdict PASS"]


async def test_one_suite_runs_at_a_time_while_the_agents_are_still_working(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = init_repo(tmp_path, {"a.py": "VALUE = 1\n", "b.py": "OTHER = 1\n"})
    log = tmp_path / "suite.log"
    script = tmp_path / "suite.py"
    script.write_text(
        "import pathlib, sys, time\n"
        "with pathlib.Path(sys.argv[1]).open('a', encoding='utf-8') as fh:\n"
        "    fh.write('start\\n'); fh.flush()\n"
        "    time.sleep(0.15)\n"
        "    fh.write('end\\n'); fh.flush()\n", encoding="utf-8")
    model = Building(changes=_two_changes())

    async with _build_harness(model, repo, monkeypatch) as harness:
        outcome = await harness.build_swarm(["make the first change", "make the second change"],
                                            test_cmd=[sys.executable, str(script), str(log)])

    assert {build.code for build in outcome.builds.values()} == {0}
    # Once in each worktree and once after each merge, and never two at once:
    # two suites at once would starve the agents that are still generating.
    assert log.read_text(encoding="utf-8").split() == ["start", "end"] * 4
