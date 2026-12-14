"""The swarm CLI: what it reports for a task that has no run, and what --build does.

The harness is replaced by one that returns given results, so what is under test
is the command itself - the lines it prints, the code it returns, the flags it
passes on - and one run goes through the real pipeline to prove the wiring.
"""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from typing import Any, cast

import pytest
from langchain_core.messages import AIMessage, BaseMessage

import istari.harness as harness_mod
from istari.agent.provider import ProviderConfig
from istari.agent.validate import Finding, Verdict
from istari.builder.pipeline import TaskBuild
from istari.builder.record import BuildRecord
from istari.harness import BuildSwarmResult, Harness, SwarmResult
from istari.swarm import Journal, MergeOutcome, Task, TaskResult
from istari.swarm import cli as swarm_cli
from tests.support.fake_chat import ScriptedChatModel, tool_call
from tests.support.gitfixture import init_repo, run_git


class _PartialHarness:
    """One task failed before the harness recorded a run or a verdict."""

    def __init__(self, root: Path) -> None:
        self.config = ProviderConfig(provider="openai", model="fake")
        self.root = root

    async def swarm(self, *_: Any, **__: Any) -> SwarmResult:
        task = Task(id="task-1", prompt="what is this?", root=str(self.root))
        result = TaskResult(task=task.model_copy(update={"state": "failed"}),
                            detail="cancelled")
        return SwarmResult(results=[result], runs={}, verdicts={})


async def test_a_task_missing_its_run_and_verdict_is_reported_not_a_keyerror(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    harness = _PartialHarness(tmp_path)
    args = Namespace(task=["what is this?"], root=str(tmp_path), stream=False)

    code = await swarm_cli._run(args, Journal(tmp_path / "journal.jsonl"),
                               cast(Harness, harness))

    captured = capsys.readouterr()
    assert code == 2
    assert "missing run, verdict for task 'task-1'" in captured.err
    assert "task-1" in captured.out and "MISSING" in captured.out


# ---------- --build: one change per task ----------


def _result(task_id: str, root: Path, state: str, detail: str) -> TaskResult:
    """What the scheduler reported for one task."""
    task = Task(id=task_id, prompt=f"change for {task_id}", root=str(root))
    return TaskResult(task=task.model_copy(update={"state": state}), detail=detail)


def _task_build(task_id: str, root: Path, *, code: int,
                merge: MergeOutcome | None) -> TaskBuild:
    """A finished build, as the pipeline hands one to the command."""
    prompt = f"change for {task_id}"
    record = BuildRecord(
        task=prompt, provider="openai", model="fake", agent=f"builder-{task_id}",
        branch=f"istari/builder-{task_id}", steps=[], artifact=None, stopped="answered",
        error=None, verdict=Verdict.of([Finding(name="tests_pass", passed=code == 0,
                                                detail="fixture")]),
        merge=merge, at=0.0)
    return TaskBuild(task=Task(id=task_id, prompt=prompt, root=str(root)), record=record,
                     code=code)


class _BuildHarness:
    """Given results, behind the same call the real harness answers.

    The signature is the real one on purpose: a flag the command passes under a
    name the harness does not have is a TypeError here rather than a surprise on
    a machine with a model on it.
    """

    def __init__(self, root: Path, results: list[TaskResult], builds: dict[str, TaskBuild],
                 integration: str | None) -> None:
        self.config = ProviderConfig(provider="openai", model="fake")
        self.root = root
        self.results = results
        self.builds = builds
        self.integration = integration
        self.seen: dict[str, Any] = {}

    async def build_swarm(self, tasks: list[str], *, ids: list[str] | None = None,
                          target: str = "main", worktrees: Path | None = None,
                          test_cmd: list[str] | None = None, merge: bool = True,
                          on_step: Any = None, on_token: Any = None, on_line: Any = None,
                          on_start: Any = None, on_finish: Any = None) -> BuildSwarmResult:
        self.seen.update(tasks=list(tasks), ids=ids, target=target, worktrees=worktrees,
                         test_cmd=test_cmd, merge=merge)
        for result in self.results:
            on_start(result.task)
            on_finish(result)
        return BuildSwarmResult(results=self.results, builds=self.builds,
                                integration=self.integration)


def _build_args(tmp_path: Path) -> Namespace:
    return Namespace(task=["first change", "second change"], root=str(tmp_path),
                     stream=False, target="main", worktrees=None, test_cmd=None,
                     no_merge=False)


async def test_build_mode_reports_each_change_and_the_integration_branch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    merged = _task_build("task-1", tmp_path, code=0, merge=MergeOutcome(
        branch="istari/builder-task-1", state="merged",
        detail="merged into istari/integrate-main-1"))
    conflicted = _task_build("task-2", tmp_path, code=1, merge=MergeOutcome(
        branch="istari/builder-task-2", state="conflict",
        detail="CONFLICT (content): Merge conflict in a.py"))
    results = [_result("task-1", tmp_path, "answered", "verdict PASS, merged"),
               _result("task-2", tmp_path, "failed",
                       "conflict: CONFLICT (content): Merge conflict in a.py")]
    harness = _BuildHarness(tmp_path, results, {"task-1": merged, "task-2": conflicted},
                            "istari/integrate-main-1")

    code = await swarm_cli._run_build(_build_args(tmp_path), cast(Harness, harness))

    out = capsys.readouterr().out
    assert code == 1, "the worst code any task earned"
    assert "[task-1] start: change for task-1" in out
    assert "[task-2] failed: conflict: CONFLICT" in out
    assert "task-1     answered  MERGED  change for task-1" in out
    assert "task-2     failed    CONFLICT  change for task-2" in out
    assert "integration branch: istari/integrate-main-1 (read it, then merge it yourself)" in out


async def test_a_build_that_broke_is_exit_2(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    broken = _task_build("task-1", tmp_path, code=2, merge=None)
    harness = _BuildHarness(tmp_path, [_result("task-1", tmp_path, "failed", "stopped: error")],
                            {"task-1": broken}, None)

    code = await swarm_cli._run_build(_build_args(tmp_path), cast(Harness, harness))

    out = capsys.readouterr().out
    assert code == 2
    assert "task-1     failed    ERROR  change for task-1" in out
    assert "integration branch" not in out, "nothing was integrated, so there is no branch to name"


async def test_a_task_missing_its_build_is_reported_not_a_keyerror(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    harness = _BuildHarness(tmp_path, [_result("task-1", tmp_path, "failed", "cancelled")],
                            {}, None)

    code = await swarm_cli._run_build(_build_args(tmp_path), cast(Harness, harness))

    captured = capsys.readouterr()
    assert code == 2
    assert "missing build for task 'task-1'" in captured.err
    assert "task-1" in captured.out and "MISSING" in captured.out


async def test_the_build_flags_reach_the_harness(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    harness = _BuildHarness(tmp_path, [], {}, None)
    args = _build_args(tmp_path)
    args.target = "feature"
    args.worktrees = str(tmp_path / "elsewhere")
    args.test_cmd = "pytest -q"
    args.no_merge = True

    await swarm_cli._run_build(args, cast(Harness, harness))

    assert harness.seen["target"] == "feature"
    assert harness.seen["worktrees"] == tmp_path / "elsewhere"
    assert harness.seen["test_cmd"] == ["pytest", "-q"], "a command is argv, never a shell string"
    assert harness.seen["merge"] is False


async def test_a_target_that_does_not_exist_costs_a_message_and_nothing_else(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = init_repo(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))

    code = await swarm_cli._amain(["raise VALUE to 2", "--build", "--root", str(repo),
                                   "--provider", "openai", "--model", "fake",
                                   "--target", "nope"])

    assert code == 2
    assert "target branch 'nope' does not exist" in capsys.readouterr().err
    assert not (repo / ".worktrees").exists()
    assert "istari/" not in run_git(repo, "branch", "--list")


class _Editing(ScriptedChatModel):
    """Reads a.py, raises VALUE, reports - the shortest run that ends answered."""

    def _next(self, messages: list[BaseMessage], **kwargs: Any) -> AIMessage:
        self.calls.append(list(messages))
        done = [str(getattr(message, "name", "")) for message in messages
                if getattr(message, "type", "") == "tool"]
        if "read_file" not in done:
            return AIMessage(content="", tool_calls=[tool_call("read_file", {"path": "a.py"}, "c1")])
        if "edit_file" not in done:
            return AIMessage(content="", tool_calls=[tool_call(
                "edit_file", {"path": "a.py", "old": "VALUE = 1", "new": "VALUE = 2"}, "c2")])
        return AIMessage(content="", tool_calls=[tool_call("ChangeArtifact", {
            "summary": "Raised VALUE to 2.", "files_changed": ["a.py"], "risks": ["none"],
            "confidence": 0.9}, "call_report")])


async def test_build_mode_runs_the_pipeline_and_reports_the_branch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The real harness, the real pipeline and real git; only the model is scripted."""
    repo = init_repo(tmp_path)
    before = run_git(repo, "rev-parse", "main")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setattr(harness_mod, "build_model", lambda *args, **kwargs: _Editing())

    code = await swarm_cli._amain(["raise VALUE to 2", "--build", "--root", str(repo),
                                   "--provider", "openai", "--model", "fake"])

    out = capsys.readouterr().out
    assert code == 0, out
    assert "task-1     answered  MERGED  raise VALUE to 2" in out
    assert "[task-1] verdict: PASS" in out
    branch = next(line.split()[2] for line in out.splitlines()
                  if line.startswith("integration branch: "))
    assert run_git(repo, "show", f"{branch}:a.py").strip() == "VALUE = 2"
    assert run_git(repo, "rev-parse", "main") == before, "the target is never merged into"
    assert [path.name for path in (repo / ".worktrees").iterdir()] == []
