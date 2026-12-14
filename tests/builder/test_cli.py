"""`istari build`: target, commit, integration, exit code, record.

A passing change is committed on its own branch, integrated and released, and
the target is never merged into. Every way it can end is an exit code and a
record: a branch that does not integrate keeps its worktree, a commit that
cannot be made is still recorded, and an interrupted build still writes what
the run did before it stopped.
"""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from istari.agent.schema import ToolResultStep
from istari.agent.validate import Finding, Verdict
from istari.builder import cli as build_cli
from istari.builder.record import BuildRecord
from istari.builder.schema import BuildRun
from istari.results import read_records, results_path
from istari.swarm import GitError, MergeOutcome, MergeQueue, WorktreePool, commit_paths
from tests.support.builder import raising_model
from tests.support.fake_chat import ScriptedChatModel
from tests.support.gitfixture import init_repo, run_git


async def _build(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, repo: Path, *extra: str,
                 model: Callable[..., Any] | None = None) -> int:
    """istari build in repo, against a scripted model and a results directory of its own."""
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(build_cli, "build_model", model or (lambda *args, **kwargs: raising_model()))
    return await build_cli._amain([
        "raise VALUE to 2", "--root", str(repo), "--provider", "openai", "--model", "fake",
        "--agent", "agent-1", *extra])


def _record() -> BuildRecord:
    return read_records(results_path("build-openai-fake.jsonl"), BuildRecord)[0]


def _integration(out: str) -> str:
    """The scratch branch the queue said it integrated into."""
    line = next(line for line in out.splitlines() if line.startswith("integration branch: "))
    return line.split()[2]


async def test_a_passing_change_is_committed_integrated_and_released(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = init_repo(tmp_path)
    before = run_git(repo, "rev-parse", "main")

    code = await _build(monkeypatch, tmp_path, repo)
    out = capsys.readouterr().out

    assert code == 0, out
    assert run_git(repo, "show", f"{_integration(out)}:a.py").strip() == "VALUE = 2"
    assert run_git(repo, "rev-parse", "main") == before, "the target is never merged into"
    assert not (repo / ".worktrees" / "agent-1").exists(), "a merged change leaves no worktree"
    record = _record()
    assert record.verdict.passed
    assert record.merge is not None and record.merge.state == "merged"
    assert record.kept_at is None and record.detail is None


async def test_the_worktree_starts_from_the_target_and_not_from_head(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = init_repo(tmp_path)
    run_git(repo, "checkout", "-q", "-b", "feature")
    (repo / "a.py").write_text("VALUE = 99\n", encoding="utf-8")
    run_git(repo, "commit", "-qam", "feature work")

    code = await _build(monkeypatch, tmp_path, repo, "--target", "main")
    out = capsys.readouterr().out

    # The scripted edit replaces "VALUE = 1", which only the target's a.py has.
    assert code == 0, out
    assert run_git(repo, "show", f"{_integration(out)}:a.py").strip() == "VALUE = 2"


async def test_a_target_that_does_not_exist_costs_a_message_and_nothing_else(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = init_repo(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    code = await build_cli._amain(["raise VALUE to 2", "--root", str(repo), "--provider", "openai",
                                   "--model", "fake", "--target", "nope"])

    assert code == 2
    assert "target branch 'nope' does not exist" in capsys.readouterr().err
    assert not (repo / ".worktrees").exists()
    assert "istari/" not in run_git(repo, "branch", "--list")


async def test_a_branch_that_does_not_integrate_is_exit_1_and_keeps_its_worktree(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = init_repo(tmp_path)

    def build(*args: object, **kwargs: object) -> ScriptedChatModel:
        # The target moves under the agent, as it does when another change lands first.
        (repo / "a.py").write_text("VALUE = 3\n", encoding="utf-8")
        run_git(repo, "commit", "-qam", "someone else")
        return raising_model()

    code = await _build(monkeypatch, tmp_path, repo, model=build)
    out = capsys.readouterr().out

    assert code == 1, out
    assert "conflict" in out
    assert (repo / ".worktrees" / "agent-1" / "a.py").read_text(encoding="utf-8") == "VALUE = 2\n"
    record = _record()
    assert record.merge is not None and record.merge.state == "conflict"
    assert record.kept_at == ".worktrees/agent-1"


async def test_a_test_command_that_rewrites_the_change_is_not_committed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = init_repo(tmp_path)
    rewriter = tmp_path / "rewrite.py"
    rewriter.write_text("import pathlib\npathlib.Path('a.py').write_text('VALUE = 9\\n')\n",
                        encoding="utf-8")

    code = await _build(monkeypatch, tmp_path, repo, "--test-cmd", f"python3 {rewriter}")
    out = capsys.readouterr().out

    assert code == 1, out
    assert "PASS  tests_pass" in out and "FAIL  tests_left_changes" in out
    assert run_git(repo, "rev-parse", "istari/agent-1") == run_git(repo, "rev-parse", "main"), (
        "the verdict judged one tree and the commit would have carried another")
    assert (repo / ".worktrees" / "agent-1" / "a.py").read_text(encoding="utf-8") == "VALUE = 9\n"
    record = _record()
    assert record.verdict.failed_names == ("tests_left_changes",)
    assert record.merge is not None and record.merge.state == "rejected"


async def test_a_commit_that_cannot_be_made_is_exit_2_and_still_recorded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = init_repo(tmp_path)

    async def refuse(worktree: Path, paths: Sequence[str], message: str) -> str:
        raise GitError(("commit",), 1, "fatal: Unable to create '.git/index.lock': File exists.")

    monkeypatch.setattr(build_cli, "commit_paths", refuse)
    code = await _build(monkeypatch, tmp_path, repo)

    assert code == 2
    assert "commit failed" in capsys.readouterr().err
    record = _record()
    assert record.detail is not None and record.detail.startswith("commit failed")
    assert record.merge is None, "an uncommitted branch is not offered to the queue"
    assert record.kept_at == ".worktrees/agent-1"
    assert (repo / ".worktrees" / "agent-1" / "a.py").read_text(encoding="utf-8") == "VALUE = 2\n"


async def test_an_integration_that_breaks_is_exit_2(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo = init_repo(tmp_path)

    async def broken(queue: MergeQueue, branch: str, verdict: Verdict) -> MergeOutcome:
        return MergeOutcome(branch=branch, state="failed", detail="git worktree add failed (128)")

    monkeypatch.setattr(build_cli, "_integrate", broken)
    code = await _build(monkeypatch, tmp_path, repo)

    assert code == 2
    record = _record()
    assert record.merge is not None and record.merge.state == "failed"
    assert record.kept_at == ".worktrees/agent-1"
    assert run_git(repo, "show", "istari/agent-1:a.py").strip() == "VALUE = 2", (
        "the commit is kept; it is the integration that broke")


async def test_a_git_failure_while_integrating_is_an_outcome(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = init_repo(tmp_path)
    worktree = await WorktreePool(repo).acquire("agent-1", "istari/agent-1")
    (worktree.path / "a.py").write_text("VALUE = 2\n", encoding="utf-8")
    await commit_paths(worktree.path, ["a.py"], "istari: agent-1")
    run_git(repo, "branch", "istari/taken")
    queue = MergeQueue(repo, "main", integration="istari/taken")
    verdict = Verdict.of([Finding(name="tests_pass", passed=True, detail="fixture")])

    outcome = await build_cli._integrate(queue, "istari/agent-1", verdict)

    assert outcome is not None and outcome.state == "failed"
    assert "already exists" in outcome.detail
    assert "integration failed" in capsys.readouterr().err
    assert run_git(repo, "show", "istari/agent-1:a.py").strip() == "VALUE = 2"


async def test_the_model_flags_reach_the_model_and_the_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo = init_repo(tmp_path)
    seen: dict[str, Any] = {}

    def build(*args: object, **kwargs: Any) -> ScriptedChatModel:
        seen.update(kwargs)
        return raising_model()

    async def run(*args: object, **kwargs: Any) -> BuildRun:
        seen["run"] = kwargs
        return BuildRun(task="raise VALUE to 2", stopped="answered")

    monkeypatch.setattr(build_cli, "run_build", run)
    await _build(monkeypatch, tmp_path, repo, "--max-tokens", "4096", "--temperature", "0.7",
                 "--ctx-per-slot", "16384", model=build)

    assert seen["max_tokens"] == 4096 and seen["temperature"] == 0.7
    assert seen["run"]["max_tokens"] == 4096 and seen["run"]["ctx_per_slot"] == 16384


def test_a_git_error_detail_keeps_the_explanatory_tail() -> None:
    text = "x" * 300 + "\nfinal: fatal: Unable to create '.git/index.lock': File exists."
    exc = GitError(("commit",), 1, text)

    line = build_cli._one_line(exc)

    assert line.endswith("File exists."), line


@pytest.mark.parametrize("interruption", [KeyboardInterrupt("stop"), asyncio.CancelledError()])
async def test_an_interrupted_build_still_writes_a_record(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, interruption: BaseException
) -> None:
    repo = init_repo(tmp_path)

    async def interrupted(*args: Any, **kwargs: Any) -> BuildRun:
        await kwargs["on_step"](ToolResultStep(name="read_file", content='{"ok":true}',
                                               paths=["a.py"]))
        raise interruption

    monkeypatch.setattr(build_cli, "run_build", interrupted)
    with pytest.raises(type(interruption)):
        await _build(monkeypatch, tmp_path, repo)

    record = _record()
    assert record.stopped == "error"
    assert record.error is not None and "interrupted" in record.error
    assert record.verdict.passed is False
    assert "interrupted" in record.verdict.findings[0].detail
    assert len(record.steps) == 1, "the record shows what the run did before it stopped"
    assert record.merge is None
    assert record.kept_at == ".worktrees/agent-1"
    assert (repo / ".worktrees" / "agent-1").exists()


async def test_the_single_build_runs_the_suite_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo = init_repo(tmp_path)
    log = tmp_path / "suite.log"
    script = tmp_path / "suite.py"
    script.write_text(
        "import pathlib, sys\n"
        "with pathlib.Path(sys.argv[1]).open('a', encoding='utf-8') as fh:\n"
        "    fh.write('ran\\n')\n", encoding="utf-8")

    code = await _build(monkeypatch, tmp_path, repo,
                        "--test-cmd", f"{sys.executable} {script} {log}")

    assert code == 0
    assert log.read_text(encoding="utf-8").split() == ["ran"], (
        "the merged tree is the tree the verdict tested; a second run would only cost a "
        "second suite")

