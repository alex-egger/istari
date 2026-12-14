"""The merge queue: the verdict decides, a conflict is an outcome, main never moves."""

from __future__ import annotations

from pathlib import Path

import pytest
from gitfixture import init_repo, run_git

from istari.agent.validate import Finding, Verdict
from istari.swarm import GitError, MergeQueue, WorktreePool, commit_paths
from istari.swarm.git import index_drift


def _verdict(passed: bool) -> Verdict:
    return Verdict(passed=passed,
                   findings=[Finding(name="tests_pass", passed=passed, detail="fixture")])


async def _agent_branch(repo: Path, agent: str, content: str,
                        filename: str = "a.py") -> str:
    """An agent branch with one committed change, as the harness would leave it."""
    pool = WorktreePool(repo)
    branch = f"istari/{agent}"
    worktree = await pool.acquire(agent, branch)
    (worktree.path / filename).write_text(content, encoding="utf-8")
    await commit_paths(worktree.path, [filename], f"istari: {agent}")
    await pool.release(worktree)
    return branch


def test_index_drift_reports_every_path_whose_entry_differs() -> None:
    """The index entry is mode, blob and stage: the content, not a timestamp."""
    same = {"a.py": "100644 1111111 0"}
    assert index_drift(same, dict(same)) == []
    assert index_drift(same, {"a.py": "100644 2222222 0", "b.py": "100644 3333333 0"}) == [
        "a.py", "b.py"]
    assert index_drift(same, {}) == ["a.py"], "a path that went away is a difference too"


async def test_a_commit_carries_only_the_paths_it_was_given(tmp_path: Path) -> None:
    repo = init_repo(tmp_path)
    worktree = await WorktreePool(repo).acquire("agent-1", "istari/agent-1")
    (worktree.path / "a.py").write_text("VALUE = 2\n", encoding="utf-8")
    (worktree.path / "__pycache__").mkdir()
    (worktree.path / "__pycache__" / "a.pyc").write_bytes(b"\x00\x01")

    sha = await commit_paths(worktree.path, ["a.py"], "istari: agent-1")

    assert run_git(repo, "show", "--name-only", "--format=", sha).split() == ["a.py"]


async def test_a_failed_verdict_is_rejected_before_any_git_work(tmp_path: Path) -> None:
    repo = init_repo(tmp_path)
    queue = MergeQueue(repo, "main", integration="istari/test-integration")

    outcome = await queue.submit("istari/nope", _verdict(False))

    assert outcome.state == "rejected"
    assert "tests_pass" in outcome.detail, "the reason is the finding that failed"
    assert await queue.drain() == []
    assert "istari/test-integration" not in run_git(repo, "branch", "--list")


async def test_a_passing_verdict_for_a_missing_branch_is_rejected(tmp_path: Path) -> None:
    repo = init_repo(tmp_path)

    outcome = await MergeQueue(repo, "main").submit("istari/ghost", _verdict(True))

    assert outcome.state == "rejected"
    assert "does not exist" in outcome.detail


async def test_two_passing_branches_are_merged_into_a_scratch_branch(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, {"a.py": "VALUE = 1\n", "b.py": "OTHER = 1\n"})
    before = run_git(repo, "rev-parse", "main")
    first = await _agent_branch(repo, "agent-1", "VALUE = 2\n", "a.py")
    second = await _agent_branch(repo, "agent-2", "OTHER = 2\n", "b.py")
    queue = MergeQueue(repo, "main", integration="istari/test-integration")

    queued = [await queue.submit(first, _verdict(True)),
              await queue.submit(second, _verdict(True))]
    outcomes = await queue.drain()

    assert [o.state for o in queued] == ["queued", "queued"]
    assert [o.state for o in outcomes] == ["merged", "merged"]
    assert queue.last_integration == "istari/test-integration"
    assert run_git(repo, "show", "istari/test-integration:a.py").strip() == "VALUE = 2"
    assert run_git(repo, "show", "istari/test-integration:b.py").strip() == "OTHER = 2"
    assert run_git(repo, "rev-parse", "main") == before, "main must not move"
    assert (repo / "a.py").read_text(encoding="utf-8") == "VALUE = 1\n"


async def test_a_conflict_is_an_outcome_and_the_queue_carries_on(tmp_path: Path) -> None:
    repo = init_repo(tmp_path)
    first = await _agent_branch(repo, "agent-1", "VALUE = 2\n")
    second = await _agent_branch(repo, "agent-2", "VALUE = 3\n")
    queue = MergeQueue(repo, "main", integration="istari/test-integration")
    await queue.submit(first, _verdict(True))
    await queue.submit(second, _verdict(True))

    outcomes = await queue.drain()

    assert [o.state for o in outcomes] == ["merged", "conflict"]
    assert "CONFLICT" in outcomes[1].detail
    assert run_git(repo, "show", "istari/test-integration:a.py").strip() == "VALUE = 2"
    assert (repo / "a.py").read_text(encoding="utf-8") == "VALUE = 1\n"


async def test_the_integration_worktree_does_not_outlive_the_drain(tmp_path: Path) -> None:
    repo = init_repo(tmp_path)
    branch = await _agent_branch(repo, "agent-1", "VALUE = 2\n")
    queue = MergeQueue(repo, "main", integration="istari/test-integration")
    await queue.submit(branch, _verdict(True))

    await queue.drain()

    leftovers = [p.name for p in (repo / ".worktrees").iterdir()]
    assert leftovers == [], f"the integration worktree should be gone, found {leftovers}"


async def test_draining_an_empty_queue_does_nothing(tmp_path: Path) -> None:
    repo = init_repo(tmp_path)
    queue = MergeQueue(repo, "main", integration="istari/test-integration")

    assert await queue.drain() == []
    assert "istari/test-integration" not in run_git(repo, "branch", "--list")


async def test_drain_refuses_to_reuse_an_integration_branch(tmp_path: Path) -> None:
    repo = init_repo(tmp_path)
    branch = await _agent_branch(repo, "agent-1", "VALUE = 2\n")
    queue = MergeQueue(repo, "main", integration="istari/test-integration")
    await queue.submit(branch, _verdict(True))
    await queue.drain()

    await queue.submit(branch, _verdict(True))

    with pytest.raises(GitError, match="already exists"):
        await queue.drain()
