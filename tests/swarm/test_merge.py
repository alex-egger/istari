"""The merge queue: the verdict decides, a conflict is an outcome, main never moves."""

from __future__ import annotations

import asyncio
import importlib
from pathlib import Path

import pytest

from istari.agent.validate import Finding, Verdict
from istari.swarm import GitError, MergeQueue, WorktreePool, commit_paths
from istari.swarm.git import HARNESS_IDENTITY, index_drift, worktree_admin
from tests.support.gitfixture import init_repo, run_git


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


async def test_a_merge_succeeds_without_a_host_git_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No gitconfig identity on the host: the harness identity still makes the merge commit."""
    repo = init_repo(tmp_path)
    run_git(repo, "config", "--unset", "user.name")
    run_git(repo, "config", "--unset", "user.email")
    empty_home = tmp_path / "empty-home"
    empty_home.mkdir()
    monkeypatch.setenv("HOME", str(empty_home))
    branch = await _agent_branch(repo, "agent-1", "VALUE = 2\n")
    queue = MergeQueue(repo, "main", integration="istari/test-integration")
    await queue.submit(branch, _verdict(True))

    (outcome,) = await queue.drain()

    assert outcome.state == "merged"
    assert run_git(repo, "show", "istari/test-integration:a.py").strip() == "VALUE = 2"


async def test_the_merge_names_the_harness_whatever_the_host_config_says(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The identity is passed per command, so this does not depend on this host's gitconfig."""
    repo = init_repo(tmp_path)
    branch = await _agent_branch(repo, "agent-1", "VALUE = 2\n")
    from istari.swarm import merge as merge_mod

    real_git = merge_mod.git
    commands: list[tuple[str, ...]] = []

    async def recording(*args: str, cwd: Path, check: bool = True) -> str:
        if "merge" in args and "--abort" not in args:
            commands.append(args)
        return await real_git(*args, cwd=cwd, check=check)

    monkeypatch.setattr(merge_mod, "git", recording)
    queue = MergeQueue(repo, "main", integration="istari/test-integration")
    await queue.submit(branch, _verdict(True))

    (outcome,) = await queue.drain()

    assert outcome.state == "merged"
    (command,) = commands
    assert command[:len(HARNESS_IDENTITY) + 1] == (*HARNESS_IDENTITY, "merge")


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


async def test_a_failure_in_the_middle_of_a_batch_restores_the_rest_of_the_queue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = init_repo(tmp_path)
    first = await _agent_branch(repo, "agent-1", "VALUE = 2\n", "a.py")
    second = await _agent_branch(repo, "agent-2", "OTHER = 2\n", "b.py")
    third = await _agent_branch(repo, "agent-3", "THIRD = 2\n", "c.py")
    from istari.swarm import merge as merge_mod

    real_git = merge_mod.git
    merges = 0

    async def flaky(*args: str, cwd: Path, check: bool = True) -> str:
        nonlocal merges
        if "merge" in args and "--abort" not in args:
            merges += 1
            if merges == 2:
                raise RuntimeError("the caller's sink blew up")
        return await real_git(*args, cwd=cwd, check=check)

    monkeypatch.setattr(merge_mod, "git", flaky)
    queue = MergeQueue(repo, "main")
    for branch in (first, second, third):
        await queue.submit(branch, _verdict(True))

    with pytest.raises(RuntimeError, match="sink blew up"):
        await queue.drain()

    outcomes = await queue.drain()
    assert [o.branch for o in outcomes] == [second, third]
    assert [o.state for o in outcomes] == ["merged", "merged"]


async def test_an_unexpected_failure_mid_batch_keeps_every_unmerged_branch_queued(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = init_repo(tmp_path)
    first = await _agent_branch(repo, "agent-1", "VALUE = 2\n")
    second = await _agent_branch(repo, "agent-2", "VALUE = 3\n")
    third = await _agent_branch(repo, "agent-3", "OTHER = 3\n", "b.py")
    queue = MergeQueue(repo, "main")

    async def refuse_abort(path: Path) -> bool:
        return False

    monkeypatch.setattr(queue, "_abort", refuse_abort)
    for branch in (first, second, third):
        await queue.submit(branch, _verdict(True))

    outcomes = await queue.drain()
    assert [o.branch for o in outcomes] == [first, second]
    assert [o.state for o in outcomes] == ["merged", "failed"]

    remaining = await queue.drain()
    assert [o.branch for o in remaining] == [third]
    assert [o.state for o in remaining] == ["merged"]


async def test_a_persistent_failure_stops_the_drain_and_requeues_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = init_repo(tmp_path)
    first = await _agent_branch(repo, "agent-1", "VALUE = 2\n", "a.py")
    second = await _agent_branch(repo, "agent-2", "OTHER = 2\n", "b.py")
    third = await _agent_branch(repo, "agent-3", "THIRD = 2\n", "c.py")
    from istari.swarm import merge as merge_mod

    real_git = merge_mod.git
    broken = True

    async def failing(*args: str, cwd: Path, check: bool = True) -> str:
        if broken and "merge" in args and "--abort" not in args:
            raise GitError(("merge",), 1,
                           "fatal: Unable to create '.git/index.lock': File exists.", "")
        return await real_git(*args, cwd=cwd, check=check)

    monkeypatch.setattr(merge_mod, "git", failing)
    queue = MergeQueue(repo, "main")
    for branch in (first, second, third):
        await queue.submit(branch, _verdict(True))

    outcomes = await queue.drain()

    assert [o.branch for o in outcomes] == [first, second, third]
    assert [o.state for o in outcomes] == ["failed", "queued", "queued"]
    assert "no merge was in progress" in outcomes[0].detail
    assert "drain stopped at" in outcomes[0].detail
    assert outcomes[1].detail == f"not attempted: the integration stopped at {first}"
    assert outcomes[2].detail == f"not attempted: the integration stopped at {first}"
    assert queue._queued == [second, third]

    broken = False
    retried = await queue.drain()
    assert [o.branch for o in retried] == [second, third]
    assert [o.state for o in retried] == ["merged", "merged"]


async def test_a_vanished_branch_fails_and_the_drain_continues(tmp_path: Path) -> None:
    repo = init_repo(tmp_path)
    first = await _agent_branch(repo, "agent-1", "VALUE = 2\n", "a.py")
    second = await _agent_branch(repo, "agent-2", "OTHER = 2\n", "b.py")
    queue = MergeQueue(repo, "main", integration="istari/test-integration")
    await queue.submit(first, _verdict(True))
    await queue.submit(second, _verdict(True))
    run_git(repo, "branch", "-D", first)

    outcomes = await queue.drain()

    assert [o.branch for o in outcomes] == [first, second]
    assert [o.state for o in outcomes] == ["failed", "merged"]
    assert "no longer exists" in outcomes[0].detail
    assert run_git(repo, "show", "istari/test-integration:b.py").strip() == "OTHER = 2"


async def test_a_merge_that_never_started_is_failed_not_a_failed_abort(tmp_path: Path) -> None:
    repo = init_repo(tmp_path)
    tree = run_git(repo, "rev-parse", "main^{tree}").strip()
    root = run_git(repo, "commit-tree", tree, "-m", "unrelated").strip()
    run_git(repo, "branch", "unrelated", root)
    queue = MergeQueue(repo, "main", integration="istari/test-integration")
    await queue.submit("unrelated", _verdict(True))

    (outcome,) = await queue.drain()

    assert outcome.state == "failed"
    assert "unrelated histories" in outcome.detail
    assert "no merge was in progress" in outcome.detail
    assert "could not abort" not in outcome.detail


def test_the_conflict_detail_keeps_the_explanatory_tail() -> None:
    body = "\n".join(
        [f"Auto-merging f{i}.py\nCONFLICT (content): Merge conflict in f{i}.py" for i in range(6)]
        + ["Automatic merge failed; fix conflicts and then commit the result."])
    exc = GitError(("merge",), 1, "", body)

    detail = MergeQueue._conflict_detail(exc)

    assert detail.endswith("Automatic merge failed; fix conflicts and then commit the result.")
    assert "CONFLICT" in detail


async def test_two_runs_get_different_integration_branches(tmp_path: Path) -> None:
    repo = init_repo(tmp_path)
    first = await _agent_branch(repo, "agent-1", "VALUE = 2\n")
    second = await _agent_branch(repo, "agent-2", "OTHER = 2\n", "b.py")
    one = MergeQueue(repo, "main")
    two = MergeQueue(repo, "main")

    await one.submit(first, _verdict(True))
    await one.drain()
    await two.submit(second, _verdict(True))
    await two.drain()

    assert one.last_integration is not None and two.last_integration is not None
    assert one.last_integration != two.last_integration


async def test_a_held_merge_lock_fails_clearly_and_keeps_the_branch_queued(
    tmp_path: Path,
) -> None:
    import fcntl
    import os

    repo = init_repo(tmp_path)
    branch = await _agent_branch(repo, "agent-1", "VALUE = 2\n")
    queue = MergeQueue(repo, "main", integration="istari/test-integration", lock_timeout=0.1)
    await queue.submit(branch, _verdict(True))
    lock_path = repo / ".git" / "istari-merge.lock"
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        with pytest.raises(GitError, match="holding the lock"):
            await queue.drain()
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    (outcome,) = await queue.drain()
    assert outcome.state == "merged"


# ---------- a persistent queue: one integration branch across many drains ----------


async def test_a_persistent_queue_builds_each_drain_on_the_one_before(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, {"a.py": "VALUE = 1\n", "b.py": "OTHER = 1\n"})
    first = await _agent_branch(repo, "agent-1", "VALUE = 2\n", "a.py")
    second = await _agent_branch(repo, "agent-2", "OTHER = 2\n", "b.py")
    queue = MergeQueue(repo, "main", integration="istari/test-integration", persistent=True)

    one = await queue.integrate(first, _verdict(True))
    two = await queue.integrate(second, _verdict(True))

    assert [one.state, two.state] == ["merged", "merged"]
    assert run_git(repo, "show", "istari/test-integration:a.py").strip() == "VALUE = 2"
    assert run_git(repo, "show", "istari/test-integration:b.py").strip() == "OTHER = 2"
    # The second drain reused the branch the first created, rather than being
    # refused for a name that already exists.
    assert run_git(repo, "rev-list", "--merges", "--count",
                   "istari/test-integration").strip() == "2"


async def test_finish_removes_the_integration_worktree_and_keeps_the_branch(tmp_path: Path) -> None:
    repo = init_repo(tmp_path)
    branch = await _agent_branch(repo, "agent-1", "VALUE = 2\n")
    queue = MergeQueue(repo, "main", integration="istari/test-integration", persistent=True)
    await queue.integrate(branch, _verdict(True))
    kept = [path.name for path in (repo / ".worktrees").iterdir()]

    await queue.finish()

    assert len(kept) == 1 and kept[0].startswith("integration-"), kept
    assert [path.name for path in (repo / ".worktrees").iterdir()] == []
    assert "istari/test-integration" in run_git(repo, "branch", "--list")
    assert run_git(repo, "show", "istari/test-integration:a.py").strip() == "VALUE = 2"


async def test_finish_on_a_queue_that_never_drained_does_nothing(tmp_path: Path) -> None:
    repo = init_repo(tmp_path)
    queue = MergeQueue(repo, "main", persistent=True)

    await queue.finish()

    assert not (repo / ".worktrees").exists()
    assert "istari/" not in run_git(repo, "branch", "--list")


async def test_a_suite_failure_after_a_merge_puts_the_integration_branch_back(
        tmp_path: Path) -> None:
    repo = init_repo(tmp_path, {"a.py": "VALUE = 1\n", "b.py": "OTHER = 1\n"})
    first = await _agent_branch(repo, "agent-1", "VALUE = 2\n", "a.py")
    second = await _agent_branch(repo, "agent-2", "OTHER = 2\n", "b.py")
    seen: list[str] = []

    async def tests(path: Path) -> tuple[bool, str]:
        """Passes with either change alone and fails with both: they do not fit together."""
        a = (path / "a.py").read_text(encoding="utf-8").strip()
        b = (path / "b.py").read_text(encoding="utf-8").strip()
        seen.append(f"{a} | {b}")
        if a == "VALUE = 2" and b == "OTHER = 2":
            return False, "both changes are present"
        return True, "ok"

    queue = MergeQueue(repo, "main", integration="istari/test-integration", persistent=True,
                       run_tests=tests)

    one = await queue.integrate(first, _verdict(True))
    two = await queue.integrate(second, _verdict(True))

    assert [one.state, two.state] == ["merged", "tests_failed"]
    assert "both changes are present" in two.detail
    assert seen == ["VALUE = 2 | OTHER = 1", "VALUE = 2 | OTHER = 2"], (
        "the suite ran in the integration worktree, after each merge")
    assert run_git(repo, "show", "istari/test-integration:a.py").strip() == "VALUE = 2"
    assert run_git(repo, "show", "istari/test-integration:b.py").strip() == "OTHER = 1", (
        "the branch is back at the commit before the merge the suite failed")


async def test_the_next_branch_is_integrated_onto_the_tree_that_passed(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, {"a.py": "VALUE = 1\n", "b.py": "OTHER = 1\n",
                                "c.py": "THIRD = 1\n"})
    first = await _agent_branch(repo, "agent-1", "VALUE = 2\n", "a.py")
    second = await _agent_branch(repo, "agent-2", "OTHER = 2\n", "b.py")
    third = await _agent_branch(repo, "agent-3", "THIRD = 2\n", "c.py")

    async def tests(path: Path) -> tuple[bool, str]:
        both = ((path / "a.py").read_text(encoding="utf-8").strip() == "VALUE = 2"
                and (path / "b.py").read_text(encoding="utf-8").strip() == "OTHER = 2")
        return not both, "both changes are present" if both else "ok"

    queue = MergeQueue(repo, "main", integration="istari/test-integration", persistent=True,
                       run_tests=tests)
    outcomes = [await queue.integrate(branch, _verdict(True))
                for branch in (first, second, third)]

    assert [outcome.state for outcome in outcomes] == ["merged", "tests_failed", "merged"]
    assert run_git(repo, "show", "istari/test-integration:a.py").strip() == "VALUE = 2"
    assert run_git(repo, "show", "istari/test-integration:b.py").strip() == "OTHER = 1"
    assert run_git(repo, "show", "istari/test-integration:c.py").strip() == "THIRD = 2"


async def test_the_suite_runs_in_the_integration_worktree_and_leaves_it_clean(
        tmp_path: Path) -> None:
    repo = init_repo(tmp_path, {"a.py": "VALUE = 1\n", ".gitignore": ".venv/\n"})
    branch = await _agent_branch(repo, "agent-1", "VALUE = 2\n")

    async def tests(path: Path) -> tuple[bool, str]:
        (path / "scratch.txt").write_text("left behind", encoding="utf-8")
        (path / ".venv").mkdir(exist_ok=True)
        (path / ".venv" / "pyvenv.cfg").write_text("home = /usr\n", encoding="utf-8")
        return True, "ok"

    queue = MergeQueue(repo, "main", integration="istari/test-integration", persistent=True,
                       run_tests=tests)
    outcome = await queue.integrate(branch, _verdict(True))
    worktree = next(iter((repo / ".worktrees").iterdir()))

    assert outcome.state == "merged"
    assert (worktree / "a.py").read_text(encoding="utf-8") == "VALUE = 2\n"
    assert not (worktree / "scratch.txt").exists(), "what the suite left is not the branch's"
    assert (worktree / ".venv" / "pyvenv.cfg").exists(), (
        "ignored scratch stays: a suite that rebuilt it for every merge would pay every merge")


async def test_integrate_reports_the_branch_it_was_given(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, {"a.py": "VALUE = 1\n", "b.py": "OTHER = 1\n"})
    first = await _agent_branch(repo, "agent-1", "VALUE = 2\n", "a.py")
    second = await _agent_branch(repo, "agent-2", "OTHER = 2\n", "b.py")
    queue = MergeQueue(repo, "main", integration="istari/test-integration")
    await queue.submit(first, _verdict(True))

    outcome = await queue.integrate(second, _verdict(True))

    assert outcome.branch == second and outcome.state == "merged"
    assert run_git(repo, "show", "istari/test-integration:a.py").strip() == "VALUE = 2"


async def test_integrate_reports_a_branch_the_drain_never_reached_as_queued(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = init_repo(tmp_path, {"a.py": "VALUE = 1\n", "b.py": "OTHER = 1\n"})
    first = await _agent_branch(repo, "agent-1", "VALUE = 2\n", "a.py")
    second = await _agent_branch(repo, "agent-2", "OTHER = 2\n", "b.py")
    from istari.swarm import merge as merge_mod

    real_git = merge_mod.git
    broken = True

    async def failing(*args: str, cwd: Path, check: bool = True) -> str:
        if broken and "merge" in args and "--abort" not in args:
            raise GitError(("merge",), 1,
                           "fatal: Unable to create '.git/index.lock': File exists.", "")
        return await real_git(*args, cwd=cwd, check=check)

    monkeypatch.setattr(merge_mod, "git", failing)
    # Persistent, because the drain that stopped has to be able to start again:
    # a queue that cuts a new branch for every drain is refused the second time.
    queue = MergeQueue(repo, "main", integration="istari/test-integration", persistent=True)
    await queue.submit(first, _verdict(True))

    outcome = await queue.integrate(second, _verdict(True))

    assert outcome.branch == second and outcome.state == "queued"
    assert outcome.detail == f"not attempted: the integration stopped at {first}"
    assert queue._queued == [], "the answer is final: a later drain must not merge it"

    broken = False
    assert await queue.drain() == []
    assert run_git(repo, "show", "istari/test-integration:b.py").strip() == "OTHER = 1"

    again = await queue.integrate(second, _verdict(True))
    assert again.state == "merged", "the branch is still there to offer again"
    assert run_git(repo, "show", "istari/test-integration:b.py").strip() == "OTHER = 2"


async def test_a_branch_whose_drain_broke_is_not_merged_by_a_later_drain(tmp_path: Path) -> None:
    """A caller told the integration failed must not find its change on the branch later."""
    import fcntl
    import os

    repo = init_repo(tmp_path)
    branch = await _agent_branch(repo, "agent-1", "VALUE = 2\n")
    queue = MergeQueue(repo, "main", integration="istari/test-integration", persistent=True,
                       lock_timeout=0.1)
    lock_path = repo / ".git" / "istari-merge.lock"
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        with pytest.raises(GitError, match="holding the lock"):
            await queue.integrate(branch, _verdict(True))
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    assert queue._queued == [], "the answer was the exception: nothing is left to merge"
    assert await queue.drain() == []
    assert "istari/test-integration" not in run_git(repo, "branch", "--list")


async def test_a_judge_that_breaks_records_the_merge_and_stops_the_queue(tmp_path: Path) -> None:
    """The merge is in and cannot be undone, so it is recorded rather than retried."""
    repo = init_repo(tmp_path, {"a.py": "VALUE = 1\n", "b.py": "OTHER = 1\n"})
    first = await _agent_branch(repo, "agent-1", "VALUE = 2\n", "a.py")
    second = await _agent_branch(repo, "agent-2", "OTHER = 2\n", "b.py")

    async def tests(path: Path) -> tuple[bool, str]:
        raise RuntimeError("the suite runner could not start\nand said so on two lines")

    queue = MergeQueue(repo, "main", integration="istari/test-integration", persistent=True,
                       run_tests=tests)

    one = await queue.integrate(first, _verdict(True))

    assert one.state == "failed"
    assert "could not be judged" in one.detail and "needs attention" in one.detail
    assert "the suite runner could not start and said so on two lines" in one.detail, (
        "the reason is one line of record-sized text")
    assert run_git(repo, "show", "istari/test-integration:a.py").strip() == "VALUE = 2", (
        "the merge is in; a retry would find it already contained, and no reset could take it out")

    with pytest.raises(GitError, match="merged but not judged"):
        await queue.integrate(second, _verdict(True))
    assert queue._queued == [], "the second branch is kept, not left for a drain that will refuse"
    assert run_git(repo, "show", "istari/test-integration:b.py").strip() == "OTHER = 1"

    assert (await queue.integrate(first, _verdict(True))).state == "failed", (
        "asking again is answered with what it earned, not with a second merge")
    assert run_git(repo, "rev-list", "--merges", "--count",
                   "istari/test-integration").strip() == "1"


async def test_a_merge_that_could_not_be_aborted_stops_a_persistent_queue(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A kept worktree left mid-merge would fail every later branch, or mislabel one."""
    repo = init_repo(tmp_path)
    first = await _agent_branch(repo, "agent-1", "VALUE = 2\n")
    second = await _agent_branch(repo, "agent-2", "VALUE = 3\n")
    third = await _agent_branch(repo, "agent-3", "OTHER = 2\n", "b.py")
    queue = MergeQueue(repo, "main", integration="istari/test-integration", persistent=True)

    async def refuse_abort(path: Path) -> bool:
        return False

    monkeypatch.setattr(queue, "_abort", refuse_abort)
    for branch in (first, second, third):
        await queue.submit(branch, _verdict(True))

    outcomes = await queue.drain()
    assert [outcome.state for outcome in outcomes] == ["merged", "failed"]
    assert "could not abort" in outcomes[1].detail

    with pytest.raises(GitError, match="left mid-merge"):
        await queue.drain()
    assert queue._queued == [third], "kept, for a queue that can take it"


async def test_a_drain_that_cannot_remove_its_worktree_still_reports_its_outcomes(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = init_repo(tmp_path)
    branch = await _agent_branch(repo, "agent-1", "VALUE = 2\n")
    from istari.swarm import merge as merge_mod

    real = merge_mod.worktree_admin

    async def failing(*args: str, cwd: Path, check: bool = True) -> str:
        if "remove" in args:
            raise GitError(args, 1, "another run is holding the lock at istari-worktrees.lock")
        return await real(*args, cwd=cwd, check=check)

    monkeypatch.setattr(merge_mod, "worktree_admin", failing)
    queue = MergeQueue(repo, "main", integration="istari/test-integration")
    await queue.submit(branch, _verdict(True))

    (outcome,) = await queue.drain()

    assert outcome.state == "merged", "a worktree that will not go is not a lost outcome"
    assert run_git(repo, "show", "istari/test-integration:a.py").strip() == "VALUE = 2"
    assert [path.name for path in (repo / ".worktrees").iterdir()][0].startswith("integration-"), (
        "the checkout is left behind for a person to remove, and the outcomes are kept")


async def test_finish_that_cannot_take_the_lock_leaves_the_worktree_for_a_later_finish(
        tmp_path: Path) -> None:
    import fcntl
    import os

    repo = init_repo(tmp_path)
    branch = await _agent_branch(repo, "agent-1", "VALUE = 2\n")
    queue = MergeQueue(repo, "main", integration="istari/test-integration", persistent=True,
                       lock_timeout=0.1)
    await queue.integrate(branch, _verdict(True))
    lock_path = repo / ".git" / "istari-merge.lock"
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        await queue.finish()
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    assert len(list((repo / ".worktrees").iterdir())) == 1, "still there to try again"

    await queue.finish()

    assert list((repo / ".worktrees").iterdir()) == []
    assert "istari/test-integration" in run_git(repo, "branch", "--list")


async def test_the_integration_worktree_lives_where_the_caller_says(tmp_path: Path) -> None:
    repo = init_repo(tmp_path)
    branch = await _agent_branch(repo, "agent-1", "VALUE = 2\n")
    elsewhere = tmp_path / "elsewhere"
    queue = MergeQueue(repo, "main", integration="istari/test-integration", base=elsewhere,
                       persistent=True)

    await queue.integrate(branch, _verdict(True))

    assert [path.name for path in elsewhere.iterdir()][0].startswith("integration-")
    assert list((repo / ".worktrees").iterdir()) == [], (
        "the queue put nothing in the directory it would have used by default")

    await queue.finish()
    assert list(elsewhere.iterdir()) == []

async def test_a_branch_merged_by_another_callers_drain_is_reported_to_its_own_caller(
        tmp_path: Path) -> None:
    """Two tasks finish together: one drain takes both branches, and both callers
    are told what became of theirs.
    """
    repo = init_repo(tmp_path, {"a.py": "VALUE = 1\n", "b.py": "OTHER = 1\n"})
    first = await _agent_branch(repo, "agent-1", "VALUE = 2\n", "a.py")
    second = await _agent_branch(repo, "agent-2", "OTHER = 2\n", "b.py")
    queue = MergeQueue(repo, "main", integration="istari/test-integration", persistent=True)
    await queue.submit(first, _verdict(True))
    await queue.submit(second, _verdict(True))

    one, two = await asyncio.gather(queue.integrate(first, _verdict(True)),
                                    queue.integrate(second, _verdict(True)))

    assert one.branch == first and one.state == "merged"
    assert two.branch == second and two.state == "merged", (
        "the second caller's drain found nothing left to do, because the first took its "
        "branch; a change that landed must not be reported as still queued")
    assert run_git(repo, "show", "istari/test-integration:a.py").strip() == "VALUE = 2"
    assert run_git(repo, "show", "istari/test-integration:b.py").strip() == "OTHER = 2"


async def test_a_branch_that_is_already_queued_is_not_queued_twice(tmp_path: Path) -> None:
    repo = init_repo(tmp_path)
    branch = await _agent_branch(repo, "agent-1", "VALUE = 2\n")
    queue = MergeQueue(repo, "main", integration="istari/test-integration", persistent=True)
    first = await queue.submit(branch, _verdict(True))

    again = await queue.submit(branch, _verdict(True))

    assert first.state == "queued" and again.state == "queued"
    assert again.detail == "queued behind 0"
    assert [outcome.branch for outcome in await queue.drain()] == [branch]


# ---------- worktree administration is one command at a time ----------


async def test_worktree_administration_is_serialised(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two adds in one repository never overlap: git's own worktree commands fail each other.

    A remove that finds a half-created entry and an add that cannot read a
    neighbour's commondir are both real: eight concurrent add/remove pairs failed
    seven times in a hundred and fifty rounds before the harness took a lock.
    """
    repo = init_repo(tmp_path)
    pool = WorktreePool(repo)
    # The package re-exports git() under this name, so the module itself has to
    # be asked for by import path.
    git_mod = importlib.import_module("istari.swarm.git")
    real_git = git_mod.git
    started = asyncio.Event()
    release = asyncio.Event()
    state = {"in_flight": 0, "overlap": False}

    async def slow(*args: str, cwd: Path, check: bool = True) -> str:
        if args[:2] != ("worktree", "add"):
            return await real_git(*args, cwd=cwd, check=check)
        state["in_flight"] += 1
        state["overlap"] = state["overlap"] or state["in_flight"] > 1
        started.set()
        await release.wait()
        state["in_flight"] -= 1
        return await real_git(*args, cwd=cwd, check=check)

    monkeypatch.setattr(git_mod, "git", slow)
    first = asyncio.create_task(pool.acquire("agent-1", "istari/agent-1"))
    await started.wait()
    second = asyncio.create_task(pool.acquire("agent-2", "istari/agent-2"))
    # Long enough for the second to have reached the lock, or to have gone past it.
    await asyncio.sleep(0.2)

    assert not state["overlap"], "the second add started while the first was still running"

    release.set()
    await asyncio.gather(first, second)
    assert sorted(path.name for path in (repo / ".worktrees").iterdir()) == ["agent-1", "agent-2"]


async def test_a_held_worktree_lock_fails_clearly(tmp_path: Path) -> None:
    import fcntl
    import os

    repo = init_repo(tmp_path)
    lock_path = repo / ".git" / "istari-worktrees.lock"
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        with pytest.raises(GitError, match="holding the lock"):
            await worktree_admin("worktree", "add", "-b", "istari/agent-1",
                                 str(repo / ".worktrees" / "agent-1"), "HEAD", cwd=repo,
                                 timeout=0.1)
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    assert "istari/agent-1" not in run_git(repo, "branch", "--list")
