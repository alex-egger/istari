"""Worktrees: an agent gets its own checkout, and nobody shares one."""

from __future__ import annotations

from pathlib import Path

import pytest

from istari.swarm import GitError, WorktreePool, ref_exists
from tests.support.gitfixture import init_repo, run_git


async def test_acquire_gives_the_agent_its_own_checkout(tmp_path: Path) -> None:
    repo = init_repo(tmp_path)
    pool = WorktreePool(repo)

    worktree = await pool.acquire("agent-1", "istari/agent-1")

    assert (worktree.path / "a.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    assert (worktree.path / ".git").is_file(), "a worktree's .git is a file, not a directory"
    assert await ref_exists(repo, "refs/heads/istari/agent-1")
    assert (repo / "a.py").read_text(encoding="utf-8") == "VALUE = 1\n", "the main checkout is untouched"


async def test_acquire_cuts_the_branch_from_the_base_it_is_given(tmp_path: Path) -> None:
    repo = init_repo(tmp_path)
    run_git(repo, "checkout", "-q", "-b", "feature")
    (repo / "a.py").write_text("VALUE = 99\n", encoding="utf-8")
    run_git(repo, "commit", "-qam", "feature work")
    pool = WorktreePool(repo)

    from_main = await pool.acquire("agent-1", "istari/from-main", base_ref="main")
    from_feature = await pool.acquire("agent-2", "istari/from-feature", base_ref="feature")

    assert (from_main.path / "a.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    assert (from_feature.path / "a.py").read_text(encoding="utf-8") == "VALUE = 99\n"


async def test_an_edit_in_the_worktree_does_not_reach_the_main_checkout(tmp_path: Path) -> None:
    repo = init_repo(tmp_path)
    worktree = await (WorktreePool(repo)).acquire("agent-1", "istari/agent-1")

    (worktree.path / "a.py").write_text("VALUE = 2\n", encoding="utf-8")

    assert (repo / "a.py").read_text(encoding="utf-8") == "VALUE = 1\n"


async def test_acquire_refuses_a_branch_that_already_exists(tmp_path: Path) -> None:
    repo = init_repo(tmp_path)
    pool = WorktreePool(repo)
    await pool.acquire("agent-1", "istari/agent-1")

    with pytest.raises(ValueError, match="already exists"):
        await pool.acquire("agent-2", "istari/agent-1")


async def test_acquire_refuses_a_path_that_is_already_there(tmp_path: Path) -> None:
    repo = init_repo(tmp_path)
    pool = WorktreePool(repo)
    (repo / ".worktrees" / "agent-2").mkdir(parents=True)

    with pytest.raises(ValueError, match="already exists"):
        await pool.acquire("agent-2", "istari/agent-2")


async def test_an_agent_name_must_be_one_directory(tmp_path: Path) -> None:
    pool = WorktreePool(init_repo(tmp_path))

    for bad in ("", ".", "..", "a/b"):
        with pytest.raises(ValueError, match="single directory name"):
            await pool.acquire(bad, "istari/whatever")


async def test_release_removes_the_worktree_and_keeps_the_branch(tmp_path: Path) -> None:
    repo = init_repo(tmp_path)
    pool = WorktreePool(repo)
    worktree = await pool.acquire("agent-1", "istari/agent-1")

    await pool.release(worktree)

    assert not worktree.path.exists()
    assert await ref_exists(repo, "refs/heads/istari/agent-1"), "the branch is the record"
    assert "agent-1" not in run_git(repo, "worktree", "list")


async def test_release_refuses_to_discard_uncommitted_work(tmp_path: Path) -> None:
    repo = init_repo(tmp_path)
    pool = WorktreePool(repo)
    worktree = await pool.acquire("agent-1", "istari/agent-1")
    (worktree.path / "a.py").write_text("VALUE = 2\n", encoding="utf-8")

    with pytest.raises(GitError, match="force"):
        await pool.release(worktree)

    await pool.release(worktree, force=True)
    assert not worktree.path.exists()
