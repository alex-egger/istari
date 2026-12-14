"""What the git wrapper hands to the world outside it: environment, stdin, time.

The commands themselves are exercised against real repositories in the builder,
merge and worktree tests. What is pinned here is the contract a fake run can
see: a git process gets a scrubbed environment, no terminal to prompt on, and a
deadline.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from istari.childenv import INHERITED, child_env
from istari.swarm import GitTimeout, git
from istari.swarm.git import GIT_TIMEOUT_S


def test_a_child_sees_the_inherited_list_and_nothing_else(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-must-not-reach-a-child")
    monkeypatch.setenv("DB_PASS", "hunter2")
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.setenv("HOME", "/home/operator")

    env = child_env(extra={"GIT_TERMINAL_PROMPT": "0"})

    assert env["PATH"] == "/usr/bin" and env["HOME"] == "/home/operator"
    assert env["GIT_TERMINAL_PROMPT"] == "0"
    assert "OPENAI_API_KEY" not in env and "DB_PASS" not in env
    assert set(env) <= INHERITED | {"GIT_TERMINAL_PROMPT"}


async def test_git_runs_scrubbed_unattended_and_bounded(tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-must-not-reach-git")
    seen: dict[str, object] = {}

    def fake_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        seen.update(argv=argv, **kwargs)
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    assert await git("rev-parse", "HEAD", cwd=tmp_path) == ""
    env = seen["env"]
    assert isinstance(env, dict)
    assert env["GIT_TERMINAL_PROMPT"] == "0", "git must never stop to ask for a credential"
    assert "OPENAI_API_KEY" not in env
    assert seen["stdin"] is subprocess.DEVNULL
    assert seen["timeout"] == GIT_TIMEOUT_S


async def test_a_git_command_that_does_not_finish_is_cut_off(tmp_path: Path,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    def hang(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(argv, GIT_TIMEOUT_S)

    monkeypatch.setattr(subprocess, "run", hang)

    with pytest.raises(GitTimeout, match="timed out after 120s"):
        await git("merge", "branch", cwd=tmp_path)
