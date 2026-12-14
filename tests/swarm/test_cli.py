"""The swarm CLI reports a task with no run or verdict instead of raising KeyError."""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from typing import Any, cast

import pytest

from istari.agent.provider import ProviderConfig
from istari.harness import Harness, SwarmResult
from istari.swarm import Journal, Task, TaskResult
from istari.swarm import cli as swarm_cli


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
