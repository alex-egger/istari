"""A scripted builder run, and the worktree it is given to work in.

change_args is what the model reports it changed, report is the tool call that
carries it, and raising_model is the scripted model that makes the change and
reports it. acquire_worktree gives a test a worktree of a fresh repository.
"""

from __future__ import annotations

from pathlib import Path

from langchain_core.messages import AIMessage

from istari.swarm import WorktreePool
from tests.support.fake_chat import ScriptedChatModel, tool_call
from tests.support.gitfixture import init_repo


def change_args(paths: list[str] | None = None) -> dict:
    return {"summary": "Raised VALUE to 2.", "files_changed": paths or ["a.py"],
            "risks": ["none"], "confidence": 0.8}


def report(args: dict) -> dict:
    return tool_call("ChangeArtifact", args, "call_report")


def raising_model(*, read_first: bool = True) -> ScriptedChatModel:
    """A model that raises VALUE to 2 and reports it, with or without reading first."""
    script: list[AIMessage] = []
    if read_first:
        script.append(AIMessage(content="", tool_calls=[tool_call("read_file", {"path": "a.py"}, "c1")]))
    script += [
        AIMessage(content="", tool_calls=[tool_call(
            "edit_file", {"path": "a.py", "old": "VALUE = 1", "new": "VALUE = 2"}, "c2")]),
        AIMessage(content="", tool_calls=[report(change_args())]),
    ]
    return ScriptedChatModel(script=script)


async def acquire_worktree(tmp_path: Path) -> Path:
    repo = init_repo(tmp_path)
    worktree = await WorktreePool(repo).acquire("agent-1", "istari/agent-1")
    return worktree.path
