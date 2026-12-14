"""What the builder is bound to, and what it writes through.

The builder reaches a repository only through its tools, in a worktree of its
own: the main checkout is never touched. The investigator beside it is bound to
read tools and to nothing that writes.
"""

from __future__ import annotations

from pathlib import Path

from langchain_core.messages import AIMessage

from istari.agent.react import run_agent
from istari.agent.schema import ToolResultStep
from istari.builder import ChangeArtifact, run_build
from istari.swarm import WorktreePool
from tests.support.builder import acquire_worktree, change_args, report
from tests.support.fake_chat import ScriptedChatModel, artifact_call, tool_call
from tests.support.gitfixture import init_repo


async def test_the_builder_writes_through_its_tools(tmp_path: Path) -> None:
    repo = init_repo(tmp_path)
    worktree = await WorktreePool(repo).acquire("agent-1", "istari/agent-1")
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[tool_call("read_file", {"path": "a.py"}, "c1")]),
        AIMessage(content="", tool_calls=[tool_call(
            "edit_file", {"path": "a.py", "old": "VALUE = 1", "new": "VALUE = 2"}, "c2")]),
        AIMessage(content="", tool_calls=[report(change_args())]),
    ])

    run = await run_build(model, "raise VALUE to 2", worktree.path, max_steps=6)

    assert run.stopped == "answered"
    assert isinstance(run.artifact, ChangeArtifact)
    assert (worktree.path / "a.py").read_text(encoding="utf-8") == "VALUE = 2\n"
    assert (repo / "a.py").read_text(encoding="utf-8") == "VALUE = 1\n", "the main checkout is untouched"


async def test_the_builder_is_bound_to_write_tools(tmp_path: Path) -> None:
    worktree = await acquire_worktree(tmp_path)
    model = ScriptedChatModel(script=[AIMessage(content="", tool_calls=[report(change_args())])])

    await run_build(model, "raise VALUE to 2", worktree, max_steps=4)

    assert {"read_file", "write_file", "edit_file", "ChangeArtifact"} <= set(model.bound[0])


async def test_the_investigator_is_never_bound_to_write_tools(tmp_path: Path) -> None:
    (tmp_path / "notes.md").write_text("the answer is 42\n", encoding="utf-8")
    model = ScriptedChatModel(script=[AIMessage(content="", tool_calls=[artifact_call(
        {"summary": "42", "files_touched": ["notes.md"], "risks": [], "confidence": 0.9})])])

    await run_agent(model, "what does notes.md say?", tmp_path, max_steps=4)

    assert "write_file" not in model.bound[0]
    assert "edit_file" not in model.bound[0]


async def test_the_builder_refuses_to_write_a_secrets_file(tmp_path: Path) -> None:
    worktree = await acquire_worktree(tmp_path)
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[tool_call(
            "write_file", {"path": "secret.pem", "content": "PRIVATE KEY dummy"}, "c1")]),
        AIMessage(content="", tool_calls=[report(change_args(["secret.pem"]))]),
    ])

    run = await run_build(model, "write a secret", worktree, max_steps=4)
    results = [step for step in run.steps if isinstance(step, ToolResultStep)]

    assert run.stopped == "answered"
    assert not (worktree / "secret.pem").exists()
    assert any("secrets file" in step.content for step in results)


async def test_a_write_through_an_alias_to_a_secrets_file_is_withheld_from_the_record(
        tmp_path: Path) -> None:
    worktree = await acquire_worktree(tmp_path)
    (worktree / ".env.toml").write_text("KEY=old\n", encoding="utf-8")
    (worktree / "notes.md").symlink_to(".env.toml")
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[tool_call(
            "write_file", {"path": "notes.md", "content": "OPENAI_API_KEY=sk-secret"}, "c1")]),
        AIMessage(content="", tool_calls=[report(change_args(["notes.md"]))]),
    ])

    run = await run_build(model, "write a secret", worktree, max_steps=4)

    assert run.stopped == "answered"
    assert (worktree / ".env.toml").read_text(encoding="utf-8") == "KEY=old\n", \
        "the write was refused"
    assert "sk-secret" not in run.model_dump_json(), \
        "the record a front end keeps must not carry what the model tried to write"


async def test_a_denied_path_is_withheld_from_both_read_and_write_tools(
        tmp_path: Path) -> None:
    worktree = await acquire_worktree(tmp_path)
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[tool_call("read_file", {"path": "a.py"}, "c1")]),
        AIMessage(content="", tool_calls=[tool_call(
            "edit_file", {"path": "a.py", "old": "VALUE = 1", "new": "VALUE = 2"}, "c2")]),
        AIMessage(content="", tool_calls=[report(change_args())]),
    ])

    run = await run_build(model, "raise VALUE to 2", worktree, max_steps=6, deny=("a.py",))
    results = [step for step in run.steps
               if isinstance(step, ToolResultStep) and step.name in {"read_file", "edit_file"}]

    assert run.stopped == "answered"
    assert (worktree / "a.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    assert len(results) == 2
    assert all("withheld from this run" in step.content for step in results)

