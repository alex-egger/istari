"""The builder: it writes through its tools, and the verdict checks its account.

The model is scripted; the loop, the tools, git and the validator are the real
ones, so a test that passes here means the harness works - not that a model can
be trusted to describe what it did.
"""

from __future__ import annotations

from pathlib import Path

from fake_chat import ScriptedChatModel, artifact_call, tool_call
from gitfixture import init_repo
from langchain_core.messages import AIMessage

from istari.agent.react import run_agent
from istari.builder import ChangeArtifact, run_build, validate_change
from istari.swarm import WorktreePool


def _change_args(paths: list[str] | None = None) -> dict:
    return {"summary": "Raised VALUE to 2.", "files_changed": paths or ["a.py"],
            "risks": ["none"], "confidence": 0.8}


def _report(args: dict) -> dict:
    return tool_call("ChangeArtifact", args, "call_report")


async def _worktree(tmp_path: Path) -> Path:
    repo = init_repo(tmp_path)
    worktree = await WorktreePool(repo).acquire("agent-1", "istari/agent-1")
    return worktree.path


async def test_the_builder_writes_through_its_tools(tmp_path: Path) -> None:
    repo = init_repo(tmp_path)
    worktree = await WorktreePool(repo).acquire("agent-1", "istari/agent-1")
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[tool_call("read_file", {"path": "a.py"}, "c1")]),
        AIMessage(content="", tool_calls=[tool_call(
            "edit_file", {"path": "a.py", "old": "VALUE = 1", "new": "VALUE = 2"}, "c2")]),
        AIMessage(content="", tool_calls=[_report(_change_args())]),
    ])

    run = await run_build(model, "raise VALUE to 2", worktree.path, max_steps=6)

    assert run.stopped == "answered"
    assert isinstance(run.artifact, ChangeArtifact)
    assert (worktree.path / "a.py").read_text(encoding="utf-8") == "VALUE = 2\n"
    assert (repo / "a.py").read_text(encoding="utf-8") == "VALUE = 1\n", "the main checkout is untouched"


async def test_the_builder_is_bound_to_write_tools(tmp_path: Path) -> None:
    worktree = await _worktree(tmp_path)
    model = ScriptedChatModel(script=[AIMessage(content="", tool_calls=[_report(_change_args())])])

    await run_build(model, "raise VALUE to 2", worktree, max_steps=4)

    assert {"read_file", "write_file", "edit_file", "ChangeArtifact"} <= set(model.bound[0])


async def test_the_investigator_is_never_bound_to_write_tools(tmp_path: Path) -> None:
    (tmp_path / "notes.md").write_text("the answer is 42\n", encoding="utf-8")
    model = ScriptedChatModel(script=[AIMessage(content="", tool_calls=[artifact_call(
        {"summary": "42", "files_touched": ["notes.md"], "risks": [], "confidence": 0.9})])])

    await run_agent(model, "what does notes.md say?", tmp_path, max_steps=4)

    assert "write_file" not in model.bound[0]
    assert "edit_file" not in model.bound[0]


# ---------- the validator compares the account with the diff ----------


async def test_a_change_that_matches_its_account_passes(tmp_path: Path) -> None:
    worktree = await _worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")
    artifact = ChangeArtifact(summary="raised VALUE", files_changed=["a.py"], risks=[],
                              confidence=0.9)

    verdict = await validate_change(artifact, worktree)

    assert verdict.passed
    assert {"diff_nonempty", "account_matches_diff"} <= {f.name for f in verdict.findings}


async def test_a_report_that_overstates_the_diff_fails(tmp_path: Path) -> None:
    worktree = await _worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")
    artifact = ChangeArtifact(summary="raised VALUE", files_changed=["a.py", "b.py"], risks=[],
                              confidence=0.9)

    verdict = await validate_change(artifact, worktree)

    assert not verdict.passed
    failed = next(f for f in verdict.findings if f.name == "account_matches_diff")
    assert "reported but not changed" in failed.detail and "b.py" in failed.detail


async def test_a_report_that_understates_the_diff_fails(tmp_path: Path) -> None:
    worktree = await _worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")
    (worktree / "b.py").write_text("NEW = 1\n", encoding="utf-8")
    artifact = ChangeArtifact(summary="raised VALUE", files_changed=["a.py"], risks=[],
                              confidence=0.9)

    verdict = await validate_change(artifact, worktree)

    assert not verdict.passed
    failed = next(f for f in verdict.findings if f.name == "account_matches_diff")
    assert "changed but not reported" in failed.detail and "b.py" in failed.detail


async def test_a_worktree_identical_to_head_fails(tmp_path: Path) -> None:
    worktree = await _worktree(tmp_path)
    artifact = ChangeArtifact(summary="changed nothing", files_changed=[], risks=[],
                              confidence=0.9)

    verdict = await validate_change(artifact, worktree)

    assert not verdict.passed
    assert [f.name for f in verdict.findings if not f.passed] == ["diff_nonempty"]


async def test_paths_are_compared_after_normalising(tmp_path: Path) -> None:
    worktree = await _worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")
    artifact = ChangeArtifact(summary="raised VALUE", files_changed=["./a.py"], risks=[],
                              confidence=0.9)

    assert (await validate_change(artifact, worktree)).passed


async def test_the_verdict_judges_the_snapshot_it_is_given(tmp_path: Path) -> None:
    worktree = await _worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")
    artifact = ChangeArtifact(summary="raised VALUE", files_changed=["a.py"], risks=[],
                              confidence=0.9)

    assert (await validate_change(artifact, worktree, changed=["a.py"])).passed
    stale = await validate_change(artifact, worktree, changed=[])
    assert [f.name for f in stale.findings if not f.passed] == [
        "diff_nonempty", "account_matches_diff"]


async def test_a_test_command_that_does_not_exist_is_a_finding(tmp_path: Path) -> None:
    worktree = await _worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")
    artifact = ChangeArtifact(summary="raised VALUE", files_changed=["a.py"], risks=[],
                              confidence=0.9)

    verdict = await validate_change(artifact, worktree, test_cmd=["definitely-not-a-command"])

    assert not verdict.passed
    assert "could not run" in next(f for f in verdict.findings if f.name == "tests_pass").detail


async def test_a_missing_artifact_fails_before_anything_else(tmp_path: Path) -> None:
    verdict = await validate_change(None, await _worktree(tmp_path))

    assert not verdict.passed
    assert verdict.findings[0].name == "produced"


# ---------- the harness runs the tests, and the model does not ----------


async def test_a_passing_test_command_is_recorded(tmp_path: Path) -> None:
    worktree = await _worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")
    artifact = ChangeArtifact(summary="raised VALUE", files_changed=["a.py"], risks=[],
                              confidence=0.9)

    verdict = await validate_change(artifact, worktree,
                                    test_cmd=["python3", "-c", "print('ok')"])

    assert verdict.passed
    assert any(f.name == "tests_pass" and f.passed for f in verdict.findings)


async def test_a_failing_test_command_fails_the_verdict(tmp_path: Path) -> None:
    worktree = await _worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")
    artifact = ChangeArtifact(summary="raised VALUE", files_changed=["a.py"], risks=[],
                              confidence=0.9)

    verdict = await validate_change(artifact, worktree,
                                    test_cmd=["python3", "-c", "raise SystemExit(1)"])

    assert not verdict.passed
    assert [f.name for f in verdict.findings if not f.passed] == ["tests_pass"]


async def test_a_test_command_that_hangs_is_killed(tmp_path: Path) -> None:
    worktree = await _worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")
    artifact = ChangeArtifact(summary="raised VALUE", files_changed=["a.py"], risks=[],
                              confidence=0.9)

    verdict = await validate_change(
        artifact, worktree,
        test_cmd=["python3", "-c", "import time; time.sleep(30)"], timeout=0.5)

    assert not verdict.passed
    failed = next(f for f in verdict.findings if f.name == "tests_pass")
    assert "timed out" in failed.detail


async def test_the_test_command_runs_in_the_worktree(tmp_path: Path) -> None:
    worktree = await _worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")
    artifact = ChangeArtifact(summary="raised VALUE", files_changed=["a.py"], risks=[],
                              confidence=0.9)

    verdict = await validate_change(
        artifact, worktree,
        test_cmd=["python3", "-c", "import pathlib, sys; sys.exit(pathlib.Path('a.py').read_text().strip() != 'VALUE = 2')"])

    assert verdict.passed, next(f for f in verdict.findings if not f.passed).detail
