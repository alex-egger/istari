"""The builder: it writes through its tools, and the verdict checks its account.

The model is scripted; the loop, the tools, git and the validator are the real
ones, so a test that passes here means the harness works - not that a model can
be trusted to describe what it did.
"""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
from fake_chat import ScriptedChatModel, artifact_call, tool_call
from gitfixture import init_repo, run_git
from langchain_core.messages import AIMessage

from istari.agent.react import run_agent
from istari.agent.schema import ToolResultStep
from istari.agent.validate import Finding, Verdict
from istari.builder import ChangeArtifact, run_build, validate_change
from istari.builder import cli as build_cli
from istari.builder.record import BuildRecord
from istari.builder.schema import BuildRun
from istari.builder.validate import run_command, snapshot_finding
from istari.results import read_records, results_path
from istari.swarm import GitError, MergeOutcome, MergeQueue, WorktreePool, commit_paths
from istari.swarm.git import index_snapshot


def _change_args(paths: list[str] | None = None) -> dict:
    return {"summary": "Raised VALUE to 2.", "files_changed": paths or ["a.py"],
            "risks": ["none"], "confidence": 0.8}


def _report(args: dict) -> dict:
    return tool_call("ChangeArtifact", args, "call_report")


def _artifact(paths: list[str] | None = None) -> ChangeArtifact:
    return ChangeArtifact(summary="raised VALUE", files_changed=paths if paths is not None else ["a.py"],
                          risks=[], confidence=0.9)


def _read(*paths: str) -> ToolResultStep:
    """A successful read of each path, as the loop journals it."""
    return ToolResultStep(name="read_file", content='{"ok":true}', paths=list(paths))


def _raising_model(*, read_first: bool = True) -> ScriptedChatModel:
    """A model that raises VALUE to 2 and reports it, with or without reading first."""
    script: list[AIMessage] = []
    if read_first:
        script.append(AIMessage(content="", tool_calls=[tool_call("read_file", {"path": "a.py"}, "c1")]))
    script += [
        AIMessage(content="", tool_calls=[tool_call(
            "edit_file", {"path": "a.py", "old": "VALUE = 1", "new": "VALUE = 2"}, "c2")]),
        AIMessage(content="", tool_calls=[_report(_change_args())]),
    ]
    return ScriptedChatModel(script=script)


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


async def test_the_builder_refuses_to_write_a_secrets_file(tmp_path: Path) -> None:
    worktree = await _worktree(tmp_path)
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[tool_call(
            "write_file", {"path": "secret.pem", "content": "PRIVATE KEY dummy"}, "c1")]),
        AIMessage(content="", tool_calls=[_report(_change_args(["secret.pem"]))]),
    ])

    run = await run_build(model, "write a secret", worktree, max_steps=4)
    results = [step for step in run.steps if isinstance(step, ToolResultStep)]

    assert run.stopped == "answered"
    assert not (worktree / "secret.pem").exists()
    assert any("secrets file" in step.content for step in results)


async def test_a_write_through_an_alias_to_a_secrets_file_is_withheld_from_the_record(
        tmp_path: Path) -> None:
    worktree = await _worktree(tmp_path)
    (worktree / ".env.toml").write_text("KEY=old\n", encoding="utf-8")
    (worktree / "notes.md").symlink_to(".env.toml")
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[tool_call(
            "write_file", {"path": "notes.md", "content": "OPENAI_API_KEY=sk-secret"}, "c1")]),
        AIMessage(content="", tool_calls=[_report(_change_args(["notes.md"]))]),
    ])

    run = await run_build(model, "write a secret", worktree, max_steps=4)

    assert run.stopped == "answered"
    assert (worktree / ".env.toml").read_text(encoding="utf-8") == "KEY=old\n", \
        "the write was refused"
    assert "sk-secret" not in run.model_dump_json(), \
        "the record a front end keeps must not carry what the model tried to write"


async def test_a_denied_path_is_withheld_from_both_read_and_write_tools(
        tmp_path: Path) -> None:
    worktree = await _worktree(tmp_path)
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[tool_call("read_file", {"path": "a.py"}, "c1")]),
        AIMessage(content="", tool_calls=[tool_call(
            "edit_file", {"path": "a.py", "old": "VALUE = 1", "new": "VALUE = 2"}, "c2")]),
        AIMessage(content="", tool_calls=[_report(_change_args())]),
    ])

    run = await run_build(model, "raise VALUE to 2", worktree, max_steps=6, deny=("a.py",))
    results = [step for step in run.steps
               if isinstance(step, ToolResultStep) and step.name in {"read_file", "edit_file"}]

    assert run.stopped == "answered"
    assert (worktree / "a.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    assert len(results) == 2
    assert all("withheld from this run" in step.content for step in results)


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

    verdict = await validate_change(_artifact(), worktree, steps=[_read("a.py")])

    assert verdict.passed
    assert {"diff_nonempty", "account_matches_diff"} <= {f.name for f in verdict.findings}


async def test_a_report_that_overstates_the_diff_fails(tmp_path: Path) -> None:
    worktree = await _worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")
    artifact = ChangeArtifact(summary="raised VALUE", files_changed=["a.py", "b.py"], risks=[],
                              confidence=0.9)

    verdict = await validate_change(artifact, worktree, steps=[_read("a.py")])

    assert not verdict.passed
    failed = next(f for f in verdict.findings if f.name == "account_matches_diff")
    assert "reported but not changed" in failed.detail and "b.py" in failed.detail


async def test_a_report_that_understates_the_diff_fails(tmp_path: Path) -> None:
    worktree = await _worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")
    (worktree / "b.py").write_text("NEW = 1\n", encoding="utf-8")
    artifact = ChangeArtifact(summary="raised VALUE", files_changed=["a.py"], risks=[],
                              confidence=0.9)

    verdict = await validate_change(artifact, worktree, steps=[_read("a.py")])

    assert not verdict.passed
    failed = next(f for f in verdict.findings if f.name == "account_matches_diff")
    assert "changed but not reported" in failed.detail and "b.py" in failed.detail


async def test_a_worktree_identical_to_head_fails(tmp_path: Path) -> None:
    worktree = await _worktree(tmp_path)
    artifact = ChangeArtifact(summary="changed nothing", files_changed=[], risks=[],
                              confidence=0.9)

    verdict = await validate_change(artifact, worktree, steps=[])

    assert not verdict.passed
    assert [f.name for f in verdict.findings if not f.passed] == ["diff_nonempty"]


async def test_paths_are_compared_after_normalising(tmp_path: Path) -> None:
    worktree = await _worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")
    artifact = ChangeArtifact(summary="raised VALUE", files_changed=["./a.py"], risks=[],
                              confidence=0.9)

    assert (await validate_change(artifact, worktree, steps=[_read("a.py")])).passed


async def test_the_verdict_judges_the_snapshot_it_is_given(tmp_path: Path) -> None:
    worktree = await _worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")

    assert (await validate_change(_artifact(), worktree, steps=[_read("a.py")],
                                  changed=["a.py"])).passed
    stale = await validate_change(_artifact(), worktree, steps=[_read("a.py")], changed=[])
    assert [f.name for f in stale.findings if not f.passed] == [
        "diff_nonempty", "account_matches_diff"]


async def test_a_test_command_that_does_not_exist_is_a_finding(tmp_path: Path) -> None:
    worktree = await _worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")

    verdict = await validate_change(_artifact(), worktree, steps=[_read("a.py")],
                                    test_cmd=["definitely-not-a-command"])

    assert not verdict.passed
    assert "could not run" in next(f for f in verdict.findings if f.name == "tests_pass").detail


async def test_a_missing_artifact_fails_before_anything_else(tmp_path: Path) -> None:
    verdict = await validate_change(None, await _worktree(tmp_path), steps=[])

    assert not verdict.passed
    assert verdict.findings[0].name == "produced"


# ---------- a change is grounded in what the run opened ----------


async def test_a_file_changed_without_being_opened_fails(tmp_path: Path) -> None:
    worktree = await _worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")

    verdict = await validate_change(_artifact(), worktree, steps=[])

    assert verdict.failed_names == ("changed_were_read",)
    assert "a.py" in next(f for f in verdict.findings if f.name == "changed_were_read").detail


async def test_a_listing_or_a_search_match_is_not_a_read(tmp_path: Path) -> None:
    worktree = await _worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")
    seen = [ToolResultStep(name="list_dir", content='{"ok":true}', paths=["."]),
            ToolResultStep(name="search", content='{"ok":true}', paths=["a.py"])]

    verdict = await validate_change(_artifact(), worktree, steps=seen)

    assert verdict.failed_names == ("changed_were_read",), "a name and a line are not the file"


async def test_a_new_file_has_nothing_to_have_been_read(tmp_path: Path) -> None:
    worktree = await _worktree(tmp_path)
    (worktree / "b.py").write_text("NEW = 1\n", encoding="utf-8")

    verdict = await validate_change(_artifact(["b.py"]), worktree, steps=[])

    assert verdict.passed, verdict.failed_names
    assert next(f for f in verdict.findings if f.name == "changed_were_read").detail == (
        "every changed path is new")


async def test_a_run_that_reads_first_grounds_its_change(tmp_path: Path) -> None:
    worktree = await _worktree(tmp_path)
    run = await run_build(_raising_model(), "raise VALUE to 2", worktree, max_steps=6)

    verdict = await validate_change(run.artifact, worktree, steps=run.steps)

    assert verdict.passed, verdict.failed_names


async def test_a_run_that_writes_without_reading_fails_the_verdict(tmp_path: Path) -> None:
    worktree = await _worktree(tmp_path)
    run = await run_build(_raising_model(read_first=False), "raise VALUE to 2", worktree, max_steps=6)

    verdict = await validate_change(run.artifact, worktree, steps=run.steps)

    assert verdict.failed_names == ("changed_were_read",)


# ---------- the harness runs the tests, and the model does not ----------


async def test_a_passing_test_command_is_recorded(tmp_path: Path) -> None:
    worktree = await _worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")

    verdict = await validate_change(_artifact(), worktree, steps=[_read("a.py")],
                                    test_cmd=["python3", "-c", "print('ok')"])

    assert verdict.passed
    assert [f.name for f in verdict.findings][-2:] == ["changed_were_read", "tests_pass"]


async def test_a_failing_test_command_fails_the_verdict(tmp_path: Path) -> None:
    worktree = await _worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")

    verdict = await validate_change(_artifact(), worktree, steps=[_read("a.py")],
                                    test_cmd=["python3", "-c", "raise SystemExit(1)"])

    assert not verdict.passed
    assert [f.name for f in verdict.findings if not f.passed] == ["tests_pass"]


async def test_a_test_command_that_hangs_is_killed(tmp_path: Path) -> None:
    worktree = await _worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")

    verdict = await validate_change(
        _artifact(), worktree, steps=[_read("a.py")],
        test_cmd=["python3", "-c", "import time; time.sleep(30)"], timeout=0.5)

    assert not verdict.passed
    failed = next(f for f in verdict.findings if f.name == "tests_pass")
    assert "timed out" in failed.detail


async def test_the_test_command_runs_in_the_worktree(tmp_path: Path) -> None:
    worktree = await _worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")

    verdict = await validate_change(
        _artifact(), worktree, steps=[_read("a.py")],
        test_cmd=["python3", "-c", "import pathlib, sys; sys.exit(pathlib.Path('a.py').read_text().strip() != 'VALUE = 2')"])

    assert verdict.passed, next(f for f in verdict.findings if not f.passed).detail


async def test_the_test_command_does_not_inherit_credentials(tmp_path: Path,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-must-not-reach-the-tests")

    passed, tail = await run_command(
        [sys.executable, "-c",
         "import os; print(os.environ.get('OPENAI_API_KEY', 'absent'), bool(os.environ.get('PATH')))"],
        tmp_path)

    assert passed and tail == "absent True", "the repository's own code is not shown the keys"


# ---------- what the commit will take, either side of the tests ----------


async def test_the_snapshot_holds_when_the_tests_changed_nothing(tmp_path: Path) -> None:
    worktree = await _worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")
    before = await index_snapshot(worktree, ["a.py"])

    finding = snapshot_finding(before, await index_snapshot(worktree, ["a.py"]))

    assert finding.passed and finding.name == "tests_left_changes"


async def test_a_path_the_tests_rewrote_fails_the_snapshot(tmp_path: Path) -> None:
    worktree = await _worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")
    before = await index_snapshot(worktree, ["a.py"])
    (worktree / "a.py").write_text("VALUE = 9\n", encoding="utf-8")

    finding = snapshot_finding(before, await index_snapshot(worktree, ["a.py"]))

    assert not finding.passed and "a.py" in finding.detail


async def test_a_path_the_tests_removed_fails_the_snapshot(tmp_path: Path) -> None:
    worktree = await _worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")
    before = await index_snapshot(worktree, ["a.py"])
    (worktree / "a.py").unlink()

    finding = snapshot_finding(before, await index_snapshot(worktree, ["a.py"]))

    assert not finding.passed and "a.py" in finding.detail


async def test_scratch_the_tests_left_behind_is_not_in_the_snapshot(tmp_path: Path) -> None:
    worktree = await _worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")
    before = await index_snapshot(worktree, ["a.py"])
    (worktree / "b.py").write_text("NEW = 1\n", encoding="utf-8")

    finding = snapshot_finding(before, await index_snapshot(worktree, ["a.py"]))

    assert finding.passed, "the commit takes the paths it was given, and nothing else"


# ---------- the command: target, commit, integration, exit code, record ----------


async def _build(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, repo: Path, *extra: str,
                 model: Callable[..., Any] | None = None) -> int:
    """istari build in repo, against a scripted model and a results directory of its own."""
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(build_cli, "build_model", model or (lambda *args, **kwargs: _raising_model()))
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
        return _raising_model()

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
        return _raising_model()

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
