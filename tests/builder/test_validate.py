"""The verdict: the builder's account of its change, checked against the diff.

What is pinned is that the report and the diff agree in both directions, that a
changed file was opened rather than listed or searched for, that the test
command runs in the worktree without the repository's credentials and is killed
when it hangs, and that the commit takes the paths it was given and nothing the
tests left behind.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from istari.agent.schema import ToolResultStep
from istari.builder import ChangeArtifact, run_build, validate_change
from istari.builder.validate import run_command, snapshot_finding
from istari.swarm.git import index_snapshot
from tests.support.builder import acquire_worktree, raising_model


def _artifact(paths: list[str] | None = None) -> ChangeArtifact:
    return ChangeArtifact(summary="raised VALUE", files_changed=paths if paths is not None else ["a.py"],
                          risks=[], confidence=0.9)


def _read(*paths: str) -> ToolResultStep:
    """A successful read of each path, as the loop journals it."""
    return ToolResultStep(name="read_file", content='{"ok":true}', paths=list(paths))


# ---------- the validator compares the account with the diff ----------

async def test_a_change_that_matches_its_account_passes(tmp_path: Path) -> None:
    worktree = await acquire_worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")

    verdict = await validate_change(_artifact(), worktree, steps=[_read("a.py")])

    assert verdict.passed
    assert {"diff_nonempty", "account_matches_diff"} <= {f.name for f in verdict.findings}


async def test_a_report_that_overstates_the_diff_fails(tmp_path: Path) -> None:
    worktree = await acquire_worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")
    artifact = ChangeArtifact(summary="raised VALUE", files_changed=["a.py", "b.py"], risks=[],
                              confidence=0.9)

    verdict = await validate_change(artifact, worktree, steps=[_read("a.py")])

    assert not verdict.passed
    failed = next(f for f in verdict.findings if f.name == "account_matches_diff")
    assert "reported but not changed" in failed.detail and "b.py" in failed.detail


async def test_a_report_that_understates_the_diff_fails(tmp_path: Path) -> None:
    worktree = await acquire_worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")
    (worktree / "b.py").write_text("NEW = 1\n", encoding="utf-8")
    artifact = ChangeArtifact(summary="raised VALUE", files_changed=["a.py"], risks=[],
                              confidence=0.9)

    verdict = await validate_change(artifact, worktree, steps=[_read("a.py")])

    assert not verdict.passed
    failed = next(f for f in verdict.findings if f.name == "account_matches_diff")
    assert "changed but not reported" in failed.detail and "b.py" in failed.detail


async def test_a_worktree_identical_to_head_fails(tmp_path: Path) -> None:
    worktree = await acquire_worktree(tmp_path)
    artifact = ChangeArtifact(summary="changed nothing", files_changed=[], risks=[],
                              confidence=0.9)

    verdict = await validate_change(artifact, worktree, steps=[])

    assert not verdict.passed
    assert [f.name for f in verdict.findings if not f.passed] == ["diff_nonempty"]


async def test_paths_are_compared_after_normalising(tmp_path: Path) -> None:
    worktree = await acquire_worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")
    artifact = ChangeArtifact(summary="raised VALUE", files_changed=["./a.py"], risks=[],
                              confidence=0.9)

    assert (await validate_change(artifact, worktree, steps=[_read("a.py")])).passed


async def test_the_verdict_judges_the_snapshot_it_is_given(tmp_path: Path) -> None:
    worktree = await acquire_worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")

    assert (await validate_change(_artifact(), worktree, steps=[_read("a.py")],
                                  changed=["a.py"])).passed
    stale = await validate_change(_artifact(), worktree, steps=[_read("a.py")], changed=[])
    assert [f.name for f in stale.findings if not f.passed] == [
        "diff_nonempty", "account_matches_diff"]


async def test_a_test_command_that_does_not_exist_is_a_finding(tmp_path: Path) -> None:
    worktree = await acquire_worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")

    verdict = await validate_change(_artifact(), worktree, steps=[_read("a.py")],
                                    test_cmd=["definitely-not-a-command"])

    assert not verdict.passed
    assert "could not run" in next(f for f in verdict.findings if f.name == "tests_pass").detail


async def test_a_missing_artifact_fails_before_anything_else(tmp_path: Path) -> None:
    verdict = await validate_change(None, await acquire_worktree(tmp_path), steps=[])

    assert not verdict.passed
    assert verdict.findings[0].name == "produced"


# ---------- a change is grounded in what the run opened ----------

async def test_a_file_changed_without_being_opened_fails(tmp_path: Path) -> None:
    worktree = await acquire_worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")

    verdict = await validate_change(_artifact(), worktree, steps=[])

    assert verdict.failed_names == ("changed_were_read",)
    assert "a.py" in next(f for f in verdict.findings if f.name == "changed_were_read").detail


async def test_a_listing_or_a_search_match_is_not_a_read(tmp_path: Path) -> None:
    worktree = await acquire_worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")
    seen = [ToolResultStep(name="list_dir", content='{"ok":true}', paths=["."]),
            ToolResultStep(name="search", content='{"ok":true}', paths=["a.py"])]

    verdict = await validate_change(_artifact(), worktree, steps=seen)

    assert verdict.failed_names == ("changed_were_read",), "a name and a line are not the file"


async def test_a_new_file_has_nothing_to_have_been_read(tmp_path: Path) -> None:
    worktree = await acquire_worktree(tmp_path)
    (worktree / "b.py").write_text("NEW = 1\n", encoding="utf-8")

    verdict = await validate_change(_artifact(["b.py"]), worktree, steps=[])

    assert verdict.passed, verdict.failed_names
    assert next(f for f in verdict.findings if f.name == "changed_were_read").detail == (
        "every changed path is new")


async def test_a_run_that_reads_first_grounds_its_change(tmp_path: Path) -> None:
    worktree = await acquire_worktree(tmp_path)
    run = await run_build(raising_model(), "raise VALUE to 2", worktree, max_steps=6)

    verdict = await validate_change(run.artifact, worktree, steps=run.steps)

    assert verdict.passed, verdict.failed_names


async def test_a_run_that_writes_without_reading_fails_the_verdict(tmp_path: Path) -> None:
    worktree = await acquire_worktree(tmp_path)
    run = await run_build(raising_model(read_first=False), "raise VALUE to 2", worktree, max_steps=6)

    verdict = await validate_change(run.artifact, worktree, steps=run.steps)

    assert verdict.failed_names == ("changed_were_read",)


# ---------- the harness runs the tests, and the model does not ----------

async def test_a_passing_test_command_is_recorded(tmp_path: Path) -> None:
    worktree = await acquire_worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")

    verdict = await validate_change(_artifact(), worktree, steps=[_read("a.py")],
                                    test_cmd=["python3", "-c", "print('ok')"])

    assert verdict.passed
    assert [f.name for f in verdict.findings][-2:] == ["changed_were_read", "tests_pass"]


async def test_a_failing_test_command_fails_the_verdict(tmp_path: Path) -> None:
    worktree = await acquire_worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")

    verdict = await validate_change(_artifact(), worktree, steps=[_read("a.py")],
                                    test_cmd=["python3", "-c", "raise SystemExit(1)"])

    assert not verdict.passed
    assert [f.name for f in verdict.findings if not f.passed] == ["tests_pass"]


async def test_a_test_command_that_hangs_is_killed(tmp_path: Path) -> None:
    worktree = await acquire_worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")

    verdict = await validate_change(
        _artifact(), worktree, steps=[_read("a.py")],
        test_cmd=["python3", "-c", "import time; time.sleep(30)"], timeout=0.5)

    assert not verdict.passed
    failed = next(f for f in verdict.findings if f.name == "tests_pass")
    assert "timed out" in failed.detail


async def test_the_test_command_runs_in_the_worktree(tmp_path: Path) -> None:
    worktree = await acquire_worktree(tmp_path)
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
    worktree = await acquire_worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")
    before = await index_snapshot(worktree, ["a.py"])

    finding = snapshot_finding(before, await index_snapshot(worktree, ["a.py"]))

    assert finding.passed and finding.name == "tests_left_changes"


async def test_a_path_the_tests_rewrote_fails_the_snapshot(tmp_path: Path) -> None:
    worktree = await acquire_worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")
    before = await index_snapshot(worktree, ["a.py"])
    (worktree / "a.py").write_text("VALUE = 9\n", encoding="utf-8")

    finding = snapshot_finding(before, await index_snapshot(worktree, ["a.py"]))

    assert not finding.passed and "a.py" in finding.detail


async def test_a_path_the_tests_removed_fails_the_snapshot(tmp_path: Path) -> None:
    worktree = await acquire_worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")
    before = await index_snapshot(worktree, ["a.py"])
    (worktree / "a.py").unlink()

    finding = snapshot_finding(before, await index_snapshot(worktree, ["a.py"]))

    assert not finding.passed and "a.py" in finding.detail


async def test_scratch_the_tests_left_behind_is_not_in_the_snapshot(tmp_path: Path) -> None:
    worktree = await acquire_worktree(tmp_path)
    (worktree / "a.py").write_text("VALUE = 2\n", encoding="utf-8")
    before = await index_snapshot(worktree, ["a.py"])
    (worktree / "b.py").write_text("NEW = 1\n", encoding="utf-8")

    finding = snapshot_finding(before, await index_snapshot(worktree, ["a.py"]))

    assert finding.passed, "the commit takes the paths it was given, and nothing else"
