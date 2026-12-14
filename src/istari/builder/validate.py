"""Deterministic validation of a change, against git rather than the model.

The artifact's account of what it changed is a claim; git's view is a fact, and
the two are compared. A change that touched nothing, a report naming a file the
diff does not contain, a file rewritten that the run never opened, and a suite
that fails all fail here - before anything is committed, and long before anything
is merged.

Unlike validate_artifact this is a coroutine: it shells out to git, and
optionally runs one fixed command that the operator supplied. The agent is
finished by the time it runs, so nothing it judges can interleave with it.
"""

from __future__ import annotations

import asyncio
import posixpath
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from istari.agent.grounding import ReadEvidence
from istari.agent.schema import StepRecord, ToolResultStep
from istari.agent.validate import NO_ARTIFACT, Finding, Verdict, validate_fields
from istari.childenv import child_env
from istari.swarm.git import changed_paths, head_paths, index_drift
from istari.swarm.merge import TestRunner

from .schema import ChangeArtifact

MAX_OUTPUT_CHARS = 500

DEFAULT_TEST_TIMEOUT_S: Final[float] = 600.0
"""How long one run of the test command may take.

Sized for a suite of a few thousand tests on a machine that is also serving a
model. How long a suite takes while four agents are generating has not been
measured here, so this is the single builder's number and not a swarm's.
"""

__all__ = ["DEFAULT_TEST_TIMEOUT_S", "TestRunner"]


async def run_command(command: Sequence[str], cwd: Path, *,
                      timeout: float = DEFAULT_TEST_TIMEOUT_S) -> tuple[bool, str]:
    """Run one fixed command in cwd; return (passed, tail of its output).

    argv, never a shell string: the command comes from the operator, and a
    string would invite the model to be one keystroke away from choosing it.
    A command that does not exist is a failed check, not a crash: the operator
    mistyped a flag, and the run's evidence should still be written.

    The environment is the inherited list in istari.childenv rather than this
    process's: the command runs the target repository's own code, and a
    credential in the environment is a credential that code can read.
    """
    try:
        process = await asyncio.create_subprocess_exec(
            *command,
            cwd=str(cwd),
            env=child_env(),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
    except OSError as exc:
        return False, f"could not run {command[0]!r}: {exc}"
    try:
        out, _ = await asyncio.wait_for(process.communicate(), timeout=timeout)
    except TimeoutError:
        process.kill()
        await process.wait()
        return False, f"timed out after {timeout:.0f}s"
    text = out.decode("utf-8", "replace").strip()
    return process.returncode == 0, text[-MAX_OUTPUT_CHARS:]


def snapshot_finding(before: Mapping[str, str], after: Mapping[str, str]) -> Finding:
    """Did the tree the commit will take survive the test command unchanged?

    The commit stages the paths as they are when it runs, and the test command
    runs in between. A conftest.py that rewrites a source file therefore puts
    content into the commit that no finding ever looked at: the verdict judged
    one tree and the commit carried another. Comparing the index entries is
    comparing exactly what the commit takes, including a path that went away.
    """
    drift = index_drift(before, after)
    return Finding(
        name="tests_left_changes",
        passed=not drift,
        detail=f"changed after the snapshot: {drift}" if drift else "the snapshot still holds",
    )


async def changed_were_read(changed: Sequence[str], steps: Sequence[StepRecord],
                            worktree: Path) -> Finding:
    """Whether every path the change touched, that HEAD already had, was opened.

    The charter's rule is read before you write; what the steps can prove is
    that the run opened the file at all, and that is the part which separates a
    grounded change from a blind one. A path HEAD never had has nothing to have
    been read, so a new file is exempt. A listing shows a name and a search
    shows a line: neither is the file, so neither counts.

    A rename is the one case this cannot see: git reports it as the new name
    alone, which HEAD never knew, and leaves the path that went away out of the
    diff. The builder has no tool that moves or deletes a file; one that did
    would have to turn git's rename detection off before this could be trusted
    for it.
    """
    known = await head_paths(worktree)
    evidence = ReadEvidence(str(worktree))
    for step in steps:
        if isinstance(step, ToolResultStep):
            evidence.add(step.name, step.paths)
    grounded = [path for path in changed if path in known]
    unread = evidence.unopened(grounded)
    if unread:
        return Finding(name="changed_were_read", passed=False,
                       detail=f"changed without being opened: {unread}")
    if grounded:
        return Finding(name="changed_were_read", passed=True,
                       detail=f"{len(grounded)} changed path(s) were read")
    return Finding(name="changed_were_read", passed=True,
                   detail="every changed path is new" if changed else "no path was changed")


def _tests_finding(passed: bool, tail: str) -> Finding:
    return Finding(name="tests_pass", passed=passed,
                   detail="command exited 0" if passed else tail)


async def validate_change(artifact: ChangeArtifact | Mapping[str, Any] | None, worktree: Path, *,
                          steps: Sequence[StepRecord], test_cmd: Sequence[str] | None = None,
                          timeout: float = DEFAULT_TEST_TIMEOUT_S,
                          changed: Sequence[str] | None = None,
                          tests: TestRunner | None = None) -> Verdict:
    """Check a change against the worktree, git, the run's steps, and optionally a test command.

    steps are required: a verdict that could not check what the run actually
    opened must not claim that what it changed was read.

    `changed` is the diff the caller has already snapshotted. The harness passes
    the snapshot it is going to commit, so the verdict and the commit can never
    disagree about what the change was - and neither can see the scratch a test
    run leaves behind.

    tests runs the test command in place of test_cmd: it is given the worktree
    and returns whether it passed and the tail of its output. A swarm passes one
    that keeps a single suite at a time while its agents are still generating.
    """
    if artifact is None:
        return Verdict(passed=False, findings=[NO_ARTIFACT])

    data: Mapping[str, Any] = (artifact.model_dump() if isinstance(artifact, ChangeArtifact)
                               else artifact)
    findings = validate_fields(data, worktree, paths_field="files_changed")

    paths = list(changed) if changed is not None else await changed_paths(worktree)
    findings.append(Finding(
        name="diff_nonempty", passed=bool(paths),
        detail=f"{len(paths)} paths changed" if paths else "the worktree is identical to HEAD"))

    raw = data.get("files_changed")
    claimed = {posixpath.normpath(p) for p in raw if isinstance(p, str)} if isinstance(raw, list) else set()
    actual = set(paths)
    unclaimed = sorted(actual - claimed)
    phantom = sorted(claimed - actual)
    findings.append(Finding(
        name="account_matches_diff",
        passed=not unclaimed and not phantom,
        detail="; ".join(part for part in (
            f"changed but not reported: {unclaimed}" if unclaimed else "",
            f"reported but not changed: {phantom}" if phantom else "",
        ) if part) or f"{len(actual)} paths match",
    ))

    findings.append(await changed_were_read(paths, steps, worktree))

    if tests is not None:
        findings.append(_tests_finding(*await tests(worktree)))
    elif test_cmd is not None:
        findings.append(_tests_finding(*await run_command(test_cmd, worktree, timeout=timeout)))

    return Verdict.of(findings)
