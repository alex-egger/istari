"""Deterministic validation of a change, against git rather than the model.

The artifact's account of what it changed is a claim; git's view is a fact, and
the two are compared. A change that touched nothing, a report naming a file the
diff does not contain, and a suite that fails all fail here - before anything is
committed, and long before anything is merged.

Unlike validate_artifact this is a coroutine: it shells out to git, and
optionally runs one fixed command that the operator supplied. The agent is
finished by the time it runs, so nothing it judges can interleave with it.
"""

from __future__ import annotations

import asyncio
import posixpath
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from istari.agent.validate import Finding, Verdict, validate_fields
from istari.swarm.git import changed_paths

from .schema import ChangeArtifact

MAX_OUTPUT_CHARS = 500


async def run_command(command: Sequence[str], cwd: Path, *,
                      timeout: float = 600.0) -> tuple[bool, str]:
    """Run one fixed command in cwd; return (passed, tail of its output).

    argv, never a shell string: the command comes from the operator, and a
    string would invite the model to be one keystroke away from choosing it.
    A command that does not exist is a failed check, not a crash: the operator
    mistyped a flag, and the run's evidence should still be written.
    """
    try:
        process = await asyncio.create_subprocess_exec(
            *command,
            cwd=str(cwd),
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


async def validate_change(artifact: ChangeArtifact | Mapping[str, Any] | None, worktree: Path, *,
                          test_cmd: Sequence[str] | None = None, timeout: float = 600.0,
                          changed: Sequence[str] | None = None) -> Verdict:
    """Check a change against the worktree, git, and optionally a test command.

    `changed` is the diff the caller has already snapshotted. The harness passes
    the snapshot it is going to commit, so the verdict and the commit can never
    disagree about what the change was - and neither can see the scratch a test
    run leaves behind.
    """
    if artifact is None:
        return Verdict(passed=False, findings=[
            Finding(name="produced", passed=False, detail="no structured artifact was returned")])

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

    if test_cmd is not None:
        passed, tail = await run_command(test_cmd, worktree, timeout=timeout)
        findings.append(Finding(name="tests_pass", passed=passed,
                                detail="command exited 0" if passed else tail))

    return Verdict(passed=all(f.passed for f in findings), findings=findings)
