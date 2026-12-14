"""Deterministic validation of an agent artifact.

The model proposes; this decides. Every check is a fact about the filesystem, a
fact about the JSON, or a fact about the run's own steps, which is what makes
the verdict reproducible. A model that hallucinates a path fails here instead of
being quietly believed, and so does one that cites a path it never opened: the
file exists, which is exactly what the filesystem checks cannot see.

Parsing is not validating: pydantic guarantees the shape, and none of that says
the cited file exists.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field

from istari.tools.repo import resolve_in_root

from .grounding import ReadEvidence
from .schema import Artifact, StepRecord, ToolResultStep


class Finding(BaseModel):
    """One check, and what it saw."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    passed: bool
    detail: str


class Verdict(BaseModel):
    """The whole verdict; passed is true only when every finding passed."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    findings: list[Finding] = Field(default_factory=list)

    @classmethod
    def of(cls, findings: Sequence[Finding]) -> Verdict:
        """A verdict over these findings: passed only when every one passed."""
        return cls(passed=all(f.passed for f in findings), findings=list(findings))

    def with_finding(self, finding: Finding) -> Verdict:
        """This verdict with one more finding, judged again.

        A check that needs what the validator does not have - the steps a run
        took, the tree as it was before the tests ran - is added by the caller
        that has it. The verdict is recomputed rather than patched, so `passed`
        can never disagree with the findings.
        """
        return Verdict.of([*self.findings, finding])

    @property
    def failed_names(self) -> tuple[str, ...]:
        """The checks that did not pass, by name, in order."""
        return tuple(f.name for f in self.findings if not f.passed)


NO_ARTIFACT: Final[Finding] = Finding(
    name="produced", passed=False, detail="no structured artifact was returned")


def validate_fields(data: Mapping[str, Any], root: Path, *,
                    paths_field: str = "files_touched") -> list[Finding]:
    """The checks that need only the artifact's fields and the filesystem.

    The investigator cites the paths it read and the builder cites the paths it
    changed, so the field name is a parameter rather than a second copy of these
    checks.
    """
    findings: list[Finding] = [
        Finding(name="produced", passed=True, detail="structured artifact returned")]

    summary = data.get("summary")
    findings.append(Finding(
        name="summary_nonempty",
        passed=isinstance(summary, str) and bool(summary.strip()),
        detail=f"{len(summary.strip())} characters" if isinstance(summary, str) else "not a string",
    ))

    confidence = data.get("confidence")
    in_range = (isinstance(confidence, (int, float)) and not isinstance(confidence, bool)
                and 0.0 <= float(confidence) <= 1.0)
    findings.append(Finding(name="confidence_in_range", passed=in_range,
                            detail=f"confidence={confidence}"))

    paths = data.get(paths_field)
    if not isinstance(paths, list):
        findings.append(Finding(name="files_exist", passed=False,
                                detail=f"{paths_field} is not a list"))
        return findings

    missing: list[str] = []
    not_files: list[str] = []
    escaping: list[str] = []
    for raw in paths:
        if not isinstance(raw, str):
            missing.append(repr(raw))
            continue
        try:
            path = resolve_in_root(root, raw)
        except ValueError:
            escaping.append(raw)
            continue
        # A file, not merely something that is there: the field is the paths
        # the run read, and a directory is not one. "." and "" both resolve to
        # the root, which used to pass here and let a run cite the repository
        # itself as the place it had looked.
        if path.is_file():
            continue
        (not_files if path.exists() else missing).append(raw)

    findings.append(Finding(
        name="files_exist", passed=not missing and not not_files,
        detail="; ".join(part for part in (f"not found: {missing}" if missing else "",
                                           f"not a file: {not_files}" if not_files else "")
                        if part) or f"{len(paths)} paths exist"))
    findings.append(Finding(name="paths_inside_root", passed=not escaping,
                            detail=f"escape the root: {escaping}" if escaping else "no path escapes"))
    return findings


def cited_were_read(cited: Sequence[str], steps: Sequence[StepRecord], root: Path) -> Finding:
    """Whether every path a report cites is one the run opened, listed or matched.

    The charter's rule, checked: the artifact says which paths the agent read,
    and the steps say which paths its tools actually returned. Until this was a
    finding, only the evaluation could tell the two apart, and only after the
    run - a front end would print PASS for an answer that cited a file the agent
    never opened.
    """
    evidence = ReadEvidence(str(root))
    for step in steps:
        if isinstance(step, ToolResultStep):
            evidence.add(step.name, step.paths)
    unread = evidence.unread(cited)
    if unread:
        return Finding(name="cited_were_read", passed=False,
                       detail=f"cited but never opened, listed or matched: {unread}")
    return Finding(name="cited_were_read", passed=True,
                   detail=f"{len(cited)} cited path(s) were read" if cited else "no path was cited")


def validate_artifact(artifact: Artifact | Mapping[str, Any] | None, root: Path, *,
                      steps: Sequence[StepRecord]) -> Verdict:
    """Check an artifact against the filesystem and against the run that produced it.

    steps are required: a verdict that could not check what the run actually
    opened must not claim that what it cited was read.

    Synchronous on purpose: this is a handful of stat calls, and a validator
    that can be interleaved with the thing it judges is harder to trust.
    """
    if artifact is None:
        return Verdict(passed=False, findings=[NO_ARTIFACT])

    data: Mapping[str, Any] = artifact.model_dump() if isinstance(artifact, Artifact) else artifact
    findings = validate_fields(data, root)
    cited = data.get("files_touched")
    if isinstance(cited, list):
        findings.append(cited_were_read([path for path in cited if isinstance(path, str)],
                                        steps, root))
    return Verdict.of(findings)
