"""Deterministic validation of an agent artifact.

The model proposes; this decides. Every check is a fact about the filesystem or
a fact about the JSON, which is what makes the verdict reproducible. A model
that hallucinates a path fails here instead of being quietly believed.

Parsing is not validating: pydantic guarantees the shape, and none of that says
the cited file exists.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field

from istari.tools.repo import resolve_in_root

from .schema import Artifact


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
        if not path.exists():
            missing.append(raw)

    findings.append(Finding(name="files_exist", passed=not missing,
                            detail=f"not found: {missing}" if missing else f"{len(paths)} paths exist"))
    findings.append(Finding(name="paths_inside_root", passed=not escaping,
                            detail=f"escape the root: {escaping}" if escaping else "no path escapes"))
    return findings


def validate_artifact(artifact: Artifact | Mapping[str, Any] | None, root: Path) -> Verdict:
    """Check an artifact against the filesystem.

    Synchronous on purpose: this is a handful of stat calls, and a validator
    that can be interleaved with the thing it judges is harder to trust.
    """
    if artifact is None:
        return Verdict(passed=False, findings=[NO_ARTIFACT])

    data: Mapping[str, Any] = artifact.model_dump() if isinstance(artifact, Artifact) else artifact
    return Verdict.of(validate_fields(data, root))
