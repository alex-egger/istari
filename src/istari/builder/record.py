"""What a build leaves in bench-results.

The branch and the merge outcome are what a build can be followed up on. The
worktree is named relative to the repository root, and only for a run that kept
it: a released worktree leaves nothing to point at, and an absolute path in a
record that is read - or committed - elsewhere is a record of this machine
rather than of the change.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from istari.agent.schema import StepRecord, StopReason
from istari.agent.validate import Verdict
from istari.swarm import MergeOutcome

from .schema import ChangeArtifact


class BuildRecord(BaseModel):
    """One line of bench-results/build-<provider>-<model>.jsonl."""

    model_config = ConfigDict(extra="forbid")

    task: str
    provider: str
    model: str
    agent: str
    branch: str
    steps: list[StepRecord]
    artifact: ChangeArtifact | None
    stopped: StopReason
    error: str | None
    verdict: Verdict
    merge: MergeOutcome | None
    at: float
    kept_at: str | None = Field(
        default=None,
        description="The worktree, relative to the repository root, when the run kept it.")
    detail: str | None = Field(
        default=None,
        description="One line on what broke, when a commit or an integration failed.")
