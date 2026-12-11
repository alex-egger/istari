"""What a build leaves in bench-results.

The worktree path is deliberately absent: it is absolute, and a record that gets
committed should not carry this machine's home directory. The branch and the
merge outcome are what a build can be followed up on.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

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
