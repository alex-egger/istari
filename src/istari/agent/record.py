"""What a run leaves in bench-results.

One line per run, appended: the task, the journal, the artifact, why it stopped
and what the validator decided. The investigator and the swarm write the same
shape - a swarm task is one investigation - so there is one record rather than
two that would drift apart.

root is recorded as the caller passes it. The agent CLI writes the resolved
path; the swarm writes the argument it was given.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from .schema import Artifact, StepRecord, StopReason
from .validate import Verdict


class RunRecord(BaseModel):
    """One line of bench-results/agent-<provider>-<model>.jsonl."""

    model_config = ConfigDict(extra="forbid")

    task: str
    provider: str
    model: str
    root: str
    steps: list[StepRecord]
    artifact: Artifact | None
    stopped: StopReason
    error: str | None
    verdict: Verdict
    at: float
