"""What a builder returns, and what a build records.

The investigator's Artifact lists the paths it read. This lists the paths it
changed, because that is the claim a validator can check against git: the diff
is a fact, the report is an account of it, and the two have to agree.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from istari.agent.schema import StepRecord, StopReason


class ChangeArtifact(BaseModel):
    """What an agent must return for a change to count as done."""

    model_config = ConfigDict(extra="forbid")

    summary: str = Field(description="What changed, one to three sentences.")
    files_changed: list[str] = Field(description="Repo-relative paths the agent changed.")
    risks: list[str] = Field(description="What could be wrong with this change.")
    confidence: float = Field(ge=0.0, le=1.0,
                              description="Honest estimate that the change satisfies the task.")


class BuildRun(BaseModel):
    """One change: the journal, the artifact, and why it stopped."""

    model_config = ConfigDict(extra="forbid")

    task: str
    steps: list[StepRecord] = Field(default_factory=list)
    artifact: ChangeArtifact | None = None
    stopped: StopReason = "max_steps"
    error: str | None = None
