"""The contracts: what an agent returns, and what a run records.

These are pydantic models rather than dataclasses because they cross a
boundary. The artifact is parsed out of a model's tool call, so it has to be
validated; the journal is written to JSONL, so it has to be serialisable. One
declaration does both, and the JSON schema the model is shown is generated from
the same class the validator reads.

A step carries what a reader needs to judge the run without the transcript: the
paths a result proves were opened, the paths whose content was withheld from
it, and one line saying what came back. All three are appended after the fields
that were there before, so a record written by an earlier version still reads.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class Artifact(BaseModel):
    """What an agent must return for a task to count as done."""

    model_config = ConfigDict(extra="forbid")

    summary: str = Field(description="The answer, one to three sentences.")
    files_touched: list[str] = Field(description="Repo-relative paths the agent actually read.")
    risks: list[str] = Field(description="What could be wrong with this answer.")
    confidence: float = Field(ge=0.0, le=1.0,
                              description="Honest estimate that the answer is correct.")


class CheckpointFinding(BaseModel):
    """One fact a segment established, and the path it came from."""

    model_config = ConfigDict(extra="forbid")

    claim: str = Field(description="One fact the segment established, in a sentence.")
    path: str = Field(description="Repo-relative path the fact came from.")


class CheckpointSummary(BaseModel):
    """What one segment of a run hands to the segment that follows it.

    Typed like the report, for the reason the report is typed: a summary the
    next segment cannot read is a summary that was not written. The path on
    every finding is what the next segment cites, because it can no longer see
    the read that proved it.
    """

    model_config = ConfigDict(extra="forbid")

    findings: list[CheckpointFinding] = Field(
        description="What the segment established, each with the path it came from.")
    open_questions: list[str] = Field(
        description="What the task still needs that the segment did not settle.")
    next_step: str = Field(description="What the agent was about to do when the segment ended.")


class ToolCallRecord(BaseModel):
    """One tool call the model asked for."""

    model_config = ConfigDict(extra="forbid")

    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    redacted: list[str] = Field(default_factory=list,
                                description="Paths whose content was withheld from args.")


class ToolCallStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["tool_call"] = "tool_call"
    tools: list[ToolCallRecord]


class ToolResultStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["tool_result"] = "tool_result"
    name: str
    content: str
    paths: list[str] = Field(default_factory=list,
                             description="Paths this result proves the run opened, listed or matched.")
    redacted: list[str] = Field(default_factory=list,
                                description="Paths whose content was withheld from this result.")
    outcome: str = Field(default="",
                         description="What came back, in one line and without the payload: "
                                     "a size, a count, or the error.")


class AnswerStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["answer"] = "answer"
    content: str


class LimitStep(BaseModel):
    """The harness, not the agent: a budget refused a call or warned that the slot is nearly full."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["limit"] = "limit"
    detail: str


type StepRecord = Annotated[
    ToolCallStep | ToolResultStep | AnswerStep | LimitStep, Field(discriminator="kind")
]

type StopReason = Literal[
    "answered", "max_steps", "unstructured", "context_exhausted", "error"]


class AgentRun(BaseModel):
    """One investigation: the journal, the artifact, and why it stopped."""

    model_config = ConfigDict(extra="forbid")

    task: str
    steps: list[StepRecord] = Field(default_factory=list)
    artifact: Artifact | None = None
    stopped: StopReason = "max_steps"
    error: str | None = None
