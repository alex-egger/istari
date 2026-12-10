"""The contracts: what an agent returns, and what a run records.

These are pydantic models rather than dataclasses because they cross a
boundary. The artifact is parsed out of a model's tool call, so it has to be
validated; the journal is written to JSONL, so it has to be serialisable. One
declaration does both, and the JSON schema the model is shown is generated from
the same class the validator reads.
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


class ToolCallRecord(BaseModel):
    """One tool call the model asked for."""

    model_config = ConfigDict(extra="forbid")

    name: str
    args: dict[str, Any] = Field(default_factory=dict)


class ToolCallStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["tool_call"] = "tool_call"
    tools: list[ToolCallRecord]


class ToolResultStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["tool_result"] = "tool_result"
    name: str
    content: str


class AnswerStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["answer"] = "answer"
    content: str


class LimitStep(BaseModel):
    """The harness ended the run: a budget, not the agent's own decision."""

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
