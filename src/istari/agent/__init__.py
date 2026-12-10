"""A ReAct agent over a local repository, with deterministic validation."""

from .charter import CHARTER, REPORT_INSTRUCTION
from .provider import PROVIDERS, Provider, ProviderConfig, build_model, resolve_config
from .react import DEFAULT_MAX_STEPS, build_agent, describe, run_agent
from .schema import (
                     AgentRun,
                     AnswerStep,
                     Artifact,
                     LimitStep,
                     StepRecord,
                     StopReason,
                     ToolCallRecord,
                     ToolCallStep,
                     ToolResultStep,
)
from .validate import Finding, Verdict, validate_artifact

__all__ = [
                     "CHARTER",
                     "DEFAULT_MAX_STEPS",
                     "PROVIDERS",
                     "REPORT_INSTRUCTION",
                     "AgentRun",
                     "AnswerStep",
                     "Artifact",
                     "Finding",
                     "LimitStep",
                     "Provider",
                     "ProviderConfig",
                     "StepRecord",
                     "StopReason",
                     "ToolCallRecord",
                     "ToolCallStep",
                     "ToolResultStep",
                     "Verdict",
                     "build_agent",
                     "build_model",
                     "describe",
                     "resolve_config",
                     "run_agent",
                     "validate_artifact",
]
