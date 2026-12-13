"""The builder: the investigator's loop, with a charter that permits change.

Nothing here re-implements the loop. The builder differs from the investigator in
three arguments - the tools it is given, the charter it is held to, and the
schema it must report through - and in nothing else.
"""

from __future__ import annotations

from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.graph.state import CompiledStateGraph

from istari.agent.react import DEFAULT_MAX_STEPS, StepSink, build_loop_agent, run_loop
from istari.agent.trajectory import TrajectoryWriter
from istari.tools import edit_tools, repo_tools

from .charter import BUILDER_CHARTER, REPORT_INSTRUCTION
from .schema import BuildRun, ChangeArtifact


def build_agent(model: BaseChatModel, tools: list[BaseTool], *,
                max_tool_calls: int = DEFAULT_MAX_STEPS) -> CompiledStateGraph:
    """The builder's harness: same budget, same backstop, a different charter."""
    return build_loop_agent(model, tools, charter=BUILDER_CHARTER, schema=ChangeArtifact,
                            max_tool_calls=max_tool_calls)


async def run_build(model: BaseChatModel, task: str, root: Path, *,
                    max_steps: int = DEFAULT_MAX_STEPS,
                    on_step: StepSink | None = None,
                    trajectory: TrajectoryWriter | None = None) -> BuildRun:
    """Change the worktree at root, then report what changed."""
    result = await run_loop(model, task, tools=[*repo_tools(root), *edit_tools(root)],
                            charter=BUILDER_CHARTER, schema=ChangeArtifact,
                            instruction=REPORT_INSTRUCTION, max_tool_calls=max_steps,
                            on_step=on_step, trajectory=trajectory)
    artifact = result.artifact if isinstance(result.artifact, ChangeArtifact) else None
    return BuildRun(task=task, steps=result.steps, artifact=artifact,
                    stopped=result.stopped, error=result.error)
