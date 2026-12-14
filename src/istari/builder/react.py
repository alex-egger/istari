"""The builder: the investigator's loop, with a charter that permits change.

Nothing here re-implements the loop. The builder differs from the investigator in
three arguments - the tools it is given, the charter it is held to, and the
schema it must report through - and in nothing else.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Final

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.graph.state import CompiledStateGraph

from istari.agent.react import DEFAULT_MAX_STEPS, StepSink, build_loop_agent, run_loop
from istari.agent.stream import TokenSink
from istari.agent.trajectory import TrajectoryWriter
from istari.tokens import DEFAULT_MAX_TOKENS
from istari.tools import edit_tools, repo_tools
from istari.tools.repo import MAX_READ_BYTES, result_budget_bytes

from .charter import BUILDER_CHARTER, REPORT_INSTRUCTION
from .schema import BuildRun, ChangeArtifact

BUILDER_SCHEMA_TOKENS: Final[int] = 810
"""What the builder's tool schemas and its report schema cost a prompt.

Measured from the real schemas - the three read tools, the two write tools and
ChangeArtifact, as the model's chat template renders them - the way the
investigator's allowance is, and kept honest by a test that recomputes it.
"""


def build_agent(model: BaseChatModel, tools: list[BaseTool], *,
                max_tool_calls: int = DEFAULT_MAX_STEPS,
                max_tokens: int = DEFAULT_MAX_TOKENS) -> CompiledStateGraph:
    """The builder's harness: same budget, same backstop, a different charter."""
    return build_loop_agent(model, tools, charter=BUILDER_CHARTER, schema=ChangeArtifact,
                            max_tool_calls=max_tool_calls, max_tokens=max_tokens)


async def run_build(model: BaseChatModel, task: str, root: Path, *,
                    max_steps: int = DEFAULT_MAX_STEPS,
                    on_step: StepSink | None = None,
                    on_token: TokenSink | None = None,
                    trajectory: TrajectoryWriter | None = None,
                    ctx_per_slot: int | None = None,
                    max_tokens: int = DEFAULT_MAX_TOKENS,
                    checkpoint: bool = False,
                    deny: Iterable[str] = ()) -> BuildRun:
    """Change the worktree at root, then report what changed.

    ctx_per_slot sizes the run to its slot exactly as it does for the
    investigator: it caps what one tool result may return and turns on the
    context budget. max_tokens is what one call may produce, and so what the
    context budget holds back for the report. on_token is shown the model as it
    works, as it is for the investigator. checkpoint lets a run that fills its
    slot continue in a new context, as it does for the investigator. deny
    names repo-relative paths both the read and write tools must withhold.
    """
    budget = result_budget_bytes(ctx_per_slot) if ctx_per_slot is not None else MAX_READ_BYTES
    withheld = tuple(deny)
    result = await run_loop(model, task,
                            tools=[*repo_tools(root, result_budget=budget, deny=withheld),
                                   *edit_tools(root, deny=withheld)],
                            charter=BUILDER_CHARTER, schema=ChangeArtifact,
                            instruction=REPORT_INSTRUCTION, max_tool_calls=max_steps,
                            on_step=on_step, on_token=on_token, trajectory=trajectory,
                            ctx_per_slot=ctx_per_slot, max_tokens=max_tokens,
                            checkpoint=checkpoint, root=root)
    artifact = result.artifact if isinstance(result.artifact, ChangeArtifact) else None
    return BuildRun(task=task, steps=result.steps, artifact=artifact,
                    stopped=result.stopped, error=result.error)
