"""The two budgets a run is held to: the calls it may make, and the slot it fits in.

The call budget refuses a tool call past the limit but never the report, and
ends the run rather than looping on refusals. The context budget measures what
the model reports, falls back to an estimate when it reports nothing, and keeps
room for what a call may still produce.
"""

from __future__ import annotations

from pathlib import Path

from langchain_core.messages import AIMessage

from istari.agent.budget import BUDGET_REFUSED, CONTEXT_REFUSED, CONTEXT_WARNING
from istari.agent.react import run_agent
from istari.agent.schema import AnswerStep, LimitStep, ToolResultStep
from tests.support.agent import TASK, artifact_args, read, repo, used
from tests.support.fake_chat import ChunkedChatModel, ScriptedChatModel, artifact_call


def _long_task() -> str:
    """A question that fills a small slot on its own: about 1,700 tokens of it."""
    return TASK + " " + "x" * 6000


async def test_budget_ends_the_loop_and_the_report_still_arrives(tmp_path: Path) -> None:
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[read(call_id="c1")]),
        AIMessage(content="", tool_calls=[read(call_id="c2")]),
        AIMessage(content="", tool_calls=[read(call_id="c3")]),
        AIMessage(content="", tool_calls=[artifact_call(artifact_args())]),
    ])

    run = await run_agent(model, "what does notes.md say?", repo(tmp_path), max_steps=2)

    notes = [step for step in run.steps if isinstance(step, LimitStep)]
    executed = [step for step in run.steps
                if isinstance(step, ToolResultStep) and step.content.startswith('{"ok":true')]
    assert any("read_file" in note.detail and "limit exceeded" in note.detail
               for note in notes), "the budget must stop the third read"
    assert len(executed) == 2
    assert not [step for step in run.steps
                if isinstance(step, AnswerStep) and "limit" in step.content], \
        "the limiter's explanation must not be journalled as the agent's answer"
    assert run.artifact is not None


async def test_a_prose_answer_at_the_budget_edge_is_still_an_answer(tmp_path: Path) -> None:
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[read(call_id="c1")]),
        AIMessage(content="", tool_calls=[read(call_id="c2")]),
        AIMessage(content="It says the answer is 42."),
        AIMessage(content="", tool_calls=[artifact_call(artifact_args())]),
    ])

    run = await run_agent(model, "what does notes.md say?", repo(tmp_path), max_steps=2)

    answers = [step.content for step in run.steps if isinstance(step, AnswerStep)]
    assert answers == ["It says the answer is 42."]
    assert not [step for step in run.steps if isinstance(step, LimitStep)], \
        "nothing was refused, so nothing is a note about the budget"


async def test_a_report_call_over_the_budget_is_never_refused(tmp_path: Path) -> None:
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[read(call_id="c1")]),
        AIMessage(content="", tool_calls=[artifact_call(artifact_args())]),
    ])

    run = await run_agent(model, "what does notes.md say?", repo(tmp_path), max_steps=1)

    assert run.stopped == "answered"
    assert run.artifact is not None
    assert len(model.calls) == 2
    assert not [step for step in run.steps if isinstance(step, LimitStep)], \
        "the report is not one of the calls the budget counts, so nothing was refused"
    assert len([step for step in run.steps
                if isinstance(step, ToolResultStep) and step.name == "read_file"]) == 1


async def test_a_second_call_past_the_budget_ends_the_run(tmp_path: Path) -> None:
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[read(call_id="c1")]),
        AIMessage(content="", tool_calls=[read(call_id="c2")]),
        AIMessage(content="", tool_calls=[read(call_id="c3")]),
        AIMessage(content="", tool_calls=[artifact_call(artifact_args())]),
    ])

    run = await run_agent(model, "what does notes.md say?", repo(tmp_path), max_steps=1)

    notes = [step.detail for step in run.steps if isinstance(step, LimitStep)]
    assert [BUDGET_REFUSED in detail for detail in notes] == [True, True, False], \
        "refused once, refused again, and then the harness says why the run ended"
    assert "run limit exceeded" in notes[-1]
    assert len(model.calls) == 4, "no refusal loop: the run ends and the fallback reports"
    assert run.stopped == "answered" and run.artifact is not None


# ---------- the context budget: the slot, not the model's judgement ----------

async def test_a_run_near_the_end_of_its_slot_is_told_to_report(tmp_path: Path) -> None:
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[read(call_id="c1")], usage_metadata=used(7_800)),
        AIMessage(content="", tool_calls=[artifact_call(artifact_args())],
                  usage_metadata=used(7_800)),
    ])

    run = await run_agent(model, "what does notes.md say?", repo(tmp_path), max_steps=4,
                          ctx_per_slot=8192)

    notes = [step.detail for step in run.steps if isinstance(step, LimitStep)]
    assert len(notes) == 1 and CONTEXT_REFUSED in notes[0]
    assert not [step for step in run.steps
                if isinstance(step, ToolResultStep) and step.name == "read_file"], \
        "the read was refused, so the slot still has room for the report"
    assert run.stopped == "answered" and run.artifact is not None


async def test_a_run_with_room_for_one_more_read_is_warned(tmp_path: Path) -> None:
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[read(call_id="c1")], usage_metadata=used(5_000)),
        AIMessage(content="", tool_calls=[artifact_call(artifact_args())],
                  usage_metadata=used(5_000)),
    ])

    run = await run_agent(model, "what does notes.md say?", repo(tmp_path), max_steps=4,
                          ctx_per_slot=8192)

    notes = [step.detail for step in run.steps if isinstance(step, LimitStep)]
    assert len(notes) == 1 and notes[0].startswith(CONTEXT_WARNING.split("{")[0])
    assert len([step for step in run.steps
                if isinstance(step, ToolResultStep) and step.name == "read_file"]) == 1, \
        "a warning is not a refusal: the read ran"
    assert run.stopped == "answered"


async def test_the_reserve_follows_what_a_call_may_produce(tmp_path: Path) -> None:
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[read(call_id="c1")], usage_metadata=used(5_000)),
        AIMessage(content="", tool_calls=[artifact_call(artifact_args())],
                  usage_metadata=used(5_000)),
    ])

    run = await run_agent(model, "what does notes.md say?", repo(tmp_path), max_steps=4,
                          ctx_per_slot=8192, max_tokens=4096)

    notes = [step.detail for step in run.steps if isinstance(step, LimitStep)]
    assert len(notes) == 1 and CONTEXT_REFUSED in notes[0], (
        "a report that may be 4,096 tokens needs that much of the slot kept for it")
    assert run.stopped == "answered" and run.artifact is not None


async def test_a_model_that_reports_no_usage_is_measured_by_estimate(tmp_path: Path) -> None:
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[read()]),
        AIMessage(content="", tool_calls=[artifact_call(artifact_args())]),
    ])

    run = await run_agent(model, "what does notes.md say?", repo(tmp_path), max_steps=4,
                          ctx_per_slot=8192)

    assert not [step for step in run.steps if isinstance(step, LimitStep)], \
        "the estimate leaves room in an 8,192 slot for a run this short"
    assert run.stopped == "answered"


async def test_a_model_that_reports_no_usage_is_still_kept_inside_its_slot(
        tmp_path: Path) -> None:
    """Nothing to measure is not nothing to guard: the transcript is measured."""
    model = ScriptedChatModel(script=[
        AIMessage(content="", tool_calls=[read()]),
        AIMessage(content="", tool_calls=[artifact_call(artifact_args())]),
    ])

    run = await run_agent(model, _long_task(), repo(tmp_path), max_steps=4, ctx_per_slot=4096)

    notes = [step.detail for step in run.steps if isinstance(step, LimitStep)]
    assert len(notes) == 1 and CONTEXT_REFUSED in notes[0] and "estimated" in notes[0]
    assert not [step for step in run.steps
                if isinstance(step, ToolResultStep) and step.name == "read_file"], \
        "the estimate says the slot cannot hold the result, so the read never ran"
    assert run.stopped == "answered" and run.artifact is not None


# ---------- the backstop counts what the graph really runs ----------

async def test_a_full_budget_run_with_a_context_budget_reaches_its_report(tmp_path: Path) -> None:
    """A limit written for a bare loop cut this run off between a call and its result."""
    for index in range(7):
        (tmp_path / f"file{index}.md").write_text(f"note {index}\n", encoding="utf-8")
    model = ScriptedChatModel(script=[
        *[AIMessage(content="", tool_calls=[read(f"file{index}.md", call_id=f"c{index}")])
          for index in range(7)],
        AIMessage(content="", tool_calls=[artifact_call(artifact_args("file0.md"))]),
    ])

    run = await run_agent(model, "what do the notes say?", tmp_path, max_steps=8,
                          ctx_per_slot=8192)

    assert run.stopped == "answered"
    assert len(model.calls) == 8, "seven reads and the report; a fallback would be a ninth call"
    assert len([step for step in run.steps
                if isinstance(step, ToolResultStep) and step.name == "read_file"]) == 7


async def test_a_stream_without_usage_leaves_the_budget_on_its_estimate(tmp_path: Path) -> None:
    """A streamed call may report no usage; the run is still bounded by its slot."""
    model = ChunkedChatModel(script=[
        AIMessage(content="", tool_calls=[read()]),
        AIMessage(content="", tool_calls=[artifact_call(artifact_args())]),
    ])

    run = await run_agent(model, _long_task(), repo(tmp_path), max_steps=4, ctx_per_slot=4096,
                          on_token=lambda event: None)

    notes = [step.detail for step in run.steps if isinstance(step, LimitStep)]
    assert len(notes) == 1 and CONTEXT_REFUSED in notes[0] and "estimated" in notes[0]
    assert not [step for step in run.steps
                if isinstance(step, ToolResultStep) and step.name == "read_file"], \
        "the estimate says the slot cannot hold the result, so the read never ran"
    assert run.stopped == "answered" and run.artifact is not None


async def test_usage_a_stream_does_report_is_not_an_estimate(tmp_path: Path) -> None:
    model = ChunkedChatModel(script=[
        AIMessage(content="", tool_calls=[read()], usage_metadata=used(500)),
        AIMessage(content="", tool_calls=[artifact_call(artifact_args())],
                  usage_metadata=used(900)),
    ])

    run = await run_agent(model, _long_task(), repo(tmp_path), max_steps=4, ctx_per_slot=4096,
                          on_token=lambda event: None)

    assert not [step for step in run.steps if isinstance(step, LimitStep)], \
        "the model reported 500 tokens of a 4,096 slot, so nothing was refused"
    assert run.stopped == "answered"
