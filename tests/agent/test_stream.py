"""The token sink: what a screen is shown while a run is working.

A watched run is the run nobody watched - the same steps, artifact and
trajectory - and the model is streamed only when a sink is listening. What a
sink is shown is bounded by what the journal withholds, and a sink that is slow
or that raises changes the run rather than quietly losing pieces.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from langchain_core.messages import AIMessage

from istari.agent.react import run_agent
from istari.agent.stream import StreamEvent, Token
from istari.agent.trajectory import TrajectoryWriter, read_trajectory
from istari.builder.react import run_build
from tests.support.agent import TASK, artifact_args, read, repo, used
from tests.support.fake_chat import (
    ChunkedChatModel,
    ScriptedChatModel,
    artifact_call,
    tool_call,
)


def _watched_script() -> list[AIMessage]:
    return [
        AIMessage(content="", tool_calls=[read()], usage_metadata=used(500)),
        AIMessage(content="", tool_calls=[artifact_call(artifact_args())], usage_metadata=used(900)),
    ]


async def _recorded(model: object, root: Path, name: str, **kwargs: object):
    """A run and its trajectory, with what a reader cannot compare taken out."""
    writer = TrajectoryWriter.create(root / "trajectories", name=name, task=TASK,
                                     provider="local", model="fake", root=root)
    run = await run_agent(model, TASK, root, trajectory=writer, **kwargs)  # ty: ignore[invalid-argument-type]
    entries = [entry.model_dump(exclude={"at", "id"}) for entry in read_trajectory(writer.path)]
    return run, entries


async def test_a_watched_run_is_the_run_nobody_watched(tmp_path: Path) -> None:
    """Steps, artifact and trajectory do not depend on whether a screen was watching."""
    root = repo(tmp_path)

    plain, plain_entries = await _recorded(ScriptedChatModel(script=_watched_script()), root,
                                           "plain", max_steps=4, ctx_per_slot=8192)
    watched, watched_entries = await _recorded(ChunkedChatModel(script=_watched_script()), root,
                                               "watched", max_steps=4, ctx_per_slot=8192,
                                               on_token=lambda event: None)

    assert watched.steps == plain.steps
    assert watched.artifact == plain.artifact
    assert watched_entries == plain_entries


async def test_the_model_is_streamed_only_when_someone_is_watching(tmp_path: Path) -> None:
    unwatched = ChunkedChatModel(script=_watched_script())
    await run_agent(unwatched, TASK, repo(tmp_path), max_steps=4)
    assert unwatched.streamed == 0, "without a sink the model is called as it always was"

    watched = ChunkedChatModel(script=_watched_script())
    await run_agent(watched, TASK, repo(tmp_path), max_steps=4, on_token=lambda event: None)
    assert watched.streamed == 2


async def test_a_sink_is_shown_each_call_from_its_start_to_its_end(tmp_path: Path) -> None:
    seen: list[StreamEvent] = []
    model = ChunkedChatModel(script=_watched_script(), piece=4)

    run = await run_agent(model, TASK, repo(tmp_path), max_steps=4, on_token=seen.append)

    assert run.stopped == "answered"
    kinds = [event.kind for event in seen]
    assert kinds[0] == "start" and kinds[-1] == "finish"
    assert kinds.count("start") == kinds.count("finish") == 2
    assert kinds[1] == "token" and kinds[-2] == "token"

    calls: dict[str, str] = {}
    current = ""
    for event in seen:
        if not isinstance(event, Token):
            continue
        if event.tool is not None:
            current = event.tool
            calls[current] = ""
        calls[current] += event.text
    assert json.loads(calls["read_file"]) == {"path": "notes.md"}
    assert json.loads(calls["Artifact"]) == artifact_args()
    assert len([event for event in seen if isinstance(event, Token)]) > 10, \
        "the arguments arrive in pieces, not as one message"


async def test_the_fallback_report_is_shown_to_the_sink_too(tmp_path: Path) -> None:
    """The report reaches a screen whichever path produced it."""
    seen: list[StreamEvent] = []
    model = ChunkedChatModel(script=[
        AIMessage(content="", tool_calls=[read()]),
        AIMessage(content="It says the answer is 42."),
        AIMessage(content="", tool_calls=[artifact_call(artifact_args())]),
    ])

    run = await run_agent(model, TASK, repo(tmp_path), max_steps=4, on_token=seen.append)

    assert run.stopped == "answered"
    assert [event.kind for event in seen][-3:] == ["start", "token", "finish"]
    report = seen[-2]
    assert isinstance(report, Token) and report.tool == "Artifact"
    assert json.loads(report.text) == artifact_args()


async def test_a_slow_sink_slows_the_run_instead_of_dropping_pieces(tmp_path: Path) -> None:
    seen: list[StreamEvent] = []
    delay = 0.01

    async def sink(event: StreamEvent) -> None:
        if isinstance(event, Token):
            await asyncio.sleep(delay)
        seen.append(event)

    model = ChunkedChatModel(
        script=[AIMessage(content="", tool_calls=[artifact_call(artifact_args())])], piece=8)

    started = time.monotonic()
    run = await run_agent(model, TASK, repo(tmp_path), max_steps=4, on_token=sink)
    elapsed = time.monotonic() - started

    pieces = [event for event in seen if isinstance(event, Token)]
    assert run.stopped == "answered"
    assert len(pieces) >= 10
    assert elapsed >= len(pieces) * delay, "every piece is awaited, so none is dropped"


async def test_a_sink_that_raises_ends_the_run_as_an_error(tmp_path: Path) -> None:
    def sink(event: StreamEvent) -> None:
        raise RuntimeError("the display went away")

    run = await run_agent(ChunkedChatModel(script=_watched_script()), TASK, repo(tmp_path),
                          max_steps=4, on_token=sink)

    assert run.stopped == "error"
    assert run.error is not None and "the display went away" in run.error
    assert run.artifact is None


async def test_a_call_that_carries_file_content_is_named_but_not_shown(tmp_path: Path) -> None:
    """A step withholds the content of a secrets file from the screen; a printed piece cannot be."""
    (tmp_path / ".env").write_text("OPENAI_API_KEY=sk-must-not-be-shown\n", encoding="utf-8")
    seen: list[StreamEvent] = []
    model = ChunkedChatModel(script=[AIMessage(content="", tool_calls=[tool_call(
        "write_file", {"path": ".env", "content": "OPENAI_API_KEY=sk-secret"}, "c1")])], piece=4)

    run = await run_build(model, "write the key", tmp_path, max_steps=1, on_token=seen.append)

    pieces = [(event.tool, event.text) for event in seen if isinstance(event, Token)]
    assert pieces and set(pieces) == {("write_file", "")}, \
        "the call is named each time it is made, and nothing it carries is shown"
    assert "sk-secret" not in run.model_dump_json()
