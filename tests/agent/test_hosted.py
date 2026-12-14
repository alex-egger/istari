"""The hosted path, against a server that speaks both hosted APIs.

The model is a langchain chat model, built the way the harness builds it and
pointed at tests/support/fake_hosted.py over a real socket; the loop, the tools
and the validator are the real ones. What is under test is everything a
scripted model cannot show: the request the client builds, the response shape
langchain parses, the usage the context budget reads, and what a run does when
the endpoint refuses a key, throttles, stalls or hangs up.

ISTARI_LIVE=1 asks the same question of a real provider, with the credentials
in .env.toml, against a scratch repository rather than this checkout.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_openai import ChatOpenAI

from istari import envfile
from istari.agent import cli as agent_cli
from istari.agent.provider import build_model, resolve_config, without_stream_usage
from istari.agent.react import run_agent
from istari.agent.record import RunRecord
from istari.agent.schema import Artifact, LimitStep, ToolResultStep
from istari.agent.stream import StreamEvent, Token
from istari.agent.validate import validate_artifact
from istari.results import read_records, results_path
from istari.tools import repo_tools
from tests.support import FIXTURES
from tests.support.fake_hosted import (
    Cut,
    Fail,
    FakeHosted,
    Hang,
    Hosted,
    NoStreamOptions,
    Reply,
    ToolCall,
    openai_events,
    openai_reply,
)

HOSTED: tuple[Hosted, ...] = ("openai", "anthropic")
LIVE = os.environ.get("ISTARI_LIVE") == "1"
TASK = "what does notes.md say?"


def _repo(tmp_path: Path) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "notes.md").write_text("the answer is 42\n", encoding="utf-8")
    return tmp_path


def _read() -> ToolCall:
    return ToolCall(name="read_file", args={"path": "notes.md"}, id="call_read")


def _report() -> ToolCall:
    return ToolCall(name="Artifact", id="call_report", args={
        "summary": "The file says the answer is 42.",
        "files_touched": ["notes.md"], "risks": [], "confidence": 0.9})


def _results(run: Any, name: str) -> list[ToolResultStep]:
    return [step for step in run.steps
            if isinstance(step, ToolResultStep) and step.name == name]


def _calls(message: AIMessage) -> list[tuple[str, dict[str, Any], str | None]]:
    return [(call["name"], call["args"], call["id"]) for call in message.tool_calls]


def _assemble(chunks: Iterator[AIMessageChunk]) -> AIMessageChunk:
    """The message a stream adds up to, the way a caller of stream() builds it."""
    out = next(chunks)
    for chunk in chunks:
        out = out + chunk
    return out


def _shape(value: Any, prefix: str = "") -> set[str]:
    """Every key path in a JSON value, with the type found there."""
    if isinstance(value, dict):
        found = {f"{prefix}:object"} if prefix else set()
        for key, item in value.items():
            found |= _shape(item, f"{prefix}.{key}" if prefix else key)
        return found
    if isinstance(value, list):
        found = {f"{prefix}:array"} if prefix else set()
        for item in value:
            found |= _shape(item, f"{prefix}[]")
        return found
    if value is None:
        return {f"{prefix}:null"}
    if isinstance(value, bool):
        return {f"{prefix}:boolean"}
    if isinstance(value, int | float):
        return {f"{prefix}:number"}
    return {f"{prefix}:string"}


# ---------- a run, end to end ----------

@pytest.mark.parametrize("provider", HOSTED)
async def test_a_hosted_run_reads_a_file_and_reports(provider: Hosted, tmp_path: Path) -> None:
    with FakeHosted([Reply(tool=_read()), Reply(tool=_report())]) as fake:
        run = await run_agent(build_model(fake.config(provider)), TASK, _repo(tmp_path),
                              max_steps=4)

    assert run.stopped == "answered", run.error
    assert isinstance(run.artifact, Artifact)
    assert run.artifact.files_touched == ["notes.md"]
    assert validate_artifact(run.artifact, tmp_path, steps=run.steps).passed
    assert [request.kind for request in fake.requests] == [provider, provider]


# ---------- the request the harness builds ----------

async def test_the_openai_request_is_one_the_api_accepts(tmp_path: Path) -> None:
    with FakeHosted([Reply(tool=_read()), Reply(tool=_report())]) as fake:
        await run_agent(build_model(fake.config("openai")), TASK, _repo(tmp_path), max_steps=4)

    first, second = (request.body for request in fake.requests)
    assert [message["role"] for message in first["messages"]] == ["system", "user"]
    assert "repository investigator" in first["messages"][0]["content"]
    assert first["messages"][1]["content"] == TASK
    assert {tool["function"]["name"] for tool in first["tools"]} == {
        "list_dir", "read_file", "search", "Artifact"}
    schema = next(tool["function"]["parameters"] for tool in first["tools"]
                  if tool["function"]["name"] == "Artifact")
    assert schema["properties"]["files_touched"]["type"] == "array"
    assert first["temperature"] == 0.0
    assert first.get("max_completion_tokens", first.get("max_tokens")) == 1024
    assert first["tool_choice"] == "required", "the report is a tool call, so a turn must make one"
    assert not first.get("stream")
    assert "stream_options" not in first, "asking a stream for usage changes nothing that does not stream"
    # The second request carries the result of the first call, under the id it was made with.
    assert [message["role"] for message in second["messages"]] == [
        "system", "user", "assistant", "tool"]
    assert second["messages"][-1]["tool_call_id"] == "call_read"
    assert "the answer is 42" in second["messages"][-1]["content"]


async def test_the_anthropic_request_is_one_the_api_accepts(tmp_path: Path) -> None:
    with FakeHosted([Reply(tool=_read()), Reply(tool=_report())]) as fake:
        await run_agent(build_model(fake.config("anthropic")), TASK, _repo(tmp_path), max_steps=4)

    assert fake.requests[0].anthropic_version, "the API versions itself per request"
    first, second = (request.body for request in fake.requests)
    assert "repository investigator" in first["system"]
    assert first["messages"] == [{"role": "user", "content": TASK}]
    assert {tool["name"] for tool in first["tools"]} == {
        "list_dir", "read_file", "search", "Artifact"}
    assert all("input_schema" in tool for tool in first["tools"])
    assert first["max_tokens"] == 1024, "the API requires a cap on what one call may produce"
    assert first["temperature"] == 0.0
    assert first["tool_choice"] == {"type": "any"}
    assert [message["role"] for message in second["messages"]] == ["user", "assistant", "user"]
    result = second["messages"][-1]["content"][0]
    assert result["type"] == "tool_result"
    assert result["tool_use_id"] == "call_read"
    assert "the answer is 42" in result["content"]


# ---------- usage ----------

@pytest.mark.parametrize("provider", HOSTED)
async def test_reported_usage_reaches_the_context_budget(provider: Hosted, tmp_path: Path) -> None:
    """A slot that is nearly full refuses the next read, on a hosted endpoint too."""
    with FakeHosted([Reply(tool=_read(), usage=(7000, 20)), Reply(tool=_report())]) as fake:
        run = await run_agent(build_model(fake.config(provider)), TASK, _repo(tmp_path),
                              max_steps=4, ctx_per_slot=8192)

    notes = [step.detail for step in run.steps if isinstance(step, LimitStep)]
    assert any("Context budget spent" in detail for detail in notes)
    assert not _results(run, "read_file"), "the refused read never ran"
    assert run.stopped == "answered", "the run reports what it has"


def test_a_stream_reports_usage_only_when_it_is_asked_for() -> None:
    """The context budget reads usage; a stream without it has nothing to read."""
    # Three turns for three requests: the script is consumed in order.
    turn = Reply(tool=_read(), usage=(321, 12))
    with FakeHosted([turn, turn, turn.model_copy(update={"emit_usage": False})]) as fake:
        model = build_model(fake.config("openai"))
        assert isinstance(model, ChatOpenAI)
        unasked = without_stream_usage(model)
        assert unasked is not None, "the model the harness builds asks its streams for usage"
        quiet = _assemble(unasked.stream(TASK))
        loud = _assemble(model.stream(TASK))
        silent = _assemble(unasked.stream(TASK))

    assert quiet.usage_metadata is None
    assert loud.usage_metadata is not None
    assert loud.usage_metadata["input_tokens"] == 321
    assert silent.usage_metadata is None, "an endpoint that ignores the request reports nothing"
    assert "stream_options" not in fake.requests[0].body
    assert fake.requests[1].body["stream_options"] == {"include_usage": True}


# ---------- a run that is watched ----------

@pytest.mark.parametrize("provider", HOSTED)
async def test_a_watched_run_is_the_run_nobody_watched(provider: Hosted, tmp_path: Path) -> None:
    seen: list[StreamEvent] = []
    with FakeHosted([Reply(tool=_read()), Reply(tool=_report())]) as fake:
        plain = await run_agent(build_model(fake.config(provider)), TASK, _repo(tmp_path / "plain"),
                                max_steps=4)
    with FakeHosted([Reply(tool=_read()), Reply(tool=_report())]) as fake:
        watched = await run_agent(build_model(fake.config(provider)), TASK,
                                  _repo(tmp_path / "watched"), max_steps=4, on_token=seen.append)

    assert watched.steps == plain.steps
    assert watched.artifact == plain.artifact
    assert all(request.body.get("stream") for request in fake.requests), \
        "a sink makes the run a streamed one"
    if provider == "openai":
        assert all(request.body["stream_options"] == {"include_usage": True}
                   for request in fake.requests)
    text = "".join(event.text for event in seen if isinstance(event, Token))
    assert "notes.md" in text and "the answer is 42" in text


async def test_a_watched_run_still_reports_the_usage_the_budget_reads(tmp_path: Path) -> None:
    with FakeHosted([Reply(tool=_read(), usage=(7000, 20)), Reply(tool=_report())]) as fake:
        run = await run_agent(build_model(fake.config("openai")), TASK, _repo(tmp_path),
                              max_steps=4, ctx_per_slot=8192, on_token=lambda event: None)

    notes = [step.detail for step in run.steps if isinstance(step, LimitStep)]
    assert any("Context budget spent" in detail and "estimated" not in detail for detail in notes)
    assert not _results(run, "read_file")
    assert run.stopped == "answered"


async def test_an_endpoint_that_ignores_stream_options_leaves_the_budget_on_its_estimate(
        tmp_path: Path) -> None:
    """It was asked for usage and sent none, so the budget measures the transcript instead."""
    long_task = TASK + " " + "x" * 6000
    turn = Reply(tool=_read(), usage=(500, 20))

    with FakeHosted([turn.model_copy(update={"emit_usage": False}), Reply(tool=_report())]) as fake:
        estimated = await run_agent(build_model(fake.config("openai")), long_task, _repo(tmp_path),
                                    max_steps=4, ctx_per_slot=4096, on_token=lambda event: None)

    notes = [step.detail for step in estimated.steps if isinstance(step, LimitStep)]
    assert any("Context budget spent" in detail and "estimated" in detail for detail in notes)
    assert not _results(estimated, "read_file"), "the estimate says the slot cannot hold the result"

    with FakeHosted([turn, Reply(tool=_report())]) as fake:
        reported = await run_agent(build_model(fake.config("openai")), long_task, _repo(tmp_path),
                                   max_steps=4, ctx_per_slot=4096, on_token=lambda event: None)

    assert not [step for step in reported.steps if isinstance(step, LimitStep)], \
        "the same call, reporting 500 tokens of a 4,096 slot, is not refused"
    assert _results(reported, "read_file")


async def test_a_gateway_that_refuses_stream_options_is_asked_for_it_once(tmp_path: Path) -> None:
    # Three turns for three requests: the refused one is a request, and is answered in order.
    read, report = Reply(tool=_read()), Reply(tool=_report())
    with FakeHosted([NoStreamOptions(reply=read), NoStreamOptions(reply=read),
                     NoStreamOptions(reply=report)]) as fake:
        run = await run_agent(build_model(fake.config("openai")), TASK, _repo(tmp_path),
                              max_steps=4, on_token=lambda event: None)

    assert run.stopped == "answered", run.error
    asked = [bool(request.body.get("stream_options")) for request in fake.requests]
    assert asked == [True, False, False], "refused once, and then the run stops asking"


# ---------- what an endpoint can do to a run ----------

@pytest.mark.parametrize("provider", HOSTED)
async def test_a_refused_key_ends_the_run_as_an_error(provider: Hosted, tmp_path: Path) -> None:
    with FakeHosted([Reply(tool=_report())]) as fake:
        model = build_model(fake.config(provider, api_key="sk-wrong"))
        run = await run_agent(model, TASK, _repo(tmp_path), max_steps=4)

    assert run.stopped == "error"
    assert "401" in (run.error or "")
    assert not fake.requests[0].authenticated
    assert len(fake.requests) == 1, "a refused key is not retried"


@pytest.mark.parametrize("provider", HOSTED)
@pytest.mark.parametrize("status", [429, 500])
async def test_a_throttled_or_failing_endpoint_is_retried_and_then_fails(
        provider: Hosted, status: int, tmp_path: Path) -> None:
    with FakeHosted([Fail(status=status)]) as fake:
        model = build_model(fake.config(provider), max_retries=1)
        run = await run_agent(model, TASK, _repo(tmp_path), max_steps=4)

    assert run.stopped == "error"
    assert str(status) in (run.error or "")
    assert len(fake.requests) == 2, "one attempt and the one retry it was given"


@pytest.mark.parametrize("provider", HOSTED)
async def test_an_answer_that_stops_mid_body_is_an_error_not_a_hang(
        provider: Hosted, tmp_path: Path) -> None:
    with FakeHosted([Cut()]) as fake:
        model = build_model(fake.config(provider), max_retries=0)
        run = await run_agent(model, TASK, _repo(tmp_path), max_steps=4)

    assert run.stopped == "error"
    assert "onnection" in (run.error or "")
    assert len(fake.requests) == 1


@pytest.mark.parametrize("provider", HOSTED)
async def test_an_endpoint_that_never_answers_times_out(provider: Hosted, tmp_path: Path) -> None:
    with FakeHosted([Hang(seconds=1.0)]) as fake:
        model = build_model(fake.config(provider), timeout_s=0.2, max_retries=0)
        run = await run_agent(model, TASK, _repo(tmp_path), max_steps=4)

    assert run.stopped == "error"
    assert "timed out" in (run.error or "").lower()
    assert len(fake.requests) == 1


async def test_arguments_that_are_not_json_do_not_end_the_run(tmp_path: Path) -> None:
    """Truncated arguments - what a max_tokens cut looks like - are not a crash.

    langchain marks the call invalid instead of running it, the agent's turn
    ends there, and the fallback reporter asks for the report over the
    transcript.
    """
    broken = ToolCall(name="read_file", args='{"path": "notes.md"', id="call_read")
    with FakeHosted([Reply(tool=broken), Reply(tool=_report())]) as fake:
        run = await run_agent(build_model(fake.config("openai")), TASK, _repo(tmp_path),
                              max_steps=4)

    assert run.stopped == "answered", run.error
    assert run.artifact is not None
    assert not _results(run, "read_file"), "an invalid call is not run"
    assert len(fake.requests) == 2, "the report over the transcript is the second call"


@pytest.mark.parametrize("provider", HOSTED)
async def test_arguments_of_the_wrong_type_come_back_as_an_error_the_model_can_read(
        provider: Hosted, tmp_path: Path) -> None:
    with FakeHosted([Reply(tool=ToolCall(name="read_file", args={"path": 42})),
                     Reply(tool=_report())]) as fake:
        run = await run_agent(build_model(fake.config(provider)), TASK, _repo(tmp_path),
                              max_steps=4)

    results = _results(run, "read_file")
    assert len(results) == 1
    assert "Input should be a valid string" in results[0].content
    assert run.stopped == "answered", "the model is told, and gets another turn"


@pytest.mark.filterwarnings("ignore::UserWarning")
async def test_a_tool_call_that_is_not_an_object_ends_an_anthropic_run_as_an_error(
        tmp_path: Path) -> None:
    """The API says input is an object; a gateway that sends a string breaks the contract.

    langchain cannot build a message from it. The run ends as an error that
    names the validation failure, rather than raising out of the harness.
    """
    with FakeHosted([Reply(tool=ToolCall(name="read_file", args='{"path": "notes.md"'))]) as fake:
        run = await run_agent(build_model(fake.config("anthropic")), TASK, _repo(tmp_path),
                              max_steps=4)

    assert run.stopped == "error"
    assert "ValidationError" in (run.error or "")


# ---------- the front end ----------

def test_the_front_end_reaches_a_verdict_against_a_fake_endpoint(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    """A whole run through the CLI: no key of anyone's, no network beyond the socket."""
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key")
    root = _repo(tmp_path / "repo")

    with FakeHosted([Reply(tool=_read()), Reply(tool=_report())]) as fake:
        code = agent_cli.main(["ask", TASK, "--root", str(root), "--provider", "openai",
                               "--model", "fake-model", "--base-url", fake.openai_base_url,
                               "--trajectory"])

    assert code == 0
    assert "verdict: PASS" in capsys.readouterr().out
    records = read_records(results_path("agent-openai-fake-model.jsonl"), RunRecord)
    assert [record.task for record in records] == [TASK]
    assert fake.requests[0].authenticated


# ---------- the fake itself ----------

@pytest.mark.parametrize("provider", HOSTED)
def test_a_streamed_reply_assembles_the_message_a_plain_one_returns(
        provider: Hosted, tmp_path: Path) -> None:
    """How a reply arrives changes nothing about it: the basis for a token sink."""
    with FakeHosted([Reply(tool=_read())]) as fake:
        bound = build_model(fake.config(provider)).bind_tools(repo_tools(_repo(tmp_path)))
        # A chat model's stream yields chunks, whatever the Runnable's type says.
        plain = bound.invoke(TASK)
        streamed = _assemble(cast(Iterator[AIMessageChunk], bound.stream(TASK)))

    assert _calls(plain) == _calls(streamed) == [("read_file", {"path": "notes.md"}, "call_read")]


def test_the_fake_replies_have_the_shape_of_a_recorded_one() -> None:
    """Every field the fake sends exists in a real response, with the same type.

    A fake drifts from the API it stands in for, and a field it invents is one
    no real endpoint is obliged to send. The fixtures are one plain and one
    streamed response recorded from an OpenAI-compatible gateway.
    """
    recorded = json.loads((FIXTURES / "openai-chat-completion.json").read_text(encoding="utf-8"))
    assert _shape(openai_reply(Reply(tool=_read()), "fake-model", 1)) <= _shape(recorded)

    lines = (FIXTURES / "openai-chat-completion-stream.txt").read_text(encoding="utf-8").splitlines()
    chunks = [json.loads(line[6:]) for line in lines
              if line.startswith("data: ") and line[6:] != "[DONE]"]
    shapes = [_shape(chunk) for chunk in chunks]
    for event in openai_events(Reply(tool=_read()), "fake-model", 1, include_usage=True):
        assert any(_shape(event) <= shape for shape in shapes)


# ---------- once, against a real provider ----------

@pytest.mark.skipif(not LIVE, reason="set ISTARI_LIVE=1 to ask a real provider one question")
@pytest.mark.parametrize("provider", HOSTED)
async def test_live_a_real_provider_answers_one_question(provider: Hosted, tmp_path: Path) -> None:
    """The hosted path, end to end: the fake proves the shape, this proves the endpoint.

    The credentials come from .env.toml, which the suite otherwise switches
    off, and the repository is a scratch one, so nothing of this checkout is
    sent. The provider's model is named by OPENAI_MODEL or ANTHROPIC_MODEL.

    The question is asked twice, once unwatched and once with a token sink: a
    real model is not deterministic, so the two runs are not compared, but both
    have to answer and the watched one has to have been shown its output.
    """
    envfile.load(envfile.REPO_ROOT / envfile.DEFAULT_NAME)
    try:
        config = resolve_config(provider)
    except ValueError as exc:
        pytest.skip(str(exc))

    seen: list[StreamEvent] = []
    for name, sink in (("plain", None), ("watched", seen.append)):
        root = _repo(tmp_path / name)
        run = await run_agent(build_model(config), TASK, root, max_steps=8,
                              ctx_per_slot=8192, on_token=sink)

        assert run.stopped == "answered", run.error
        assert run.artifact is not None
        assert validate_artifact(run.artifact, root, steps=run.steps).passed

    assert [event.kind for event in seen].count("start") >= 1
    assert any(isinstance(event, Token) for event in seen), "a watched run is shown its output"
