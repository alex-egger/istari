"""Model output as it is produced: a second sink, for a screen and never for a record.

A step is derived from a whole message, after the model call that produced it
has finished. Nothing exists to show while the call is in flight, and a cold
prefill is twenty seconds of nothing. This module is what fills the gap: a
notice that a model call has started, the pieces of its output as they arrive,
and a notice that it has finished.

In this harness the answer is a tool call rather than prose - the report is the
Artifact tool call - so most pieces are fragments of a tool's arguments, and a
sink that showed only text would look empty. The piece that opens a call
carries the tool's name, so a screen can say what is being called before the
arguments exist.

Two rules keep a sink safe to point at a terminal. Nothing here is recorded:
the steps, the journal, the trajectory and the verdict are built from the same
whole messages as before. And the arguments of a call that carries file content
are not shown as they arrive - a step withholds the content of a secrets file
from the screen, and a piece that has been printed cannot be withheld. The step
shows that call, redacted, once it is complete.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Awaitable, Callable
from typing import Annotated, Any, Literal

from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    ModelRequest,
    ModelResponse,
    ResponseT,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langgraph.typing import ContextT
from pydantic import BaseModel, ConfigDict, Field

from .provider import refuses_stream_options, without_stream_usage


class CallStarted(BaseModel):
    """A model call has started. Nothing it will produce exists yet."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["start"] = "start"


class Token(BaseModel):
    """One piece of what a model produced, as it arrived.

    tool is the name of the tool whose call this piece opens, and is None on
    every piece after it. index identifies the call within the message the
    pieces add up to, so a sink can tell two calls in one message apart.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["token"] = "token"
    text: str
    tool: str | None = None
    index: int = 0


class CallFinished(BaseModel):
    """The model call is over, whether it produced anything or not."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["finish"] = "finish"


type StreamEvent = Annotated[CallStarted | Token | CallFinished, Field(discriminator="kind")]
TokenSink = Callable[[StreamEvent], Awaitable[None] | None]


async def emit[T](sink: Callable[[T], Awaitable[None] | None] | None, value: T) -> None:
    """Hand one value to a sink, which may be a plain function or a coroutine one.

    Awaited in full: a slow sink slows the run rather than dropping what it was
    given, and a sink that raises is a failure of the run's caller. Every sink a
    run reports through - steps and tokens, here and in the harness - goes
    through this one function.
    """
    if sink is None:
        return
    result = sink(value)
    if inspect.isawaitable(result):
        await result


def _prose(content: object) -> str:
    """The text in a chunk's content: a string, or the text blocks of a list.

    The other blocks are not prose. A tool call's arguments arrive as tool call
    chunks, and a thinking block is the model's own reasoning rather than
    anything a reader asked for.
    """
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return "".join(block if isinstance(block, str) else str(block.get("text") or "")
                   for block in content
                   if isinstance(block, str)
                   or (isinstance(block, dict) and block.get("type") == "text"))


def _calls(chunk: BaseMessage) -> list[dict[str, Any]]:
    """The tool call pieces a chunk carries.

    A model that streams sends them as they are produced. One that does not
    answers in a single piece, and a sink is shown that piece rather than
    nothing.
    """
    streamed = getattr(chunk, "tool_call_chunks", None)
    if streamed is not None:
        return list(streamed)
    return [{"name": call.get("name"), "args": call.get("args"), "index": index}
            for index, call in enumerate(getattr(chunk, "tool_calls", None) or [])]


def pieces(chunk: BaseMessage, named: dict[int, str],
           held: frozenset[str] = frozenset()) -> list[Token]:
    """The tokens one chunk of a model's output carries.

    named maps the call indexes this model call has opened to the tool each
    named, and is updated here: a name is sent once, with the piece that first
    carries it. held names the tools whose arguments are never shown as they
    arrive; for those the opening piece is the whole of what a sink is given.
    """
    out: list[Token] = []
    text = _prose(chunk.content)
    if text:
        out.append(Token(text=text))
    for raw in _calls(chunk):
        index = int(raw.get("index") or 0)
        name = raw.get("name")
        opens = bool(name) and index not in named
        if opens:
            named[index] = str(name)
        args = raw.get("args")
        text = args if isinstance(args, str) else "" if args is None else json.dumps(args)
        if named.get(index) in held:
            text = ""
        if opens or text:
            out.append(Token(text=text, tool=str(name) if opens else None, index=index))
    return out


class ModelCallMiddleware(AgentMiddleware[AgentState[Any], ContextT, ResponseT]):
    """Tells a sink when a model call starts, and when it is over.

    wrap_model_call rather than before_model: the notice is given at the moment
    the request is about to go out, and no node is added to the graph, so a run
    with a sink takes the same supersteps - and the same backstop - as a run
    without one.
    """

    def __init__(self, sink: TokenSink) -> None:
        super().__init__()
        self._sink = sink

    async def awrap_model_call(
        self,
        request: ModelRequest[ContextT],
        handler: Callable[[ModelRequest[ContextT]], Awaitable[ModelResponse[ResponseT]]],
    ) -> ModelResponse[ResponseT]:
        await emit(self._sink, CallStarted())
        try:
            return await handler(request)
        finally:
            await emit(self._sink, CallFinished())


class StreamUsageMiddleware(AgentMiddleware[AgentState[Any], ContextT, ResponseT]):
    """Asks a stream for its usage once, and not again once an endpoint has refused.

    OpenAI reports usage in a stream only when stream_options asks for it. An
    OpenAI-compatible gateway may refuse a field it does not know with a 400,
    and the call has produced nothing by then, so it is made again without the
    field - and every later call in this run goes straight to that. The budget
    is told nothing either way, and works on its estimate.
    """

    def __init__(self) -> None:
        super().__init__()
        self._quiet: BaseChatModel | None = None

    async def awrap_model_call(
        self,
        request: ModelRequest[ContextT],
        handler: Callable[[ModelRequest[ContextT]], Awaitable[ModelResponse[ResponseT]]],
    ) -> ModelResponse[ResponseT]:
        if self._quiet is None:
            try:
                return await handler(request)
            except Exception as exc:  # noqa: BLE001 - re-raised unless it is the one refusal
                quiet = without_stream_usage(request.model)
                if quiet is None or not refuses_stream_options(exc):
                    raise
                self._quiet = quiet
        return await handler(request.override(model=self._quiet))
