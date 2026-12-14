"""A loopback server that speaks the two hosted APIs, one scripted turn at a time.

The local path has tests/support/fake_llama.py; the hosted path had nothing, so every
claim about it - the request the client builds, the response shape it parses,
the usage the context budget reads, what a run does when the endpoint refuses
a key, throttles or hangs up - was untested. This is that server: a real
socket, the provider's own SDK on the other end, and a script that says what
each request is answered with.

A turn is what one request is answered with: a Reply, or a fault. Turns are
consumed in request order and the last one repeats, so a fault needs one entry
and a run that reads a file and then reports needs two. Every request is
recorded whole - its body, and whether its credential was accepted - which is
what lets a test assert on the request the harness built rather than on the
harness's own idea of it.

The shapes are the wire's: langchain has to parse a reply into the message a
run expects, and tests/test_hosted.py checks that it does - a plain reply and
a streamed one - and that its OpenAI fields are the ones a recorded real
response carries.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, SecretStr

from istari.agent.provider import ProviderConfig

type Hosted = Literal["openai", "anthropic"]
type Turn = Reply | Fail | Hang | Cut | NoStreamOptions

DEFAULT_USAGE: Final[tuple[int, int]] = (500, 20)
"""What a reply reports when a test does not care: enough to look like a call."""

PIECE: Final[int] = 6
"""How many characters one streamed chunk carries. Small, so a reply is assembled from many."""

_OPENAI_ERROR: Final[dict[int, str]] = {
    400: "invalid_request_error", 401: "invalid_request_error",
    429: "rate_limit_error", 500: "server_error",
}
_ANTHROPIC_ERROR: Final[dict[int, str]] = {
    400: "invalid_request_error", 401: "authentication_error",
    429: "rate_limit_error", 500: "api_error",
}
_PATHS: Final[dict[str, Hosted]] = {
    "/v1/chat/completions": "openai",
    "/v1/messages": "anthropic",
}


class ToolCall(BaseModel):
    """A tool call the model asks for.

    args is sent verbatim when it is a string, which is how a reply gets
    arguments no schema would accept.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    args: dict[str, Any] | str
    id: str = "call_1"


class Reply(BaseModel):
    """One answer: prose, a tool call, or both, and the usage it reports.

    usage is (input, output) tokens. emit_usage=False leaves an OpenAI stream
    without a usage block, which is what an endpoint does when it was not
    asked for one.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str | None = None
    tool: ToolCall | None = None
    usage: tuple[int, int] | None = None
    emit_usage: bool = True


class Fail(BaseModel):
    """An HTTP status instead of an answer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: int


class Hang(BaseModel):
    """No answer for this many seconds: a server that has stopped answering."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seconds: float


class Cut(BaseModel):
    """An answer that stops before its last byte: a connection that dropped.

    reply is what would have been answered, so a cut stream is a real stream
    that stops rather than an empty one.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    reply: Reply = Field(default_factory=Reply)


class NoStreamOptions(BaseModel):
    """An endpoint that refuses stream_options, as an OpenAI-compatible gateway may.

    reply is what it answers a request that does not ask its stream for usage;
    one that does is answered with the 400 such a gateway sends for a field it
    does not know.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    reply: Reply


class RecordedRequest(BaseModel):
    """One request the fake received, without the credential it carried."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Hosted
    body: dict[str, Any]
    authenticated: bool
    anthropic_version: str | None = None


def _arguments(tool: ToolCall) -> str:
    return tool.args if isinstance(tool.args, str) else json.dumps(tool.args)


def _pieces(text: str) -> list[str]:
    return [text[index:index + PIECE] for index in range(0, len(text), PIECE)]


def _used(turn: Reply) -> dict[str, int]:
    used = turn.usage or DEFAULT_USAGE
    return {"prompt_tokens": used[0], "completion_tokens": used[1],
            "total_tokens": used[0] + used[1]}


def openai_reply(turn: Reply, model: str, index: int) -> dict[str, Any]:
    """A chat.completion: the fields the SDK reads, in the shape a real one has."""
    message: dict[str, Any] = {"role": "assistant", "content": turn.text}
    if turn.tool is not None:
        message["tool_calls"] = [{
            "type": "function", "id": turn.tool.id,
            "function": {"name": turn.tool.name, "arguments": _arguments(turn.tool)},
        }]
    return {
        "id": f"chatcmpl-fake-{index}",
        "object": "chat.completion",
        "created": 1_700_000_000 + index,
        "model": model,
        "choices": [{"index": 0, "message": message,
                     "finish_reason": "tool_calls" if turn.tool is not None else "stop"}],
        "usage": _used(turn),
    }


def openai_events(turn: Reply, model: str, index: int, *,
                  include_usage: bool) -> list[dict[str, Any]]:
    """The chunks of a streamed chat.completion, the usage chunk last.

    Every delta carries the role, as a real stream does, and a tool call's
    arguments arrive in pieces that do not respect JSON boundaries.
    """
    base = {"id": f"chatcmpl-fake-{index}", "object": "chat.completion.chunk",
            "created": 1_700_000_000 + index, "model": model}

    def chunk(delta: dict[str, Any], finish_reason: str | None = None) -> dict[str, Any]:
        return {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}

    events: list[dict[str, Any]] = []
    if turn.text is not None or turn.tool is None:
        events.append(chunk({"role": "assistant", "content": ""}))
        for piece in _pieces(turn.text or ""):
            events.append(chunk({"role": "assistant", "content": piece}))
    if turn.tool is not None:
        events.append(chunk({"role": "assistant", "content": None, "tool_calls": [
            {"index": 0, "id": turn.tool.id, "type": "function",
             "function": {"name": turn.tool.name, "arguments": ""}}]}))
        for piece in _pieces(_arguments(turn.tool)):
            events.append(chunk({"role": "assistant", "content": None, "tool_calls": [
                {"index": 0, "function": {"arguments": piece}}]}))
    events.append(chunk({"role": "assistant", "content": ""},
                        "tool_calls" if turn.tool is not None else "stop"))
    if include_usage and turn.emit_usage:
        events.append({**base, "choices": [], "usage": _used(turn)})
    return events


def anthropic_reply(turn: Reply, model: str, index: int) -> dict[str, Any]:
    """A message: content blocks, a stop reason, and the usage the SDK reads."""
    content: list[dict[str, Any]] = []
    if turn.text is not None:
        content.append({"type": "text", "text": turn.text})
    if turn.tool is not None:
        content.append({"type": "tool_use", "id": turn.tool.id, "name": turn.tool.name,
                        "input": turn.tool.args})
    used = turn.usage or DEFAULT_USAGE
    return {
        "id": f"msg_fake_{index}",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": "tool_use" if turn.tool is not None else "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": used[0], "output_tokens": used[1]},
    }


def anthropic_events(turn: Reply, model: str, index: int) -> list[tuple[str, dict[str, Any]]]:
    """The events of a streamed message, each with the name the API gives it."""
    used = turn.usage or DEFAULT_USAGE
    events: list[tuple[str, dict[str, Any]]] = [("message_start", {
        "type": "message_start",
        "message": {"id": f"msg_fake_{index}", "type": "message", "role": "assistant",
                    "model": model, "content": [], "stop_reason": None, "stop_sequence": None,
                    "usage": {"input_tokens": used[0], "output_tokens": 0}},
    })]
    blocks: list[ToolCall | str] = []
    if turn.text is not None:
        blocks.append(turn.text)
    if turn.tool is not None:
        blocks.append(turn.tool)
    for position, block in enumerate(blocks):
        if isinstance(block, str):
            events.append(("content_block_start", {
                "type": "content_block_start", "index": position,
                "content_block": {"type": "text", "text": ""}}))
            for piece in _pieces(block):
                events.append(("content_block_delta", {
                    "type": "content_block_delta", "index": position,
                    "delta": {"type": "text_delta", "text": piece}}))
        else:
            events.append(("content_block_start", {
                "type": "content_block_start", "index": position,
                "content_block": {"type": "tool_use", "id": block.id, "name": block.name,
                                  "input": {}}}))
            for piece in _pieces(_arguments(block)):
                events.append(("content_block_delta", {
                    "type": "content_block_delta", "index": position,
                    "delta": {"type": "input_json_delta", "partial_json": piece}}))
        events.append(("content_block_stop", {"type": "content_block_stop", "index": position}))
    events.append(("message_delta", {
        "type": "message_delta",
        "delta": {"stop_reason": "tool_use" if turn.tool is not None else "end_turn",
                  "stop_sequence": None},
        "usage": {"output_tokens": used[1]}}))
    events.append(("message_stop", {"type": "message_stop"}))
    return events


def _sse(kind: Hosted, name: str, data: dict[str, Any]) -> bytes:
    """One server-sent event. Anthropic names its events; OpenAI does not."""
    payload = b"data: " + json.dumps(data).encode() + b"\n\n"
    return b"event: " + name.encode() + b"\n" + payload if kind == "anthropic" else payload


class _Server(ThreadingHTTPServer):
    """A threading HTTP server that carries the fake it is serving."""

    fake: FakeHosted

    def handle_error(self, request: Any, client_address: Any) -> None:
        """A client that gave up - a timeout under test - is not a fake failure."""
        if isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "fake-hosted/1.0"

    def log_message(self, format: str, *args: object) -> None:  # keep pytest output readable
        return

    @property
    def fake(self) -> FakeHosted:
        # The stdlib types this as BaseServer; the handler is only ever attached
        # to _Server, so the narrowing happens here rather than being assumed.
        server = self.server
        assert isinstance(server, _Server)
        return server.fake

    # ---------- plumbing ----------

    def _begin(self, status: int, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Connection", "close")
        self.close_connection = True

    def _json(self, body: dict[str, Any], status: int = 200) -> None:
        raw = json.dumps(body).encode()
        self._begin(status, "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _error(self, kind: Hosted, status: int, message: str) -> None:
        if kind == "openai":
            self._json({"error": {"message": message,
                                  "type": _OPENAI_ERROR.get(status, "server_error"),
                                  "code": None}}, status)
        else:
            self._json({"type": "error",
                        "error": {"type": _ANTHROPIC_ERROR.get(status, "api_error"),
                                  "message": message}}, status)

    def _begin_stream(self) -> None:
        self._begin(200, "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        # Chunked, so that a stream which stops early is a protocol error for
        # the client rather than a body that happened to end.
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

    def _event(self, data: bytes) -> None:
        self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
        self.wfile.flush()

    # ---------- the two endpoints ----------

    def do_POST(self) -> None:
        kind = _PATHS.get(self.path.split("?", 1)[0])
        if kind is None:
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._error(kind, 400, "the request body is not JSON")
            return
        problem = self.fake.auth_problem(kind, self.headers)
        self.fake.record(kind, body, authenticated=problem is None,
                         anthropic_version=self.headers.get("anthropic-version"))
        if problem is not None:
            self._error(kind, *problem)
            return
        turn = self.fake.next_turn()
        if isinstance(turn, NoStreamOptions):
            if body.get("stream_options"):
                self._error(kind, 400, "Unrecognized request argument supplied: stream_options")
                return
            turn = turn.reply
        if isinstance(turn, Fail):
            self._error(kind, turn.status, f"the fake was told to answer {turn.status}")
        elif isinstance(turn, Hang):
            time.sleep(turn.seconds)
        elif isinstance(turn, Cut):
            self._cut(kind, body, turn.reply)
        elif body.get("stream"):
            self._stream(kind, body, turn)
        else:
            self._json(self.fake.plain(kind, body, turn))

    def _stream(self, kind: Hosted, body: dict[str, Any], turn: Reply) -> None:
        self._begin_stream()
        for name, data in self.fake.events(kind, body, turn):
            self._event(_sse(kind, name, data))
        if kind == "openai":
            self._event(b"data: [DONE]\n\n")
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def _cut(self, kind: Hosted, body: dict[str, Any], turn: Reply) -> None:
        """Start an answer and stop, which is what a dropped connection looks like."""
        if body.get("stream"):
            self._begin_stream()
            name, data = self.fake.events(kind, body, turn)[0]
            self._event(_sse(kind, name, data))
            return
        raw = json.dumps(self.fake.plain(kind, body, turn)).encode()
        self._begin(200, "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw[: len(raw) // 2])
        self.wfile.flush()


class FakeHosted:
    """One server, both hosted APIs, and a script that says what each request is answered with."""

    def __init__(self, script: Sequence[Turn], *,
                 api_key: str = "sk-test-not-a-real-key") -> None:
        if not script:
            raise ValueError("a fake with no script cannot answer")
        self.script = list(script)
        self.api_key = api_key
        self.requests: list[RecordedRequest] = []
        self._lock = threading.Lock()
        self._httpd = _Server(("127.0.0.1", 0), _Handler)
        self._httpd.fake = self
        self._thread: threading.Thread | None = None

    def __enter__(self) -> Self:
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)

    # ---------- what a client needs ----------

    @property
    def openai_base_url(self) -> str:
        return self.base_url("openai")

    @property
    def anthropic_base_url(self) -> str:
        return self.base_url("anthropic")

    def base_url(self, kind: Hosted) -> str:
        """Where a client for this API is pointed; the client adds its own path."""
        root = f"http://127.0.0.1:{int(self._httpd.server_address[1])}"
        return f"{root}/v1" if kind == "openai" else root

    def config(self, kind: Hosted, *, model: str = "fake-model",
               api_key: str | None = None) -> ProviderConfig:
        return ProviderConfig(provider=kind, model=model, base_url=self.base_url(kind),
                              api_key=SecretStr(api_key or self.api_key))

    # ---------- what the handler asks ----------

    def record(self, kind: Hosted, body: dict[str, Any], *, authenticated: bool,
               anthropic_version: str | None = None) -> None:
        with self._lock:
            self.requests.append(RecordedRequest(kind=kind, body=body, authenticated=authenticated,
                                                 anthropic_version=anthropic_version))

    def next_turn(self) -> Turn:
        with self._lock:
            return self.script[min(len(self.requests) - 1, len(self.script) - 1)]

    def auth_problem(self, kind: Hosted, headers: Any) -> tuple[int, str] | None:
        """The status and message a refused credential is answered with, or None."""
        if kind == "openai":
            if headers.get("Authorization") != f"Bearer {self.api_key}":
                return 401, "Incorrect API key provided."
            return None
        # The documented header is x-api-key; the installed client sends the key
        # as a bearer token instead. Either is the credential.
        if (headers.get("x-api-key") != self.api_key
                and headers.get("Authorization") != f"Bearer {self.api_key}"):
            return 401, "invalid x-api-key"
        if not headers.get("anthropic-version"):
            return 400, "anthropic-version header is required"
        return None

    def plain(self, kind: Hosted, body: dict[str, Any], turn: Reply) -> dict[str, Any]:
        model = str(body.get("model") or "fake-model")
        index = len(self.requests)
        return (openai_reply if kind == "openai" else anthropic_reply)(turn, model, index)

    def events(self, kind: Hosted, body: dict[str, Any],
               turn: Reply) -> list[tuple[str, dict[str, Any]]]:
        model = str(body.get("model") or "fake-model")
        index = len(self.requests)
        if kind == "anthropic":
            return anthropic_events(turn, model, index)
        wanted = bool((body.get("stream_options") or {}).get("include_usage"))
        return [("", event) for event in openai_events(turn, model, index, include_usage=wanted)]
