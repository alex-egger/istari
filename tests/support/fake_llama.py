"""A loopback OpenAI-compatible server whose timings are known exactly.

run_cell never touches LlamaServer.proc - it reads server.cfg and calls
server.rss_bytes() - so a double needs no subprocess and no weights. It does
need a real socket: the point is to exercise the harness's own httpx client,
SSE parser and aggregation rather than mock them away. The defects this file
exists to catch (queue-wait leaking into TTFT, warm-up leaking into the score,
a missing usage block reading as zero throughput) all live in that glue.

Every timing here is ground truth. tok_s is the per-stream decode rate the fake
holds, prefill_s is the delay before the first content delta, and slots is how
many streams it will serve at once. What the harness reports can therefore be
checked against arithmetic instead of against itself. Deltas are emitted
against absolute deadlines, so the fake holds those rates whatever the
scheduler does.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Self

import httpx

from istari.bench.server import ServerConfig


def sse(obj: dict) -> bytes:
    return b"data: " + json.dumps(obj).encode() + b"\n\n"


def _weather_call() -> dict:
    return {
        "id": "call_1",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city": "Lisbon"}'},
    }


class _Server(ThreadingHTTPServer):
    """A threading HTTP server that carries the fake it is serving."""

    fake: FakeLlama

    def handle_error(self, request: Any, client_address: Any) -> None:
        """A client that gave up - a timeout under test - is not a fake failure."""
        if isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "fake-llama/1.0"

    def log_message(self, format: str, *args: object) -> None:  # keep pytest output readable
        return

    @property
    def fake(self) -> FakeLlama:
        # The stdlib types this as BaseServer; the handler is only ever attached
        # to _Server, so the narrowing happens here rather than being assumed.
        server = self.server
        assert isinstance(server, _Server)
        return server.fake

    # ---------- plumbing ----------

    def _json(self, body: bytes, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/props":
            self._json(json.dumps(self.fake.props_payload()).encode())
        elif self.path == "/health":
            self._json(b'{"status": "ok"}')
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length") or 0)
        payload = json.loads(self.rfile.read(length) or b"{}")
        self.fake.record(payload)
        if self.fake.hang_s:
            time.sleep(self.fake.hang_s)  # a server that has stopped answering
        if self.fake.fail_status:
            self.send_error(self.fake.fail_status)
            return
        if payload.get("stream"):
            self._stream(payload)
        else:
            self._json(json.dumps(self.fake.completion(payload)).encode())

    @staticmethod
    def _sleep_until(deadline: float) -> None:
        """Sleep to an absolute deadline, so overshoot cannot accumulate."""
        remaining = deadline - time.perf_counter()
        if remaining > 0:
            time.sleep(remaining)

    # ---------- the streaming path run_cell measures ----------

    def _stream(self, payload: dict) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        tokens = int(payload.get("max_tokens") or self.fake.tokens)
        key = "reasoning_content" if self.fake.stream_mode == "reasoning" else "content"
        with self.fake.slot():  # models -np: past the slot count, streams queue
            # Absolute deadlines, not relative sleeps: 40 sleeps of 2ms each
            # accumulate scheduler overshoot and quietly inflate wall time,
            # which is how a correct harness starts failing on a busy runner.
            started = time.perf_counter()
            self._sleep_until(started + self.fake.prefill_s)
            # An empty delta first, so TTFT is measured from real content.
            self.wfile.write(sse({"choices": [{"delta": {}}]}))
            self.wfile.flush()
            first = time.perf_counter()
            for index in range(tokens):
                self._sleep_until(first + (index + 1) / self.fake.tok_s)
                self.wfile.write(sse({"choices": [{"delta": {key: "x"}}]}))
                self.wfile.flush()
            if self.fake.emit_usage:
                self.wfile.write(sse({"choices": [], "usage": {
                    "prompt_tokens": self.fake.prompt_tokens,
                    "completion_tokens": tokens,
                    "prompt_tokens_details": {"cached_tokens": self.fake.cached_tokens},
                }}))
                self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class FakeLlama:
    """Stands in for LlamaServer: same surface run_cell and the CLI use."""

    def __init__(self, *, slots: int = 1, tok_s: float = 500.0, prefill_s: float = 0.05,
                 tokens: int = 40, prompt_tokens: int = 2700, emit_usage: bool = True,
                 tool_mode: str = "sane", fail_status: int = 0, rss_gb: float = 4.0,
                 threads: int = 12, ctx_per_slot: int = 4096,
                 stream_mode: str = "content", cached_tokens: int = 0,
                 hang_s: float = 0.0) -> None:
        self.slots = slots
        self.tok_s = tok_s
        self.prefill_s = prefill_s
        self.tokens = tokens
        self.prompt_tokens = prompt_tokens
        self.emit_usage = emit_usage
        self.tool_mode = tool_mode
        self.fail_status = fail_status
        self.hang_s = hang_s
        self.rss_gb = rss_gb
        # "reasoning" reproduces a model that thinks and never emits content,
        # which is what LFM2.5 does under this workload.
        self.stream_mode = stream_mode
        self.cached_tokens = cached_tokens
        self.requests: list[dict] = []
        self._lock = threading.Lock()
        self._sem = threading.Semaphore(slots)
        self._httpd = _Server(("127.0.0.1", 0), _Handler)
        self._httpd.fake = self
        self._thread: threading.Thread | None = None
        self.cfg = ServerConfig(
            model=Path("/tmp/fake.gguf"),
            port=int(self._httpd.server_address[1]),
            slots=slots,
            threads=threads,
            ctx_per_slot=ctx_per_slot,
        )

    # ---------- LlamaServer surface ----------

    def __enter__(self) -> Self:
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def rss_bytes(self) -> int:
        return int(self.rss_gb * 2**30)

    def props(self) -> dict:
        with httpx.Client(timeout=10.0) as client:
            return client.get(f"{self.cfg.base_url}/props").json()

    # ---------- fake behaviour ----------

    def props_payload(self) -> dict:
        return {"chat_template_caps": {"supports_tool_calls": True}}

    def record(self, payload: dict) -> None:
        with self._lock:
            self.requests.append(payload)

    @contextmanager
    def slot(self):
        self._sem.acquire()
        try:
            yield
        finally:
            self._sem.release()

    def completion(self, payload: dict) -> dict:
        """Non-streaming reply, shaped to satisfy or break the gate on demand."""
        messages = payload.get("messages") or []
        tools = payload.get("tools")
        answered = any(m.get("role") == "tool" for m in messages)
        last_user = next((m for m in reversed(messages) if m.get("role") == "user"), {})
        text = (last_user.get("content") or "").lower()

        if self.tool_mode == "always_call":
            return {"choices": [{"message": {"tool_calls": [_weather_call()]}}]}
        if tools and not answered and "weather" in text:
            return {"choices": [{"message": {"tool_calls": [_weather_call()]}}]}
        if answered:
            return {"choices": [{"message": {"content": "It is 18 degrees with light rain."}}]}
        return {"choices": [{"message": {"content": "Waves roll in, salt on the wind."}}]}
