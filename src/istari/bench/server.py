"""llama-server lifecycle. One process per benchmark cell.

The cell grid changes -np and -t, which are process-level settings, so each
cell gets its own server rather than a shared one.
"""

from __future__ import annotations

import atexit
import socket
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, Self

import httpx
import psutil


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def default_threads() -> int:
    """How many threads a server gets when the caller names none: the physical cores.

    12 on the box this was measured on, where all 24 logical CPUs collapsed
    generation throughput ~13x (19.5 -> 1.48 tok/s). A machine with a different
    core count should not be handed that machine's number, so this asks the
    machine. The 12 is what a machine that will not say falls back to.
    """
    return psutil.cpu_count(logical=False) or 12


@dataclass(slots=True)
class ServerConfig:
    model: Path
    port: int
    slots: int = 1
    ctx_per_slot: int = 4096
    # The physical cores, not the logical ones: on this box using all 24
    # logical CPUs collapsed generation throughput ~13x (19.5 -> 1.48 tok/s,
    # measured).
    threads: int = field(default_factory=default_threads)
    threads_batch: int | None = None
    kv_quant: str = "f16"
    # None leaves flash-attn on llama.cpp's own default. Measured on this box:
    # forcing it on costs ~18% of prompt-processing throughput on CPU.
    flash_attn: str | None = None
    extra: list[str] = field(default_factory=list)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def ctx_total(self) -> int:
        return self.slots * self.ctx_per_slot

    def argv(self) -> list[str]:
        # -c is the TOTAL context, divided across slots. Getting this wrong
        # silently benchmarks a truncated context window.
        argv = [
            "llama-server",
            "-m", str(self.model),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-c", str(self.ctx_total),
            "-np", str(self.slots),
            "-t", str(self.threads),
            "-tb", str(self.threads_batch or self.threads),
            "-ctk", self.kv_quant,
            "-ctv", self.kv_quant,
            "--metrics",
            "--no-webui",
        ]
        if self.flash_attn:
            argv += ["-fa", self.flash_attn]
        return argv + self.extra


class ServerLike(Protocol):
    """What the measurement code needs from a server.

    run_cell and run_topology read the configuration and sample RSS; they never
    start, stop or inspect a process. Saying so as a protocol is what lets a test
    double stand in for a real llama-server without pretending to be one, and it
    keeps the measurement code honest about how little it depends on.
    """

    @property
    def cfg(self) -> ServerConfig: ...

    def rss_bytes(self) -> int: ...


class LlamaServer:
    """One llama-server process, started once and stopped once.

    start and stop are safe to call from different threads - the agent harness
    runs both in a worker thread - and stop is safe to call twice: once by the
    block that owns the server and once by the reaper below. A stop that
    arrives while start is still waiting for the server to become healthy ends
    that wait with what happened rather than with "exited early".
    """

    def __init__(self, cfg: ServerConfig, log_path: Path | None = None) -> None:
        self.cfg = cfg
        self.log_path = log_path
        self.proc: subprocess.Popen | None = None
        self._log = None
        self._lock = threading.Lock()
        self._stopping = False

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    def start(self, timeout: float = 600.0) -> None:
        with self._lock:
            if self.proc is not None and self.proc.poll() is None:
                raise RuntimeError("llama-server is already running")
            self._stopping = False
            if self.log_path is not None:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                self._log = self.log_path.open("w")
            self.proc = subprocess.Popen(
                self.cfg.argv(),
                stdout=self._log or subprocess.DEVNULL,
                stderr=subprocess.STDOUT,
                text=True,
            )
            proc = self.proc
            _running.add(self)
        deadline = time.monotonic() + timeout
        with httpx.Client(timeout=2.0) as client:
            while time.monotonic() < deadline:
                if self._stopping:
                    raise RuntimeError("llama-server was stopped while it was starting")
                if proc.poll() is not None:
                    self.stop()
                    raise RuntimeError(f"llama-server exited early; see {self.log_path}")
                try:
                    if client.get(f"{self.cfg.base_url}/health").status_code == 200:
                        return
                except httpx.HTTPError:
                    pass
                time.sleep(0.5)
        self.stop()
        raise TimeoutError(f"llama-server was not ready after {timeout}s")

    def stop(self) -> None:
        with self._lock:
            self._stopping = True
            proc, log = self.proc, self._log
            self._log = None
            _running.discard(self)
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)
            if log is not None:
                log.close()

    def props(self) -> dict:
        with httpx.Client(timeout=10.0) as client:
            return client.get(f"{self.cfg.base_url}/props").json()

    def rss_bytes(self) -> int:
        if self.proc is None or self.proc.poll() is not None:
            return 0
        return psutil.Process(self.proc.pid).memory_info().rss


_running: set[LlamaServer] = set()


def _reap() -> None:
    """Stop whatever is still running when the interpreter exits.

    A server that outlives the process that started it holds the model in
    memory on a machine where memory is the scarce thing. Every block that owns
    a server stops it itself; this is the net under them, for a caller that
    starts one and never stops it.
    """
    for server in list(_running):
        try:
            server.stop()
        except Exception:  # noqa: BLE001 - a reaper must not raise on the way out
            pass


atexit.register(_reap)


def server_for(model_path: Path, slots: int, threads: int, ctx_per_slot: int,
               kv_quant: str = "f16", flash_attn: str | None = None,
               log_path: Path | None = None) -> LlamaServer:
    """A server on a free port, configured for one cell or one run.

    The port is chosen here rather than fixed so that several instances of the
    same model can be up at once, which is what a topology comparison needs.
    """
    return LlamaServer(
        ServerConfig(
            model=model_path,
            port=free_port(),
            slots=slots,
            threads=threads,
            ctx_per_slot=ctx_per_slot,
            kv_quant=kv_quant,
            flash_attn=flash_attn,
        ),
        log_path=log_path,
    )
