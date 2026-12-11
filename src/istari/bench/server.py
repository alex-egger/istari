"""llama-server lifecycle. One process per benchmark cell.

The cell grid changes -np and -t, which are process-level settings, so each
cell gets its own server rather than a shared one.
"""

from __future__ import annotations

import socket
import subprocess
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


@dataclass(slots=True)
class ServerConfig:
    model: Path
    port: int
    slots: int = 1
    ctx_per_slot: int = 4096
    # 12, not 24: this box has 12 physical cores. Using all 24 logical CPUs
    # collapsed generation throughput ~13x (19.5 -> 1.48 tok/s, measured).
    threads: int = 12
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
    def __init__(self, cfg: ServerConfig, log_path: Path | None = None) -> None:
        self.cfg = cfg
        self.log_path = log_path
        self.proc: subprocess.Popen | None = None
        self._log = None

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    def start(self, timeout: float = 600.0) -> None:
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log = self.log_path.open("w")
        self.proc = subprocess.Popen(
            self.cfg.argv(),
            stdout=self._log or subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
            text=True,
        )
        deadline = time.monotonic() + timeout
        with httpx.Client(timeout=2.0) as client:
            while time.monotonic() < deadline:
                if self.proc.poll() is not None:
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
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        if self._log is not None:
            self._log.close()
            self._log = None

    def props(self) -> dict:
        with httpx.Client(timeout=10.0) as client:
            return client.get(f"{self.cfg.base_url}/props").json()

    def rss_bytes(self) -> int:
        if self.proc is None or self.proc.poll() is not None:
            return 0
        return psutil.Process(self.proc.pid).memory_info().rss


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
