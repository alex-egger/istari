"""llama-server lifecycle and machine telemetry."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import psutil
import pytest

from istari.bench import telemetry as tel
from istari.bench.server import LlamaServer, ServerConfig, default_threads, free_port
from tests.support import stub_server


def cfg(**kw: Any) -> ServerConfig:
    return replace(ServerConfig(model=Path("/tmp/m.gguf"), port=9999), **kw)


def test_total_context_is_slots_times_per_slot():
    # -c is the TOTAL context and llama.cpp divides it across slots. Getting
    # this wrong silently benchmarks a truncated context window.
    argv = cfg(slots=4, ctx_per_slot=4096).argv()
    assert argv[argv.index("-c") + 1] == "16384"
    assert argv[argv.index("-np") + 1] == "4"


def test_defaults_reflect_measured_findings():
    c = cfg()
    assert c.threads == default_threads()  # physical cores: 24 logical CPUs collapsed generation ~13x
    assert c.kv_quant == "f16"    # q8_0 cost ~10% of prompt throughput
    assert c.flash_attn is None   # forcing it on cost ~18% of prompt throughput


def test_threads_default_to_the_physical_cores(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(psutil, "cpu_count", lambda logical=True: 16 if logical else 8)

    assert default_threads() == 8, "12 is this box's number, not every machine's"


def test_a_machine_that_will_not_say_falls_back_to_twelve(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(psutil, "cpu_count", lambda logical=True: None)

    assert default_threads() == 12


def test_flash_attn_omitted_unless_requested():
    assert "-fa" not in cfg().argv()
    argv = cfg(flash_attn="on").argv()
    assert argv[argv.index("-fa") + 1] == "on"


def test_kv_quant_applied_to_both_k_and_v():
    argv = cfg(kv_quant="q8_0").argv()
    assert argv[argv.index("-ctk") + 1] == "q8_0"
    assert argv[argv.index("-ctv") + 1] == "q8_0"


def test_threads_batch_defaults_to_threads():
    argv = cfg(threads=12).argv()
    assert argv[argv.index("-tb") + 1] == "12"


def test_extra_args_are_appended():
    assert cfg(extra=["--foo", "bar"]).argv()[-2:] == ["--foo", "bar"]


def test_free_port_is_in_range():
    assert 1024 < free_port() < 65536


def test_stop_without_start_is_safe():
    LlamaServer(cfg()).stop()


def test_rss_is_zero_when_not_running():
    assert LlamaServer(cfg()).rss_bytes() == 0


# ---------- a real process, with a stub where llama-server would be ----------


def test_a_server_starts_answers_and_stops(llama_stub, tmp_path: Path) -> None:
    llama_stub()
    server = LlamaServer(cfg(port=free_port()), log_path=tmp_path / "server.log")

    server.start(timeout=60)

    assert httpx.get(f"{server.cfg.base_url}/health").status_code == 200
    assert server.rss_bytes() > 0, "a running server is a process with memory"
    server.stop()

    assert server.proc is not None and server.proc.poll() is not None
    with pytest.raises(httpx.ConnectError):
        httpx.get(f"{server.cfg.base_url}/health")
    assert "-c 4096" in (tmp_path / "server.log").read_text(), "the log holds the command it ran"


def test_stopping_twice_is_safe(llama_stub) -> None:
    llama_stub()
    server = LlamaServer(cfg(port=free_port()))
    server.start(timeout=60)

    server.stop()
    server.stop()


def test_a_server_that_exits_early_is_reported(llama_stub, tmp_path: Path) -> None:
    llama_stub(stub_server.EXITS)
    server = LlamaServer(cfg(port=free_port()), log_path=tmp_path / "server.log")

    with pytest.raises(RuntimeError, match="exited early"):
        server.start(timeout=60)

    assert "cannot load the model" in (tmp_path / "server.log").read_text()


def test_a_server_that_never_becomes_healthy_times_out_and_is_stopped(llama_stub) -> None:
    llama_stub(stub_server.NEVER_HEALTHY)
    server = LlamaServer(cfg(port=free_port()))

    with pytest.raises(TimeoutError, match="not ready after"):
        server.start(timeout=0.6)

    assert server.proc is not None and server.proc.poll() is not None, (
        "a server that never answered must not be left running")


def test_a_stop_during_start_ends_the_wait(llama_stub) -> None:
    llama_stub(stub_server.NEVER_HEALTHY)
    server = LlamaServer(cfg(port=free_port()))
    outcome: list[BaseException] = []

    def start() -> None:
        try:
            server.start(timeout=60)
        except BaseException as exc:  # noqa: BLE001 - the test wants what it raised
            outcome.append(exc)

    thread = threading.Thread(target=start)
    thread.start()
    deadline = time.monotonic() + 30
    while server.proc is None and time.monotonic() < deadline:
        time.sleep(0.01)
    server.stop()
    thread.join(timeout=30)

    assert not thread.is_alive(), "stop must end the wait, not leave the thread in it"
    assert len(outcome) == 1 and "stopped while it was starting" in str(outcome[0])


def test_a_server_left_running_is_stopped_when_the_interpreter_exits(
    llama_stub, tmp_path: Path) -> None:
    llama_stub()
    script = tmp_path / "leak.py"
    script.write_text(
        "from pathlib import Path\n"
        "from istari.bench.server import LlamaServer, ServerConfig, free_port\n"
        "server = LlamaServer(ServerConfig(model=Path('m.gguf'), port=free_port()))\n"
        "server.start(timeout=60)\n"
        "print(server.proc.pid, flush=True)\n",
        encoding="utf-8")

    done = subprocess.run([sys.executable, str(script)], capture_output=True, text=True,
                          check=True, timeout=120)
    pid = int(done.stdout.strip().splitlines()[-1])

    deadline = time.monotonic() + 30
    while psutil.pid_exists(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not psutil.pid_exists(pid), "the reaper stops what the caller left running"


def snapshot(clocks, temps=None):
    return tel.Snapshot(at=0.0, clocks_mhz=clocks, temps_c=temps or {})


@pytest.fixture
def no_rated_clock(monkeypatch):
    """The absolute check needs the kernel's numbers; these tests fix the samples only."""
    monkeypatch.setattr(tel, "rated_max_mhz", lambda: None)
    monkeypatch.setattr(tel, "nominal_mhz", lambda: None)


def test_report_flags_clock_drop():
    m = tel.ThermalMonitor()
    m.samples = [snapshot([5000.0]), snapshot([3900.0])]
    report = m.report()
    assert report["throttled"] is True
    assert any("clock fell" in r for r in report["throttle_reasons"])
    assert report["clock_ratio"] < tel.CLOCK_DROP


def test_report_clean_when_stable(no_rated_clock):
    m = tel.ThermalMonitor()
    m.samples = [snapshot([5000.0], {"cpu": 60.0}), snapshot([4950.0], {"cpu": 70.0})]
    report = m.report()
    assert report["throttled"] is False
    assert report["temp_c_peak"] == 70.0


def test_report_flags_hot_peak():
    m = tel.ThermalMonitor()
    m.samples = [snapshot([5000.0], {"cpu": 96.0})]
    report = m.report()
    assert report["throttled"] is True
    assert any("96C" in r for r in report["throttle_reasons"])


def test_report_survives_absent_sensors():
    m = tel.ThermalMonitor()
    m.samples = [snapshot([], {})]
    report = m.report()
    assert report["throttled"] is False
    assert report["clock_mhz_start_max"] == 0.0


def test_lowest_max_clock_is_recorded(no_rated_clock):
    # The start-hot blind spot: the ratio stays 1.0. lowest_max records it, and
    # the absolute check below is what flags it.
    m = tel.ThermalMonitor()
    m.samples = [snapshot([3900.0]), snapshot([3900.0]), snapshot([3900.0])]
    report = m.report()
    assert report["clock_ratio"] == 1.0
    assert report["throttled"] is False
    assert report["clock_mhz_lowest_max"] == 3900.0


def test_report_flags_a_clock_held_down_from_the_start(monkeypatch):
    """The blind spot: start and end are both low, so the ratio reads 1.0."""
    monkeypatch.setattr(tel, "rated_max_mhz", lambda: 5100.0)
    monkeypatch.setattr(tel, "nominal_mhz", lambda: None)
    m = tel.ThermalMonitor()
    m.samples = [snapshot([2027.0]), snapshot([2027.0])]

    report = m.report()

    assert report["clock_ratio"] == 1.0, "nothing fell during the cell"
    assert report["throttled"] is True
    assert any("40%" in r for r in report["throttle_reasons"])
    assert report["clock_mhz_rated_max"] == 5100.0
    assert report["clock_ratio_rated"] == 0.397


def test_a_sustained_clock_is_not_throttling(monkeypatch):
    """Boost decay settles near 3.6 GHz on a 5.1 GHz part; that is not a held-down clock."""
    monkeypatch.setattr(tel, "rated_max_mhz", lambda: 5100.0)
    monkeypatch.setattr(tel, "nominal_mhz", lambda: None)
    m = tel.ThermalMonitor()
    m.samples = [snapshot([3600.0]), snapshot([3600.0])]

    report = m.report()

    assert report["throttled"] is False
    assert report["clock_ratio_rated"] == 0.706


def test_the_nominal_clock_is_the_line_where_the_kernel_publishes_one(monkeypatch):
    monkeypatch.setattr(tel, "rated_max_mhz", lambda: 5100.0)
    monkeypatch.setattr(tel, "nominal_mhz", lambda: 3600.0)
    m = tel.ThermalMonitor()
    m.samples = [snapshot([3300.0]), snapshot([3300.0])]

    report = m.report()

    assert report["throttled"] is True
    assert any("rated to sustain" in r for r in report["throttle_reasons"]), (
        "3300 is 65% of the rated maximum, so only the nominal clock explains it")
