"""llama-server lifecycle and machine telemetry."""

from __future__ import annotations

from pathlib import Path

from istari.bench import telemetry as tel
from istari.bench.server import LlamaServer, ServerConfig, free_port


def cfg(**kw) -> ServerConfig:
    return ServerConfig(model=Path("/tmp/m.gguf"), port=9999, **kw)


def test_total_context_is_slots_times_per_slot():
    # -c is the TOTAL context and llama.cpp divides it across slots. Getting
    # this wrong silently benchmarks a truncated context window.
    argv = cfg(slots=4, ctx_per_slot=4096).argv()
    assert argv[argv.index("-c") + 1] == "16384"
    assert argv[argv.index("-np") + 1] == "4"


def test_defaults_reflect_measured_findings():
    c = cfg()
    assert c.threads == 12        # 24 logical CPUs collapsed generation ~13x
    assert c.kv_quant == "f16"    # q8_0 cost ~10% of prompt throughput
    assert c.flash_attn is None   # forcing it on cost ~18% of prompt throughput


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


def snapshot(clocks, temps=None):
    return tel.Snapshot(at=0.0, clocks_mhz=clocks, temps_c=temps or {})


def test_report_flags_clock_drop():
    m = tel.ThermalMonitor()
    m.samples = [snapshot([5000.0]), snapshot([3900.0])]
    report = m.report()
    assert report["throttled"] is True
    assert any("clock fell" in r for r in report["throttle_reasons"])
    assert report["clock_ratio"] < tel.CLOCK_DROP


def test_report_clean_when_stable():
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


def test_lowest_max_clock_is_recorded():
    # The start-hot blind spot: ratio stays 1.0, but lowest_max reveals it.
    m = tel.ThermalMonitor()
    m.samples = [snapshot([3900.0]), snapshot([3900.0]), snapshot([3900.0])]
    report = m.report()
    assert report["clock_ratio"] == 1.0
    assert report["throttled"] is False
    assert report["clock_mhz_lowest_max"] == 3900.0
