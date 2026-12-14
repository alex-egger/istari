"""Serving-config heuristics: the smallest change to the ideal config that fits.

The planner is given hardware profiles that are not this one, so the answers
are known by hand: quantise the KV cache before giving up a slot, respect the
headroom, never quietly shrink the context, and say so when nothing fits.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from istari.bench import fit
from tests.support.gguf import pairs, write_gguf
from tests.support.hardware import hardware

# ---------- slot heuristic ----------

def test_desired_slots_tracks_physical_cores():
    assert fit.desired_slots(hardware(physical_cores=12)) == 4
    assert fit.desired_slots(hardware(physical_cores=4)) == 1
    assert fit.desired_slots(hardware(physical_cores=2)) == 1
    assert fit.desired_slots(hardware(physical_cores=64)) == fit.MAX_SLOTS


# ---------- planning ----------

def big(tmp_path: Path) -> Path:
    """80 layers x 8 kv heads x 256 dims: exactly 1.25 GiB of f16 KV per 4K slot."""
    return write_gguf(tmp_path / "big.gguf",
                      pairs(layers=80, heads=64, kv_heads=8, embed=8192))


def test_plan_uses_the_ideal_config_when_ram_is_ample(tmp_path):
    path = write_gguf(tmp_path / "m.gguf", pairs())
    plan = fit.plan_for("m", path, hardware(), weights_gb=4.8)
    assert plan.fits and plan.slots == 4 and plan.kv_quant == "f16"
    assert plan.threads == 12, "threads follow physical cores, never logical"
    assert plan.ctx_total == 4 * 4096
    assert plan.warnings == ()


def test_plan_quantises_kv_before_dropping_a_slot(tmp_path):
    # f16 at one slot would fit, but q8_0 at four slots also fits and costs far
    # less throughput: quantising the cache beats giving up three slots.
    plan = fit.plan_for("m", big(tmp_path), hardware(ram_available_gb=12.0), weights_gb=3.0)
    assert plan.fits
    assert plan.kv_quant == "q8_0"
    assert plan.slots == 4
    assert any("q8_0 costs" in line for line in plan.rationale)


def test_headroom_is_respected(tmp_path):
    path = big(tmp_path)
    tight = fit.plan_for("m", path, hardware(ram_available_gb=12.0), weights_gb=4.0)
    loose = fit.plan_for("m", path, hardware(ram_available_gb=12.0), weights_gb=4.0,
                         headroom=0.0)
    assert loose.slots > tight.slots


def test_overhead_scales_with_weights():
    # Measured implied overhead ranged from 2.5 GB to ~13 GB across the six
    # models, so a flat constant would be wrong at both ends.
    assert fit.estimate_overhead_gb(0.5) == fit.MIN_OVERHEAD_GB
    assert fit.estimate_overhead_gb(20.6) == pytest.approx(20.6)


def test_plan_uses_the_proportional_overhead_by_default(tmp_path):
    path = write_gguf(tmp_path / "m.gguf", pairs())
    plan = fit.plan_for("m", path, hardware(), weights_gb=5.0)
    # 5.0 weights + 2.0 KV (4 slots of 0.5 GiB) + 5.0 overhead
    assert plan.rss_estimate_gb == pytest.approx(12.0, rel=0.02)


def test_plan_reports_no_fit_rather_than_shrinking_context(tmp_path):
    plan = fit.plan_for("m", big(tmp_path), hardware(ram_available_gb=16.0),
                        weights_gb=20.6)
    assert plan.fits is False
    assert plan.slots == 0
    assert plan.ctx_per_slot == 4096, "a plan must never quietly truncate the charter"
    assert any("budget" in w for w in plan.warnings)


def test_plan_warns_about_a_gpu(tmp_path):
    plan = fit.plan_for("m", write_gguf(tmp_path / "m.gguf", pairs()),
                        hardware(gpu="nvidia", gpu_vram_gb=24.0), weights_gb=4.8)
    assert any("CPU-only" in w for w in plan.warnings)


def test_plan_warns_when_weights_exceed_free_disk(tmp_path):
    plan = fit.plan_for("m", write_gguf(tmp_path / "m.gguf", pairs()),
                        hardware(disk_free_gb=10.0), weights_gb=20.6)
    assert any("of disk" in w for w in plan.warnings)


def test_plan_accepts_a_manifest_size_for_an_undownloaded_model(tmp_path):
    path = write_gguf(tmp_path / "m.gguf", pairs())
    assert path.stat().st_size < 4096, "the fixture really is a few hundred bytes"
    plan = fit.plan_for("m", path, hardware(), weights_gb=20.6)
    assert plan.weights_gb == 20.6
