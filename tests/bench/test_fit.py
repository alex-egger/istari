"""GGUF metadata parsing and the serving-config heuristics.

The GGUF fixtures are synthesised byte-for-byte, so these tests need no weights
and no machine: the arithmetic is checked against shapes whose answer is known
by hand, and the planner against hardware profiles that are not this one.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import pytest

from istari.bench import fit, gguf
from istari.bench import hardware as hardware_mod
from istari.bench.commands import fit as fit_cmd

# ---------- a synthetic GGUF ----------

def _encode(type_id: int, value) -> bytes:
    if type_id == gguf.STRING:
        raw = value.encode()
        return struct.pack("<Q", len(raw)) + raw
    if type_id == gguf.ARRAY:
        elem, items = value
        out = struct.pack("<I", elem) + struct.pack("<Q", len(items))
        if elem == gguf.STRING:
            for item in items:
                raw = item.encode()
                out += struct.pack("<Q", len(raw)) + raw
        else:
            fmt = gguf._SCALARS[elem][0]  # the module's own format table
            out += struct.pack(f"<{len(items)}{fmt[1:]}", *items)
        return out
    return struct.pack(gguf._SCALARS[type_id][0], value)


def write_gguf(path: Path, kv: list[tuple[str, int, object]]) -> Path:
    out = bytearray(b"GGUF")
    out += struct.pack("<I", 3)          # version
    out += struct.pack("<Q", 0)          # tensor count
    out += struct.pack("<Q", len(kv))
    for key, type_id, value in kv:
        raw = key.encode()
        out += struct.pack("<Q", len(raw)) + raw
        out += struct.pack("<I", type_id)
        out += _encode(type_id, value)
    path.write_bytes(bytes(out))
    return path


def pairs(*, arch: str = "llama", layers: int = 32, heads: int = 32,
          kv_heads: int | None = 8, embed: int = 4096, key_length: int | None = None,
          value_length: int | None = None,
          extra: tuple = ()) -> list[tuple[str, int, object]]:
    out: list[tuple[str, int, object]] = [
        ("general.architecture", gguf.STRING, arch),
        (f"{arch}.block_count", gguf.UINT32, layers),
        (f"{arch}.embedding_length", gguf.UINT32, embed),
        (f"{arch}.attention.head_count", gguf.UINT32, heads),
    ]
    if kv_heads is not None:
        out.append((f"{arch}.attention.head_count_kv", gguf.UINT32, kv_heads))
    if key_length is not None:
        out.append((f"{arch}.attention.key_length", gguf.UINT32, key_length))
    if value_length is not None:
        out.append((f"{arch}.attention.value_length", gguf.UINT32, value_length))
    return out + list(extra)


def hardware(**kw) -> hardware_mod.Hardware:
    base = {"cpu_brand": "test cpu", "physical_cores": 12, "logical_cores": 24,
            "ram_total_gb": 62.0, "ram_available_gb": 46.0, "disk_free_gb": 2000.0,
            "gpu": "none", "gpu_vram_gb": None, "thermal_sensors": 13,
            "clock_source": "cpufreq"}
    base.update(kw)
    return hardware_mod.Hardware(**base)


# ---------- metadata ----------

def test_metadata_reads_scalars_and_skips_large_arrays(tmp_path):
    path = write_gguf(tmp_path / "m.gguf", [
        ("general.architecture", gguf.STRING, "llama"),
        ("llama.block_count", gguf.UINT32, 32),
        ("tokenizer.ggml.scores", gguf.ARRAY, (gguf.FLOAT32, [0.5] * 9000)),
        ("tokenizer.ggml.tokens", gguf.ARRAY, (gguf.STRING, ["a"] * 2000)),
        ("general.name", gguf.STRING, "after the arrays"),
    ])
    meta = gguf.read_metadata(path)
    assert meta["general.architecture"] == "llama"
    assert meta["llama.block_count"] == 32
    assert meta["tokenizer.ggml.scores"] is None
    # A skipped array must not desynchronise the reader, or every key after the
    # tokenizer would silently read as garbage.
    assert meta["general.name"] == "after the arrays"


def test_small_numeric_arrays_are_kept(tmp_path):
    path = write_gguf(tmp_path / "m.gguf", [
        ("llama.attention.head_count_kv", gguf.ARRAY, (gguf.UINT32, [0, 8, 0, 8])),
    ])
    assert gguf.read_metadata(path)["llama.attention.head_count_kv"] == [0, 8, 0, 8]


def test_rejects_a_file_that_is_not_gguf(tmp_path):
    path = tmp_path / "x.gguf"
    path.write_bytes(b"NOPE" + b"\0" * 64)
    with pytest.raises(ValueError, match="not a GGUF"):
        gguf.read_metadata(path)


def test_rejects_truncated_metadata(tmp_path):
    good = write_gguf(tmp_path / "g.gguf", [("general.architecture", gguf.STRING, "llama")])
    path = tmp_path / "t.gguf"
    path.write_bytes(good.read_bytes()[:-4])
    with pytest.raises(ValueError, match="truncated"):
        gguf.read_metadata(path)


# ---------- KV arithmetic ----------

def test_kv_bytes_per_token_for_a_known_shape(tmp_path):
    meta = gguf.read_metadata(write_gguf(tmp_path / "m.gguf", pairs()))
    # 32 layers x 8 kv heads x (128 + 128) x 2 bytes = 128 KiB per token.
    assert gguf.kv_bytes_per_token(meta, "f16") == 32 * 8 * 256 * 2
    assert gguf.kv_bytes_per_token(meta, "q8_0") == pytest.approx(32 * 8 * 256 * 34 / 32)


def test_kv_falls_back_to_head_count_without_kv_heads(tmp_path):
    meta = gguf.read_metadata(write_gguf(tmp_path / "m.gguf", pairs(kv_heads=None)))
    assert gguf.kv_bytes_per_token(meta, "f16") == 32 * 32 * 256 * 2


def test_kv_honours_explicit_key_and_value_lengths(tmp_path):
    meta = gguf.read_metadata(write_gguf(
        tmp_path / "m.gguf", pairs(key_length=192, value_length=128)))
    assert gguf.kv_bytes_per_token(meta, "f16") == 32 * 8 * (192 + 128) * 2


def test_kv_sums_per_layer_arrays_and_skips_cache_free_layers(tmp_path):
    path = write_gguf(tmp_path / "m.gguf", [
        ("general.architecture", gguf.STRING, "lfm2"),
        ("lfm2.block_count", gguf.UINT32, 4),
        ("lfm2.embedding_length", gguf.UINT32, 4096),
        ("lfm2.attention.head_count", gguf.UINT32, 32),
        ("lfm2.attention.head_count_kv", gguf.ARRAY, (gguf.UINT32, [0, 8, 0, 8])),
    ])
    meta = gguf.read_metadata(path)
    # Two of four layers keep a cache; a zero must not be counted as a head.
    assert gguf.kv_bytes_per_token(meta, "f16") == 16 * 256 * 2


def test_unknown_kv_quant_is_rejected(tmp_path):
    meta = gguf.read_metadata(write_gguf(tmp_path / "m.gguf", pairs()))
    with pytest.raises(ValueError, match="unknown KV quantisation"):
        gguf.kv_bytes_per_token(meta, "q2_k")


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


# ---------- cmd_fit ----------

def test_cmd_fit_reports_hardware_and_plans(monkeypatch, tmp_path, capsys):
    path = write_gguf(tmp_path / "m.gguf", pairs())
    monkeypatch.setattr(fit_cmd.fetch_mod, "resolve", lambda *a, **kw: path)
    monkeypatch.setattr(fit_cmd.hardware_mod, "probe", lambda *a, **kw: hardware())
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path))

    args = argparse.Namespace(model=["qwen3.5-4b"], ctx=4096, json=True)
    assert fit_cmd.cmd_fit(args) == 0

    out = capsys.readouterr().out
    assert "physical" in out and "fits" in out
    written = json.loads((tmp_path / "fit.json").read_text())
    assert written["hardware"]["physical_cores"] == 12
    assert written["plans"][0]["slots"] == 4
    assert written["plans"][0]["model"] == "qwen3.5-4b"


def test_cmd_fit_skips_a_model_that_is_not_downloaded(monkeypatch, tmp_path, capsys):
    def missing(*a, **kw):
        raise SystemExit("not in the manifest")

    monkeypatch.setattr(fit_cmd.fetch_mod, "resolve", missing)
    monkeypatch.setattr(fit_cmd.hardware_mod, "probe", lambda *a, **kw: hardware())
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path))

    args = argparse.Namespace(model=["qwen3.5-4b"], ctx=4096, json=False)
    assert fit_cmd.cmd_fit(args) == 0
    assert "not downloaded" in capsys.readouterr().out
