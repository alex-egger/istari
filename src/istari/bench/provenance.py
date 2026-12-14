"""What produced a cell: the server flags, the weight file, and this machine.

A rate is comparable only to another rate measured on the same work, on the same
box, against the same bytes. The cells written before this module recorded the
slots and the thread count and nothing else, so a cell could not be traced back
to a weight file, to a cache quantisation (q8_0 KV changes decode throughput on
CPU by double digits), or to the machine it ran on - and a results directory
that other runs share is exactly where that matters.

Everything here is read-only over `bench/hardware.py` and the fetch manifest,
and every value is computed once per process rather than per cell.
"""

from __future__ import annotations

import functools

from . import fetch
from . import hardware as hardware_mod
from .server import ServerConfig

# The keys `run_topology` copies from its instances into the aggregated row.
PROVENANCE_KEYS: tuple[str, ...] = (
    "kv_quant",
    "flash_attn",
    "warmup",
    "repeats",
    "seed",
    "weight_sha256",
    "hardware",
    "ctx_per_slot",
)


@functools.cache
def hardware_fingerprint() -> str:
    """A short, stable description of this machine, probed once per process.

    The probe shells out to a vendor tool for VRAM and reads every thermal
    sensor; running it inside a measured cell would put its own cost into the
    cell's wall time.
    """
    hw = hardware_mod.probe()
    gpu = f"{hw.gpu} {hw.gpu_vram_gb:.0f}GB" if hw.gpu_vram_gb else hw.gpu
    return (f"{hw.cpu_brand} / {hw.physical_cores}c{hw.logical_cores}t / "
            f"{hw.ram_total_gb:.0f}GB / gpu {gpu}")


def weight_sha256(model: str) -> str | None:
    """The manifest's sha256 for this model's file, or None when it is absent.

    Looked up, never computed: hashing a 2-20 GB file once per cell would make
    the hash the slowest part of a sweep and the cell's wall time a lie.
    """
    entry = fetch.load_manifest().get(model)
    if not isinstance(entry, dict):
        return None
    recorded = entry.get("sha256")
    return str(recorded) if recorded else None


def for_cell(cfg: ServerConfig, *, warmup: int, repeats: int, seed: int,
             model: str) -> dict:
    """The provenance block appended to every cell, and to every topology row."""
    return {
        "kv_quant": cfg.kv_quant,
        "flash_attn": cfg.flash_attn,
        "warmup": warmup,
        "repeats": repeats,
        "seed": seed,
        "weight_sha256": weight_sha256(model),
        "hardware": hardware_fingerprint(),
        # Appended last so context size is part of a topology row's identity
        # too; cells already carried total context as `ctx_total`.
        "ctx_per_slot": cfg.ctx_per_slot,
    }


def carry(cell: dict) -> dict:
    """The provenance a row inherits from the cells it was aggregated from."""
    return {key: cell[key] for key in PROVENANCE_KEYS if key in cell}
