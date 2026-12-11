"""Serving-config heuristics: the smallest change to the ideal config that fits.

Every constant here comes from measurement on one machine - a 12-physical-core
Zen 4 laptop APU, 62 GB RAM, no GPU - and each names the measurement it came
from. Rules that have not been checked on other hardware are marked as
extrapolations. A heuristic that hides its provenance is worse than none: the
governor will trust it, and it will be wrong in a way nobody can audit.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .gguf import kv_bytes_per_token, read_metadata
from .hardware import Hardware

# 12 physical cores with 4 slots was the measured optimum; 3 cores per slot is
# the ratio that came out of it. EXTRAPOLATION: no other core count was swept,
# so treat it as a starting point to measure, not a law.
CORES_PER_SLOT = 3
MAX_SLOTS = 8
# llama.cpp compute buffers, logits and allocator slack on top of weights + KV.
# Measured implied overhead (RSS - weights - KV) across the six models in the
# 2026-12-10 sweep was 2.5, 2.8, 4.1, 4.2, ~7 and ~13 GB: it tracks the model,
# not a constant. Scaling with the weights is the honest approximation, and it
# errs high because the outliers are on the high side.
OVERHEAD_FRACTION = 1.0
MIN_OVERHEAD_GB = 1.5


def estimate_overhead_gb(weights_gb: float) -> float:
    return max(MIN_OVERHEAD_GB, OVERHEAD_FRACTION * weights_gb)


# Leave the OS, the validators and the TUI somewhere to live.
RAM_HEADROOM = 0.20


@dataclass(frozen=True, slots=True)
class Plan:
    model: str
    fits: bool
    threads: int
    slots: int
    ctx_per_slot: int
    kv_quant: str
    weights_gb: float
    kv_gb: float
    rss_estimate_gb: float
    rationale: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def ctx_total(self) -> int:
        return self.slots * self.ctx_per_slot


def desired_slots(hw: Hardware) -> int:
    return max(1, min(MAX_SLOTS, round(hw.physical_cores / CORES_PER_SLOT)))


def plan_for(model: str, path: Path, hw: Hardware, *, ctx_per_slot: int = 4096,
             kv_quant: str | None = None, slots: int | None = None,
             weights_gb: float | None = None, headroom: float = RAM_HEADROOM,
             overhead_gb: float | None = None) -> Plan:
    """Smallest change to the ideal config that fits in RAM.

    Order of sacrifice: quantise the KV cache before dropping a slot (measured
    cost ~10% of prompt throughput against roughly proportional aggregate
    throughput), which is why slot count is the outer loop. The context window
    is never reduced - a truncated charter is worse than no agent, so the plan
    reports that the model does not fit instead of quietly shrinking it.

    weights_gb defaults to the file on disk; pass the manifest size to plan a
    model that has not been downloaded yet.
    """
    if weights_gb is None:
        weights_gb = path.stat().st_size / 2**30
    if overhead_gb is None:
        overhead_gb = estimate_overhead_gb(weights_gb)
    meta = read_metadata(path)
    wanted = slots or desired_slots(hw)
    budget = hw.ram_available_gb * (1 - headroom)

    rationale = [
        (f"threads={hw.physical_cores} physical cores: 24 logical CPUs collapsed "
         "generation ~13x (19.5 -> 1.48 tok/s)"),
        f"slots={wanted} from {CORES_PER_SLOT} cores per slot (extrapolated)",
    ]
    warnings: list[str] = []
    if hw.gpu != "none":
        warnings.append(
            f"{hw.gpu} GPU detected: these heuristics are CPU-only and say "
            "nothing about layer offload"
        )
    if weights_gb > hw.disk_free_gb:
        warnings.append(f"needs {weights_gb:.1f} GB of disk, {hw.disk_free_gb:.1f} GB free")

    quant_order = [kv_quant] if kv_quant else ["f16", "q8_0"]
    for n in range(wanted, 0, -1):
        for quant in quant_order:
            kv_gb = kv_bytes_per_token(meta, quant) * ctx_per_slot * n / 2**30
            total = weights_gb + kv_gb + overhead_gb
            if total > budget:
                continue
            if n < wanted:
                rationale.append(f"slots {wanted} -> {n} to fit {hw.ram_available_gb} GB of RAM")
            if quant != "f16":
                rationale.append(
                    f"KV cache {quant}: f16 would not fit, and q8_0 costs ~10% "
                    "of prompt throughput"
                )
            return Plan(
                model=model, fits=True, threads=hw.physical_cores, slots=n,
                ctx_per_slot=ctx_per_slot, kv_quant=quant,
                weights_gb=round(weights_gb, 2), kv_gb=round(kv_gb, 2),
                rss_estimate_gb=round(total, 2),
                rationale=tuple(rationale), warnings=tuple(warnings),
            )

    warnings.append(
        f"{model} needs ~{weights_gb + overhead_gb:.1f} GB before any KV cache; "
        f"the budget is {budget:.1f} GB at ctx={ctx_per_slot}. Lower --ctx "
        "deliberately if a smaller window is acceptable."
    )
    return Plan(
        model=model, fits=False, threads=hw.physical_cores, slots=0,
        ctx_per_slot=ctx_per_slot, kv_quant=quant_order[0],
        weights_gb=round(weights_gb, 2), kv_gb=0.0,
        rss_estimate_gb=round(weights_gb + overhead_gb, 2),
        rationale=tuple(rationale), warnings=tuple(warnings),
    )
