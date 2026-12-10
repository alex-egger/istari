"""Hardware probe, GGUF KV-cache arithmetic, and serving-config heuristics.

Every constant here comes from measurement on one machine - a 12-physical-core
Zen 4 laptop APU, 62 GB RAM, no GPU - and each names the measurement it came
from. Rules that have not been checked on other hardware are marked as
extrapolations. A heuristic that hides its provenance is worse than none: the
governor will trust it, and it will be wrong in a way nobody can audit.
"""

from __future__ import annotations

import platform
import shutil
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path

import psutil

from .telemetry import clock_source, read_temps_c

# ---------- GGUF metadata ----------

GGUF_MAGIC = b"GGUF"

(UINT8, INT8, UINT16, INT16, UINT32, INT32, FLOAT32, BOOL, STRING, ARRAY,
 UINT64, INT64, FLOAT64) = range(13)

_SCALARS: dict[int, tuple[str, int]] = {
    UINT8: ("<B", 1), INT8: ("<b", 1), UINT16: ("<H", 2), INT16: ("<h", 2),
    UINT32: ("<I", 4), INT32: ("<i", 4), FLOAT32: ("<f", 4), BOOL: ("<?", 1),
    UINT64: ("<Q", 8), INT64: ("<q", 8), FLOAT64: ("<d", 8),
}

# Numeric arrays up to this size are kept; larger ones are tokenizer data.
MAX_ARRAY = 4096


class _Reader:
    def __init__(self, fh) -> None:
        self.fh = fh

    def scalar(self, type_id: int):
        try:
            fmt, size = _SCALARS[type_id]
        except KeyError:
            raise ValueError(f"unknown GGUF value type {type_id}") from None
        raw = self.fh.read(size)
        if len(raw) != size:
            raise ValueError("truncated GGUF metadata")
        return struct.unpack(fmt, raw)[0]

    def string(self) -> str:
        length = self.scalar(UINT64)
        raw = self.fh.read(length)
        if len(raw) != length:
            raise ValueError("truncated GGUF string")
        return raw.decode("utf-8", "replace")

    def value(self, type_id: int):
        if type_id == STRING:
            return self.string()
        if type_id == ARRAY:
            return self.array()
        return self.scalar(type_id)

    def array(self):
        elem = self.scalar(UINT32)
        count = self.scalar(UINT64)
        if elem in _SCALARS:
            fmt, size = _SCALARS[elem]
            if count <= MAX_ARRAY:
                raw = self.fh.read(size * count)
                if len(raw) != size * count:
                    raise ValueError("truncated GGUF array")
                return list(struct.unpack(f"<{count}{fmt[1:]}", raw))
            self.fh.seek(size * count, 1)
            return None
        if elem == STRING:
            for _ in range(count):
                self.fh.seek(self.scalar(UINT64), 1)
            return None
        raise ValueError(f"unsupported GGUF array element type {elem}")


def read_metadata(path: Path) -> dict:
    """Parse the GGUF header. Tensor data is never touched."""
    with open(path, "rb") as fh:
        reader = _Reader(fh)
        if fh.read(4) != GGUF_MAGIC:
            raise ValueError(f"{path} is not a GGUF file")
        version = reader.scalar(UINT32)
        if version < 2:
            raise ValueError(f"GGUF v{version} is unsupported; expected v2 or v3")
        fh.seek(8, 1)  # tensor count; only metadata is wanted
        kv_count = reader.scalar(UINT64)
        meta: dict = {}
        for _ in range(kv_count):
            key = reader.string()
            meta[key] = reader.value(reader.scalar(UINT32))
        return meta


# Bytes per cached element, including the block scale llama.cpp stores.
KV_BYTES_PER_ELEMENT: dict[str, float] = {
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 34 / 32,
    "q5_1": 24 / 32,
    "q5_0": 22 / 32,
    "q4_1": 20 / 32,
    "q4_0": 18 / 32,
}


def _ints(value) -> list[int]:
    if value is None:
        return []
    if isinstance(value, list):
        return [int(v) for v in value]
    return [int(value)]


def kv_bytes_per_token(meta: dict, kv_quant: str = "f16") -> float:
    """Bytes of KV cache one token occupies, from the model's own metadata.

    K and V are both cached, so the cost is layers x kv_heads x (key_dim +
    value_dim) x bytes-per-element. Hybrid stacks store head_count_kv as a
    per-layer array, where a zero marks a layer that keeps no cache at all.
    """
    try:
        bpe = KV_BYTES_PER_ELEMENT[kv_quant]
    except KeyError:
        raise ValueError(f"unknown KV quantisation {kv_quant!r}") from None

    arch = meta.get("general.architecture")
    if not isinstance(arch, str):
        raise ValueError("GGUF metadata has no general.architecture")  # noqa: TRY004 - bad value, not bad type
    layers = _ints(meta.get(f"{arch}.block_count"))
    heads = _ints(meta.get(f"{arch}.attention.head_count"))
    embed = _ints(meta.get(f"{arch}.embedding_length"))
    if not layers or not heads or not embed:
        raise ValueError(f"GGUF metadata for {arch!r} lacks the attention shape")

    kv_heads = _ints(meta.get(f"{arch}.attention.head_count_kv")) or heads
    key_dim = max(_ints(meta.get(f"{arch}.attention.key_length")) or [embed[0] // heads[0]])
    value_dim = max(_ints(meta.get(f"{arch}.attention.value_length")) or [key_dim])

    if len(kv_heads) > 1:
        kv_head_total = sum(kv_heads)
    else:
        kv_head_total = kv_heads[0] * layers[0]
    return kv_head_total * (key_dim + value_dim) * bpe


# ---------- hardware ----------

@dataclass(frozen=True, slots=True)
class Hardware:
    cpu_brand: str
    physical_cores: int
    logical_cores: int
    ram_total_gb: float
    ram_available_gb: float
    disk_free_gb: float
    gpu: str
    gpu_vram_gb: float | None
    thermal_sensors: int
    clock_source: str


def _cpu_brand() -> str:
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.partition(":")[2].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "unknown"


def _detect_gpu() -> tuple[str, float | None]:
    if Path("/dev/nvidia0").exists() and shutil.which("nvidia-smi"):
        vram: float | None = None
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10, check=False,
            )
            if out.returncode == 0 and out.stdout.strip():
                vram = round(int(out.stdout.splitlines()[0].strip()) / 1024, 1)
        except (OSError, ValueError, subprocess.SubprocessError):
            vram = None
        return "nvidia", vram
    if Path("/dev/kfd").exists():
        return "amd", None
    if platform.system() == "Darwin":
        return "apple", None
    return "none", None


def probe(disk_path: Path | None = None) -> Hardware:
    logical = psutil.cpu_count(logical=True) or 1
    physical = psutil.cpu_count(logical=False) or max(1, logical // 2)
    vm = psutil.virtual_memory()
    disk = psutil.disk_usage(disk_path or Path.cwd())
    gpu, vram = _detect_gpu()
    return Hardware(
        cpu_brand=_cpu_brand(),
        physical_cores=int(physical),
        logical_cores=int(logical),
        ram_total_gb=round(vm.total / 2**30, 1),
        ram_available_gb=round(vm.available / 2**30, 1),
        disk_free_gb=round(disk.free / 2**30, 1),
        gpu=gpu,
        gpu_vram_gb=vram,
        thermal_sensors=len(read_temps_c()),
        clock_source=clock_source(),
    )


# ---------- planning ----------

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
