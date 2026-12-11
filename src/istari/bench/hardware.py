"""What this machine is: cores, RAM, disk, GPU, and what can be watched.

The probe is cheap and honest about what it cannot see. A GPU is reported as
present, with whatever VRAM the vendor's own tool will state, and nothing here
claims to know how a model would be split across it.
"""

from __future__ import annotations

import platform
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import psutil

from .telemetry import clock_source, read_temps_c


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
