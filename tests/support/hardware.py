"""A machine that is not this one.

hardware() is the profile the planner is given, with whatever a test wants to
change: fewer cores, less free memory, a GPU, a nearly full disk.
"""

from __future__ import annotations

from istari.bench import hardware as hardware_mod


def hardware(**kw) -> hardware_mod.Hardware:
    base = {"cpu_brand": "test cpu", "physical_cores": 12, "logical_cores": 24,
            "ram_total_gb": 62.0, "ram_available_gb": 46.0, "disk_free_gb": 2000.0,
            "gpu": "none", "gpu_vram_gb": None, "thermal_sensors": 13,
            "clock_source": "cpufreq"}
    base.update(kw)
    return hardware_mod.Hardware(**base)
