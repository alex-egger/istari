"""CPU clock and thermal telemetry.

This machine is a laptop APU. Sustained load throttles it, and a throttled run
is not a slow run - it is a wrong run. Every cell in a grid would be distorted
by a different amount, so the comparison between cells stops meaning anything.

So each cell samples clocks and temperatures continuously, and flags itself.
A flagged cell is still recorded; the flag tells you how much to trust it.

Two clock checks, because neither sees the other's case: the clock must not
fall during the cell, and it must not sit below what this CPU can sustain.
"""

from __future__ import annotations

import asyncio
import glob
import os
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime

import psutil

HOT_C = 95.0        # laptop APUs start shedding clocks around here
CLOCK_DROP = 0.85   # end/start ratio below this means we lost the boost
# An idle core boosts to ~5.1 GHz and settles near 3.6 GHz under sustained
# load. That is boost decay, not throttling, and comparing the first raw sample
# against the last flagged the first cell of every model in the sweep for the
# wrong reason. Samples from the opening seconds are ignored for the ratio.
SETTLE_S = 5.0
# The ratio cannot see a cell that was held down from its first second: start
# and end are both low, so it reads 1.0 and the cell passes as clean. The
# absolute check can. A clock that ends below what the CPU is rated to sustain
# is a machine that was not itself; where the kernel publishes no sustained
# clock, half the rated maximum is a coarse line that a loaded core on a
# mainstream part stays well above. The ratio is recorded either way, so a
# reader with a stricter line for their own part can apply it.
RATED_FLOOR = 0.5


def _khz(pattern: str) -> list[int]:
    """The integer kHz values the kernel publishes under a sysfs glob."""
    values = []
    for path in glob.glob(pattern):
        try:
            with open(path) as fh:
                values.append(int(fh.read().strip()))
        except (OSError, ValueError):
            continue
    return values


def _cpufreq_khz() -> list[int]:
    return _khz("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq")


def rated_max_mhz() -> float | None:
    """The highest clock this CPU can reach, or None where the kernel does not say.

    cpuinfo_max_freq is the boost ceiling, not the clock a loaded core keeps:
    the same core idles at 5.1 GHz here and settles near 3.6 GHz under load.
    """
    values = _khz("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/cpuinfo_max_freq")
    return max(values) / 1000.0 if values else None


def nominal_mhz() -> float | None:
    """The clock a loaded core is rated to keep, where the kernel publishes one.

    base_frequency, or the ACPI CPPC nominal frequency (MHz) on the machines
    that publish that instead. Absent on most kernels, which is why the rated
    maximum is the fallback.
    """
    values = _khz("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/base_frequency")
    if not values:
        values = [mhz * 1000
                  for mhz in _khz("/sys/devices/system/cpu/cpu[0-9]*/acpi_cppc/nominal_freq")]
    return max(values) / 1000.0 if values else None


def _cpuinfo_mhz() -> list[float]:
    values = []
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("cpu MHz"):
                    _, _, raw = line.partition(":")
                    try:
                        values.append(float(raw))
                    except ValueError:
                        continue
    except OSError:
        pass
    return values


def clock_source() -> str:
    if _cpufreq_khz():
        return "cpufreq"
    if _cpuinfo_mhz():
        return "cpuinfo"
    return "unavailable"


def read_clocks_mhz() -> list[float]:
    """Prefer cpufreq (accurate, per-core) and fall back to /proc/cpuinfo."""
    khz = _cpufreq_khz()
    if khz:
        return [k / 1000.0 for k in khz]
    return _cpuinfo_mhz()


def read_temps_c() -> dict[str, float]:
    temps: dict[str, float] = {}
    try:
        for sensor, entries in (psutil.sensors_temperatures() or {}).items():
            for entry in entries:
                if entry.current:
                    temps[f"{sensor}:{entry.label or 'core'}"] = float(entry.current)
    except (AttributeError, NotImplementedError):
        pass
    if not temps:
        for path in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
            try:
                with open(path) as fh:
                    milli = int(fh.read().strip())
                temps[os.path.basename(os.path.dirname(path))] = milli / 1000.0
            except (OSError, ValueError):
                continue
    return temps


@dataclass(slots=True)
class Snapshot:
    at: float
    clocks_mhz: list[float] = field(default_factory=list)
    temps_c: dict[str, float] = field(default_factory=dict)

    @property
    def max_clock(self) -> float:
        return max(self.clocks_mhz, default=0.0)

    @property
    def max_temp(self) -> float:
        return max(self.temps_c.values(), default=0.0)


class ThermalMonitor:
    """Watches clocks and temperatures for the lifetime of one cell."""

    def __init__(self, interval: float = 1.0) -> None:
        self.interval = interval
        self.samples: list[Snapshot] = []
        self.started_wall = datetime.now(UTC)
        self._t0 = time.perf_counter()

    def sample(self) -> None:
        self.samples.append(
            Snapshot(at=time.time(), clocks_mhz=read_clocks_mhz(), temps_c=read_temps_c())
        )

    async def watch(self, stop: asyncio.Event) -> None:
        self.sample()
        while not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), timeout=self.interval)
            except TimeoutError:
                self.sample()

    def report(self) -> dict:
        if not self.samples:
            self.sample()
        t0 = self.samples[0].at
        settled = [s for s in self.samples if s.at - t0 >= SETTLE_S] or self.samples
        start, end = settled[0], settled[-1]
        per_sample_max = [s.max_clock for s in self.samples if s.clocks_mhz]
        temps = [t for s in self.samples for t in s.temps_c.values()]

        start_max = start.max_clock
        end_max = end.max_clock
        ratio = (end_max / start_max) if start_max else 1.0
        peak_c = max(temps, default=0.0)
        rated = rated_max_mhz()
        nominal = nominal_mhz()

        reasons: list[str] = []
        if start_max and ratio < CLOCK_DROP:
            reasons.append(f"clock fell {start_max:.0f} -> {end_max:.0f} MHz")
        if end_max and nominal and end_max < nominal:
            reasons.append(f"ended at {end_max:.0f} MHz, below the {nominal:.0f} MHz "
                           f"this CPU is rated to sustain")
        elif end_max and rated and end_max < rated * RATED_FLOOR:
            reasons.append(f"ended at {end_max:.0f} MHz, {end_max / rated:.0%} of the "
                           f"{rated:.0f} MHz this CPU can reach")
        if peak_c >= HOT_C:
            reasons.append(f"peak {peak_c:.0f}C")

        return {
            "started_at": self.started_wall.isoformat(),
            "duration_s": round(time.perf_counter() - self._t0, 2),
            "clock_source": clock_source(),
            "clock_mhz_start_max": round(start_max, 1),
            "clock_mhz_end_max": round(end_max, 1),
            "clock_mhz_lowest_max": round(min(per_sample_max, default=0.0), 1),
            "clock_ratio": round(ratio, 3),
            "clock_mhz_rated_max": round(rated, 1) if rated else None,
            "clock_mhz_nominal": round(nominal, 1) if nominal else None,
            "clock_ratio_rated": round(end_max / rated, 3) if rated and end_max else None,
            "temp_c_start_max": round(start.max_temp, 1),
            "temp_c_peak": round(peak_c, 1),
            "temp_c_end_max": round(end.max_temp, 1),
            "sensors": sorted(end.temps_c),
            "samples": len(self.samples),
            "throttled": bool(reasons),
            "throttle_reasons": reasons,
        }
