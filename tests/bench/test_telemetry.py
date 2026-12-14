"""CPU clock and thermal telemetry: when a run is throttled, and when it only looks like it.

This machine is a laptop APU, and a throttled run is a wrong run rather than a
slow one. The samples here are fixed, so the report is judged on what it makes
of them: a clock that fell, a peak that is too hot, a clock held down from the
start, and a clock that merely settled where boost decay leaves it.
"""

from __future__ import annotations

import pytest

from istari.bench import telemetry as tel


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
