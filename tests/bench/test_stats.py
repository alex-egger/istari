"""Percentiles, without a dependency.

An empty sample, one sample, and a tail interpolated between its neighbours:
with the four requests a quick cell makes, a nearest-rank p95 is just the
maximum, and a tail-latency claim should not rest on the maximum.
"""

from __future__ import annotations

import pytest

from istari.bench import stats


def test_pct_of_empty_is_zero():
    assert stats.pct([], 0.5) == 0.0


def test_pct_single_value():
    assert stats.pct([7.0], 0.95) == 7.0


def test_pct_median_and_tail():
    values = [1.0, 2.0, 3.0, 4.0, 100.0]
    assert stats.pct(values, 0.5) == 3.0
    assert stats.pct(values, 0.95) > 4.0


def test_pct_interpolates_between_points():
    assert stats.pct([0.0, 10.0], 0.5) == pytest.approx(5.0)
