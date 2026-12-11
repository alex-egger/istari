"""Percentiles, without a dependency.

Interpolated between the two neighbouring samples: with the four requests a
quick cell makes, a nearest-rank p95 is just the maximum, and a tail-latency
claim should not rest on the maximum.
"""

from __future__ import annotations


def pct(values: list[float], p: float) -> float:
    """The p-th percentile of values, or 0.0 when there are none."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * p
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)
