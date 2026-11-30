"""
Metrics for the experiments:
- proportion: pass rate with a Wilson 95 % confidence interval.
- relative_errors: element-wise |estimated - truth| / truth, NaN where either value
    is missing (NaN) or truth <= 0.
- error_summary: summary of relative errors (NaN values are not counted).
- quantile_threshold: smallest threshold t such that at least `pass_rate` of the finite values are <= t.
- split_indices: random split of range(n) into (first, second) with round(n * fraction) items in `first`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from geometric_detection import FloatArray


class Proportion:
    """
    Successes / total with a Wilson score interval.
    `rate` and the interval are None if total == 0.
    """

    def __init__(self, successes: int, total: int, z: float = 1.96) -> None:
        if total < 0 or not 0 <= successes <= max(total, 0):
            raise ValueError(f"Invalid proportion {successes}/{total}")

        self.successes = successes
        self.total = total
        self.rate: float | None = None
        self.ci_low: float | None = None
        self.ci_high: float | None = None

        if total > 0:
            p = successes / total
            denom = 1 + z * z / total
            center = (p + z * z / (2 * total)) / denom
            half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
            self.rate = p
            self.ci_low = max(0.0, center - half)
            self.ci_high = min(1.0, center + half)

    def to_dict(self) -> dict[str, Any]:
        return {
            "successes": self.successes,
            "total": self.total,
            "rate": self.rate,
            "ci95_low": self.ci_low,
            "ci95_high": self.ci_high,
        }

    def __str__(self) -> str:
        if self.rate is None:
            return f"{self.successes}/{self.total} (n/a)"
        return (
            f"{self.successes}/{self.total} = {100 * self.rate:.1f}% "
            f"[95% CI {100 * (self.ci_low or 0):.1f}-{100 * (self.ci_high or 0):.1f}%]"
        )


def proportion(flags: ArrayLike, mask: ArrayLike | None = None) -> Proportion:
    """
    Proportion of True values in `flags`, counted only where `mask` is True
    (all if None).
    """

    f = np.asarray(flags, dtype=bool)
    m = np.ones_like(f) if mask is None else np.asarray(mask, dtype=bool)
    if m.shape != f.shape:
        raise ValueError(f"flags {f.shape} and mask {m.shape} differ in shape")

    return Proportion(int(np.count_nonzero(f & m)), int(np.count_nonzero(m)))


def relative_errors(estimated: ArrayLike, truth: ArrayLike) -> FloatArray:
    """
    |estimated - truth| / truth, element-wise. NaN where either value is missing (NaN) or truth <= 0.
    """

    est = np.asarray(estimated, dtype=np.float64)
    tru = np.asarray(truth, dtype=np.float64)
    out = np.full(np.broadcast(est, tru).shape, np.nan)
    ok = np.isfinite(est) & np.isfinite(tru) & (tru > 0)
    out[ok] = np.abs(est[ok] - tru[ok]) / tru[ok]

    return out


class ErrorSummary:
    """
    Summary of relative errors (NaN values not counted).
    """

    def __init__(self, errors: FloatArray, tolerances: tuple[float, ...]) -> None:
        finite = errors[np.isfinite(errors)]
        self.count = int(finite.size)
        self.median: float | None = float(np.median(finite)) if finite.size else None
        self.mean: float | None = float(np.mean(finite)) if finite.size else None
        self.p90: float | None = float(np.quantile(finite, 0.9)) if finite.size else None
        self.within = {tol: Proportion(int(np.count_nonzero(finite <= tol)), self.count) for tol in tolerances}

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "median": self.median,
            "mean": self.mean,
            "p90": self.p90,
            "within": {f"{tol:g}": p.to_dict() for tol, p in self.within.items()},
        }


def error_summary(errors: ArrayLike, tolerances: tuple[float, ...] = (0.05, 0.10, 0.20)) -> ErrorSummary:
    return ErrorSummary(np.asarray(errors, dtype=np.float64), tolerances)


def quantile_threshold(values: ArrayLike, pass_rate: float) -> float | None:
    """
    Smallest threshold t such that at least `pass_rate` of the finite values are <= t.
    None if there are no finite values. To be used on real photos only.
    """

    if not 0 < pass_rate <= 1:
        raise ValueError(f"pass_rate must be in (0, 1], got {pass_rate}")

    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return None

    return float(np.quantile(v, pass_rate, method="higher"))


def split_indices(n: int, fraction: float, rng: np.random.Generator) -> tuple[NDArray[np.int_], NDArray[np.int_]]:
    """
    Random sorted split of range(n) into (first, second) with
    round(n * fraction) items in `first`.
    """

    if not 0 < fraction < 1:
        raise ValueError(f"fraction must be in (0, 1), got {fraction}")

    perm = rng.permutation(n)
    k = round(n * fraction)

    return np.sort(perm[:k]), np.sort(perm[k:])
