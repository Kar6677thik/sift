"""Paired significance tests over per-query metric values.

Every quality claim compares two systems on the *same* queries, so the tests are paired: the
unit of resampling is the query. Bootstrap gives a confidence interval for the mean difference;
the randomisation (sign-flip) test gives a p-value; Holm controls the family-wise error when many
pairs are compared (Smucker, Allan and Carterette, CIKM 2007, recommend randomisation tests for
IR evaluation).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from sift.domain.errors import InvalidInputError

if TYPE_CHECKING:
    from collections.abc import Sequence

DEFAULT_RESAMPLES = 10_000
DEFAULT_CONFIDENCE = 0.95


@dataclass(frozen=True, slots=True)
class PairedComparison:
    """Mean difference ``b - a`` with a bootstrap CI and a two-sided randomisation p-value."""

    mean_a: float
    mean_b: float
    diff: float
    ci_low: float
    ci_high: float
    p_value: float
    n: int


def _paired(a: Sequence[float], b: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    if xa.shape != xb.shape or xa.ndim != 1 or xa.size == 0:
        msg = f"need two equal-length, non-empty 1-d samples, got {xa.shape} and {xb.shape}"
        raise InvalidInputError(msg)
    return xa, xb


def bootstrap_ci(
    a: Sequence[float],
    b: Sequence[float],
    *,
    seed: int,
    resamples: int = DEFAULT_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean paired difference ``b - a``."""
    xa, xb = _paired(a, b)
    d = xb - xa
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(resamples, d.size))
    means = d[idx].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return float(low), float(high)


def randomisation_test(
    a: Sequence[float], b: Sequence[float], *, seed: int, resamples: int = DEFAULT_RESAMPLES
) -> float:
    """Two-sided paired sign-flip test of H0: mean difference is 0.

    Uses the (count + 1) / (resamples + 1) estimator so the p-value is never exactly 0.
    """
    xa, xb = _paired(a, b)
    d = xb - xa
    observed = abs(d.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(resamples, d.size))
    null = np.abs((signs * d).mean(axis=1))
    count = int(np.count_nonzero(null >= observed - 1e-12))
    return (count + 1) / (resamples + 1)


def compare(
    a: Sequence[float], b: Sequence[float], *, seed: int, resamples: int = DEFAULT_RESAMPLES
) -> PairedComparison:
    """Full paired comparison of system ``b`` against system ``a``."""
    xa, xb = _paired(a, b)
    low, high = bootstrap_ci(xa.tolist(), xb.tolist(), seed=seed, resamples=resamples)
    p = randomisation_test(xa.tolist(), xb.tolist(), seed=seed + 1, resamples=resamples)
    return PairedComparison(
        mean_a=float(xa.mean()),
        mean_b=float(xb.mean()),
        diff=float((xb - xa).mean()),
        ci_low=low,
        ci_high=high,
        p_value=p,
        n=int(xa.size),
    )


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the input order (monotone, capped at 1)."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted
