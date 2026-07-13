"""Randomized-experiment engine: power, Welch t, permutation p, bootstrap CI, CUPED.

Design rule: inference is resampling-based — permutation tests and bootstrap
percentile intervals are exact under the null / assumption-light, so there
are no distribution tables and no scipy anywhere. The only closed form is
the power-analysis normal approximation, built on stdlib math.erf with a
bisection inverse.
"""
from __future__ import annotations

import math


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_ppf(q: float) -> float:
    """Inverse standard normal CDF by bisection on erf (|err| < 1e-9).

    ponytail: bisection over a rational approximation — monotone, ~60
    iterations, impossible to get subtly wrong.
    """
    if not 0.0 < q < 1.0:
        raise ValueError("q must be in (0, 1)")
    lo, hi = -10.0, 10.0
    while hi - lo > 1e-10:
        mid = (lo + hi) / 2
        if norm_cdf(mid) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def required_n_two_proportions(p_base: float, mde_abs: float,
                               alpha: float = 0.05, power: float = 0.8) -> int:
    """Per-arm n to detect an absolute lift of `mde_abs` on a base rate.

    Unpooled normal approximation:
        n = (z_{1-a/2} + z_power)^2 * (p1(1-p1) + p2(1-p2)) / mde^2
    """
    p2 = p_base + mde_abs
    if not (0.0 < p_base < 1.0 and 0.0 < p2 < 1.0):
        raise ValueError("rates must stay inside (0, 1)")
    z = norm_ppf(1 - alpha / 2) + norm_ppf(power)
    var = p_base * (1 - p_base) + p2 * (1 - p2)
    return math.ceil(z * z * var / (mde_abs * mde_abs))


def required_n_two_means(sd: float, mde_abs: float,
                         alpha: float = 0.05, power: float = 0.8) -> int:
    """Per-arm n to detect a mean shift of `mde_abs` given outcome sd."""
    if sd <= 0 or mde_abs == 0:
        raise ValueError("sd must be > 0 and mde nonzero")
    z = norm_ppf(1 - alpha / 2) + norm_ppf(power)
    return math.ceil(z * z * 2 * sd * sd / (mde_abs * mde_abs))
