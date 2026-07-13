"""Synthetic control: what would the treated unit have done without treatment?

Donor weights live on the probability simplex and minimize pre-period
outcome distance (Abadie/Diamond/Hainmueller, outcomes-only variant).
The solver is accelerated projected gradient descent (FISTA — plain PGD
crawls when donor series are near-parallel) — deterministic and every step
defensible. Inference is Abadie's in-space placebo test: refit pretending
each donor was treated and rank post/pre RMSPE ratios.

ponytail: no covariate V-matrix — pre-period outcomes only; add covariates
if a real engagement ever needs them.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .data import SchemaError, require_columns

MIN_DONORS = 5
MIN_PRE_PERIODS = 5


def project_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection onto {w : w >= 0, sum w = 1} (Duchi et al. 2008)."""
    v = np.asarray(v, float)
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    idx = np.arange(1, len(v) + 1)
    rho = np.nonzero(u - (css - 1.0) / idx > 0)[0][-1]
    tau = (css[rho] - 1.0) / (rho + 1)
    return np.maximum(v - tau, 0.0)


def fit_weights(X: np.ndarray, target: np.ndarray,
                n_iter: int = 20_000, tol: float = 1e-12) -> np.ndarray:
    """min ||X w - target||^2 on the simplex.

    FISTA (Beck & Teboulle 2009): projected gradient with Nesterov momentum,
    step 1/L with L the largest eigenvalue of X'X. O(1/k^2) — plain PGD is
    O(1/k) and visibly fails to converge on near-parallel donor series.
    """
    import math

    X = np.asarray(X, float)
    target = np.asarray(target, float)
    k = X.shape[1]
    w = np.full(k, 1.0 / k)
    z = w.copy()
    t_mom = 1.0
    L = np.linalg.norm(X, 2) ** 2 + 1e-12
    for _ in range(n_iter):
        w_new = project_simplex(z - (X.T @ (X @ z - target)) / L)
        t_new = (1.0 + math.sqrt(1.0 + 4.0 * t_mom * t_mom)) / 2.0
        z = w_new + (t_mom - 1.0) / t_new * (w_new - w)
        if np.abs(w_new - w).max() < tol:
            return w_new
        w, t_mom = w_new, t_new
    return w


def _rmspe(gap: np.ndarray) -> float:
    return float(np.sqrt(np.mean(gap ** 2)))


@dataclass
class SynthResult:
    treated_unit: str
    weights: dict            # donor -> weight (only weights > 0.001 reported)
    pre_rmspe: float
    post_rmspe: float
    rmspe_ratio: float
    placebo_p: float
    n_donors: int
    times: list
    observed: list
    synthetic: list
    gap: list
    effect_avg_post: float
    treat_time: float
    n_dropped: int = 0
    warnings: list[str] = field(default_factory=list)


def analyze_synth(rows: list[dict], *, unit: str = "unit", time: str = "time",
                  y: str = "y", treated_unit: str, treat_time: float) -> SynthResult:
    require_columns(rows, [unit, time, y])
    clean = [r for r in rows if None not in (r[unit], r[time], r[y])]

    times = sorted({r[time] for r in clean})
    series: dict = {}
    for r in clean:
        series.setdefault(r[unit], {})[r[time]] = r[y]

    if treated_unit not in series:
        raise SchemaError(f"treated unit '{treated_unit}' not found in '{unit}' column")
    if any(t not in series[treated_unit] for t in times):
        raise SchemaError(f"treated unit '{treated_unit}' has gaps in its series")

    warnings: list[str] = []
    donors = sorted(u for u in series
                    if u != treated_unit and all(t in series[u] for t in times))
    incomplete = len(series) - 1 - len(donors)
    if incomplete:
        warnings.append(f"dropped {incomplete} donor(s) with incomplete series")

    pre_times = [t for t in times if t < treat_time]
    post_times = [t for t in times if t >= treat_time]
    if len(pre_times) < MIN_PRE_PERIODS:
        raise SchemaError(f"only {len(pre_times)} pre-periods; synthetic control "
                          f"needs >= {MIN_PRE_PERIODS} to fit credible weights")
    if not post_times:
        raise SchemaError(f"no observations at or after treat_time={treat_time}")
    if len(donors) < MIN_DONORS:
        raise SchemaError(f"donor pool too thin ({len(donors)}, need >= {MIN_DONORS})")

    def matrix(units, ts):
        return np.array([[series[u][t] for u in units] for t in ts], float)

    def ratio_for(target_unit: str, pool: list[str]) -> tuple[float, np.ndarray]:
        X_pre = matrix(pool, pre_times)
        target_pre = np.array([series[target_unit][t] for t in pre_times])
        w = fit_weights(X_pre, target_pre)
        obs = np.array([series[target_unit][t] for t in times])
        syn = matrix(pool, times) @ w
        gap = obs - syn
        pre = _rmspe(gap[:len(pre_times)])
        post = _rmspe(gap[len(pre_times):])
        # Near-perfect pre-fits make the ratio explode from noise alone;
        # floor the denominator at 1% of the target's own pre-period sd.
        floor = max(1e-9, 0.01 * float(np.std(target_pre, ddof=1)))
        return post / max(pre, floor), w

    treated_ratio, w = ratio_for(treated_unit, donors)
    obs = np.array([series[treated_unit][t] for t in times])
    syn = matrix(donors, times) @ w
    gap = obs - syn
    pre_rmspe = _rmspe(gap[:len(pre_times)])
    post_rmspe = _rmspe(gap[len(pre_times):])

    # In-space placebos: pretend each donor was treated, rank RMSPE ratios.
    placebo_ratios = [ratio_for(d, [o for o in donors if o != d])[0] for d in donors]
    placebo_p = (1 + sum(r >= treated_ratio for r in placebo_ratios)) / (len(donors) + 1)

    if pre_rmspe > 0.2 * float(np.std(obs[:len(pre_times)], ddof=1) + 1e-12):
        warnings.append("pre-period fit is loose (RMSPE > 20% of the treated unit's "
                        "own variation) — read the gap as indicative, not precise")

    return SynthResult(
        treated_unit=str(treated_unit),
        weights={d: round(float(wi), 4) for d, wi in zip(donors, w) if wi > 1e-3},
        pre_rmspe=pre_rmspe, post_rmspe=post_rmspe,
        rmspe_ratio=treated_ratio, placebo_p=float(placebo_p),
        n_donors=len(donors),
        times=[float(t) for t in times],
        observed=[float(v) for v in obs],
        synthetic=[float(v) for v in syn],
        gap=[float(v) for v in gap],
        effect_avg_post=float(np.mean(gap[len(pre_times):])),
        treat_time=float(treat_time), n_dropped=incomplete, warnings=warnings)
