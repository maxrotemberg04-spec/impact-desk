"""Randomized-experiment engine: power, Welch t, permutation p, bootstrap CI, CUPED.

Design rule: inference is resampling-based — permutation tests and bootstrap
percentile intervals are exact under the null / assumption-light, so there
are no distribution tables and no scipy anywhere. The only closed form is
the power-analysis normal approximation, built on stdlib math.erf with a
bisection inverse.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .data import SchemaError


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


def welch(x, y) -> tuple[float, float]:
    """Welch t statistic and Welch–Satterthwaite degrees of freedom."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n1, n2 = len(x), len(y)
    if n1 < 2 or n2 < 2:
        raise SchemaError("need at least 2 observations per group")
    v1, v2 = x.var(ddof=1) / n1, y.var(ddof=1) / n2
    if v1 + v2 == 0:
        raise SchemaError("metric has zero variance in both arms — nothing to test")
    t = (x.mean() - y.mean()) / math.sqrt(v1 + v2)
    df = (v1 + v2) ** 2 / (v1 ** 2 / (n1 - 1) + v2 ** 2 / (n2 - 1))
    return float(t), float(df)


def permutation_p(x, y, n_perm: int = 10_000, seed: int = 7) -> float:
    """Two-sided permutation p for the difference in means.

    Exact under the null of exchangeability. The +1 in numerator and
    denominator is the standard correction (Phipson & Smyth 2010) so p
    is never reported as exactly 0.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    pooled = np.concatenate([x, y])
    obs = abs(x.mean() - y.mean())
    n1 = len(x)
    hits = 0
    for _ in range(n_perm):
        rng.shuffle(pooled)
        hits += abs(pooled[:n1].mean() - pooled[n1:].mean()) >= obs
    return (hits + 1) / (n_perm + 1)


def bootstrap_ci_diff(x, y, n_boot: int = 10_000, alpha: float = 0.05,
                      seed: int = 7, chunk: int = 256) -> tuple[float, float]:
    """Percentile bootstrap CI for mean(x) - mean(y).

    Resampling is chunked so the index matrices stay small on big inputs.
    ponytail: percentile interval, BCa if coverage ever measurably suffers.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    diffs = np.empty(n_boot)
    done = 0
    while done < n_boot:
        k = min(chunk, n_boot - done)
        bx = x[rng.integers(0, len(x), (k, len(x)))].mean(axis=1)
        by = y[rng.integers(0, len(y), (k, len(y)))].mean(axis=1)
        diffs[done:done + k] = bx - by
        done += k
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


@dataclass
class CupedInfo:
    theta: float
    var_reduction_pct: float


def cuped_adjust(y, pre) -> tuple[np.ndarray, CupedInfo]:
    """CUPED (Deng et al. 2013): y_adj = y - theta*(pre - mean(pre)).

    theta = cov(pre, y) / var(pre), computed on the pooled sample so both
    arms get the same adjustment; the group mean difference is unbiased
    and its variance shrinks by roughly corr(pre, y)^2.
    """
    y = np.asarray(y, float)
    pre = np.asarray(pre, float)
    if pre.var(ddof=1) == 0:
        raise SchemaError("CUPED pre-metric has zero variance")
    theta = float(np.cov(pre, y, ddof=1)[0, 1] / pre.var(ddof=1))
    y_adj = y - theta * (pre - pre.mean())
    vr = (1.0 - y_adj.var(ddof=1) / y.var(ddof=1)) * 100.0
    return y_adj, CupedInfo(theta=theta, var_reduction_pct=float(vr))


@dataclass
class AbResult:
    metric: str
    kind: str            # "binary" | "continuous"
    treat_label: str
    control_label: str
    n_treat: int
    n_control: int
    mean_treat: float
    mean_control: float
    effect_abs: float    # mean_treat - mean_control (raw metric units)
    effect_rel_pct: float | None
    ci_low: float
    ci_high: float
    p_value: float
    t_stat: float
    df: float
    alpha: float
    cuped: CupedInfo | None
    required_n_80: int | None   # per-arm n to detect the observed effect at 80% power
    n_boot: int = 10_000
    n_perm: int = 10_000
    seed: int = 7
    warnings: list[str] = field(default_factory=list)


def analyze_ab(rows: list[dict], metric_col: str, group_col: str = "group",
               pre_col: str | None = None, treat_label: str | None = None, *,
               alpha: float = 0.05, n_boot: int = 10_000, n_perm: int = 10_000,
               seed: int = 7) -> AbResult:
    """Analyze a two-group randomized experiment from row dicts."""
    from .data import require_columns
    require_columns(rows, [metric_col, group_col] + ([pre_col] if pre_col else []))

    groups = sorted({r[group_col] for r in rows if r[group_col] is not None})
    if len(groups) != 2:
        raise SchemaError(f"expected exactly 2 groups in '{group_col}', got: {groups}")
    if treat_label is None:
        treat_label = groups[1]
    if treat_label not in groups:
        raise SchemaError(f"treat label '{treat_label}' not in groups {groups}")
    control_label = groups[0] if treat_label == groups[1] else groups[1]

    def col(label, name):
        vals = [r[name] for r in rows if r[group_col] == label and r[name] is not None]
        return np.asarray(vals, float)

    y_t, y_c = col(treat_label, metric_col), col(control_label, metric_col)
    warnings: list[str] = []
    if min(len(y_t), len(y_c)) < 30:
        warnings.append(f"underpowered pilot (n={min(len(y_t), len(y_c))} in the "
                        "smaller arm): treat results as directional only")

    cuped_info = None
    if pre_col is not None:
        pre_t, pre_c = col(treat_label, pre_col), col(control_label, pre_col)
        if len(pre_t) != len(y_t) or len(pre_c) != len(y_c):
            raise SchemaError(f"pre-metric '{pre_col}' has missing values; CUPED "
                              "needs it for every row")
        y_all, info = cuped_adjust(np.concatenate([y_t, y_c]),
                                   np.concatenate([pre_t, pre_c]))
        y_t_a, y_c_a = y_all[:len(y_t)], y_all[len(y_t):]
        cuped_info = info
    else:
        y_t_a, y_c_a = y_t, y_c

    kind = "binary" if set(np.unique(np.concatenate([y_t, y_c]))) <= {0.0, 1.0} else "continuous"
    mean_t, mean_c = float(y_t.mean()), float(y_c.mean())
    effect = float(y_t_a.mean() - y_c_a.mean())
    t_stat, df = welch(y_t_a, y_c_a)
    p = permutation_p(y_t_a, y_c_a, n_perm=n_perm, seed=seed)
    ci_low, ci_high = bootstrap_ci_diff(y_t_a, y_c_a, n_boot=n_boot, alpha=alpha, seed=seed)

    required = None
    if abs(effect) > 1e-12:
        if kind == "binary":
            base = min(max(mean_c, 1e-6), 1 - 1e-6)
            mde = abs(effect) if base + abs(effect) < 1 else 1 - base - 1e-6
            required = required_n_two_proportions(base, mde, alpha=alpha)
        else:
            pooled_sd = float(np.concatenate([y_t_a, y_c_a]).std(ddof=1))
            if pooled_sd > 0:
                required = required_n_two_means(pooled_sd, abs(effect), alpha=alpha)

    return AbResult(
        metric=metric_col, kind=kind,
        treat_label=str(treat_label), control_label=str(control_label),
        n_treat=len(y_t), n_control=len(y_c),
        mean_treat=mean_t, mean_control=mean_c,
        effect_abs=effect,
        effect_rel_pct=(effect / mean_c * 100.0) if mean_c != 0 else None,
        ci_low=ci_low, ci_high=ci_high, p_value=float(p),
        t_stat=t_stat, df=df, alpha=alpha,
        cuped=cuped_info, required_n_80=required,
        n_boot=n_boot, n_perm=n_perm, seed=seed, warnings=warnings)
