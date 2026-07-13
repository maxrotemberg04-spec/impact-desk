"""Difference-in-differences (2x2) with unit block bootstrap and a trends check.

The estimate is the classic interaction of group x period on unit-level
means. Inference resamples whole units (block bootstrap), which respects
within-unit correlation. When at least two pre-periods exist the parallel
trends assumption is *tested*; with one pre-period it is *named* — never
silently assumed.

ponytail: 2x2 only — staggered adoption is Goodman-Bacon territory, phase-2.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .data import SchemaError, require_columns


@dataclass
class DidResult:
    estimate: float
    ci_low: float
    ci_high: float
    p_value: float
    n_units: int
    n_treated: int
    n_pre_periods: int
    n_post_periods: int
    cell_means: dict          # treated_pre, treated_post, control_pre, control_post
    trends: str               # "tested-ok" | "tested-violated" | "assumed-untestable"
    trends_gap: float | None  # treated pre-slope minus control pre-slope
    trends_ci: tuple | None
    causal: bool
    alpha: float
    n_boot: int = 5000
    seed: int = 7
    n_dropped: int = 0
    warnings: list[str] = field(default_factory=list)


def _slope(times: np.ndarray, values: np.ndarray) -> float:
    t = times - times.mean()
    return float((t * (values - values.mean())).sum() / (t * t).sum())


def analyze_did(rows: list[dict], *, unit: str = "unit", time: str = "time",
                y: str = "y", treated: str = "treated", treat_time: float,
                alpha: float = 0.05, n_boot: int = 5000, seed: int = 7) -> DidResult:
    require_columns(rows, [unit, time, y, treated])
    clean = [r for r in rows if None not in (r[unit], r[time], r[y], r[treated])]

    # unit -> (is_treated, {pre: [...], post: [...]})
    units: dict = {}
    for r in clean:
        rec = units.setdefault(r[unit], {"treated": bool(r[treated]), "pre": [], "post": [],
                                         "pre_t": [], "pre_y": []})
        if bool(r[treated]) != rec["treated"]:
            raise SchemaError(f"unit '{r[unit]}' switches treatment status mid-panel — "
                              "2x2 DiD needs stable groups")
        if r[time] >= treat_time:
            rec["post"].append(r[y])
        else:
            rec["pre"].append(r[y])
            rec["pre_t"].append(r[time])
            rec["pre_y"].append(r[y])

    warnings: list[str] = []
    complete = {u: rec for u, rec in units.items() if rec["pre"] and rec["post"]}
    dropped = len(units) - len(complete)
    if dropped:
        warnings.append(f"dropped {dropped} unit(s) missing a pre or post observation")
    if not complete:
        raise SchemaError("no unit has both pre and post observations around "
                          f"treat_time={treat_time}")

    t_units = [u for u, rec in complete.items() if rec["treated"]]
    c_units = [u for u, rec in complete.items() if not rec["treated"]]
    if not t_units or not c_units:
        raise SchemaError("need both treated and control units; got "
                          f"{len(t_units)} treated / {len(c_units)} control")

    pre_mean = {u: float(np.mean(rec["pre"])) for u, rec in complete.items()}
    post_mean = {u: float(np.mean(rec["post"])) for u, rec in complete.items()}
    delta = {u: post_mean[u] - pre_mean[u] for u in complete}

    def estimate_for(ts: list, cs: list) -> float:
        return float(np.mean([delta[u] for u in ts]) - np.mean([delta[u] for u in cs]))

    est = estimate_for(t_units, c_units)
    cell_means = {
        "treated_pre": float(np.mean([pre_mean[u] for u in t_units])),
        "treated_post": float(np.mean([post_mean[u] for u in t_units])),
        "control_pre": float(np.mean([pre_mean[u] for u in c_units])),
        "control_post": float(np.mean([post_mean[u] for u in c_units])),
    }

    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        bt = rng.choice(t_units, len(t_units), replace=True)
        bc = rng.choice(c_units, len(c_units), replace=True)
        boots[i] = estimate_for(list(bt), list(bc))
    ci_low, ci_high = (float(q) for q in np.quantile(boots, [alpha / 2, 1 - alpha / 2]))
    p = 2 * min((np.sum(boots <= 0) + 1) / (n_boot + 1),
                (np.sum(boots >= 0) + 1) / (n_boot + 1))
    p = float(min(p, 1.0))

    # Parallel trends: testable only with >= 2 distinct pre-periods.
    pre_times = sorted({r[time] for r in clean if r[time] < treat_time})
    post_times = sorted({r[time] for r in clean if r[time] >= treat_time})
    trends_gap = trends_ci = None
    if len(pre_times) >= 2:
        def slope_gap(ts: list, cs: list) -> float:
            def group_slope(us):
                per_t = {t: [] for t in pre_times}
                for u in us:
                    for t, v in zip(complete[u]["pre_t"], complete[u]["pre_y"]):
                        per_t[t].append(v)
                tt = np.array([t for t in pre_times if per_t[t]])
                vv = np.array([np.mean(per_t[t]) for t in pre_times if per_t[t]])
                return _slope(tt, vv)
            return group_slope(ts) - group_slope(cs)

        trends_gap = slope_gap(t_units, c_units)
        gaps = np.empty(1000)
        for i in range(1000):
            bt = rng.choice(t_units, len(t_units), replace=True)
            bc = rng.choice(c_units, len(c_units), replace=True)
            gaps[i] = slope_gap(list(bt), list(bc))
        trends_ci = tuple(float(q) for q in np.quantile(gaps, [alpha / 2, 1 - alpha / 2]))
        if trends_ci[0] > 0 or trends_ci[1] < 0:
            trends = "tested-violated"
            warnings.append("pre-period trends diverge; the DiD estimate does not "
                            "have a causal interpretation here")
        else:
            trends = "tested-ok"
    else:
        trends = "assumed-untestable"
        warnings.append("only one pre-period: parallel trends is assumed, not tested — "
                        "the estimate is causal only under that assumption")

    return DidResult(
        estimate=est, ci_low=ci_low, ci_high=ci_high, p_value=p,
        n_units=len(complete), n_treated=len(t_units),
        n_pre_periods=len(pre_times), n_post_periods=len(post_times),
        cell_means=cell_means, trends=trends, trends_gap=trends_gap,
        trends_ci=trends_ci, causal=(trends != "tested-violated"),
        alpha=alpha, n_boot=n_boot, seed=seed, n_dropped=dropped,
        warnings=warnings)
