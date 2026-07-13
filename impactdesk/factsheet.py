"""Turn analyzer results into FactSheets and decide the verdict — in code.

The LLM never chooses whether something "worked": the rules below do, from
confidence intervals and placebo ranks. `goal` says which direction is good
("increase" for conversion, "decrease" for cigarette sales), so the verdict
reads in business terms, not sign terms.
"""
from __future__ import annotations

import datetime

from .did import DidResult
from .experiment import AbResult
from .facts import FactSheet
from .synth import SynthResult


def _direction(effect: float, goal: str) -> bool:
    """True when the effect moved the metric the way the client wanted."""
    return effect > 0 if goal == "increase" else effect < 0


def _verdict_interval(effect, ci_low, ci_high, goal, required_n=None):
    if ci_low > 0 or ci_high < 0:  # interval excludes zero
        if _direction(effect, goal):
            return "worked", "the 95% interval excludes zero in the intended direction"
        return ("did-not-work",
                "the 95% interval excludes zero in the wrong direction — the change backfired")
    reason = "the 95% interval includes zero, so no effect is established"
    if required_n:
        reason += (f"; detecting an effect of the observed size at 80% power "
                   f"would need about {required_n:,} per arm")
    return "inconclusive", reason


def _verdict_synth(r: SynthResult, goal: str):
    if r.placebo_p <= 0.05:
        if _direction(r.effect_avg_post, goal):
            return "worked", ("the treated unit's post/pre gap is the most extreme "
                              "among all placebo runs")
        return "did-not-work", ("the gap is extreme versus placebos but points the "
                                "wrong way for the goal")
    if r.placebo_p <= 0.10:
        return "inconclusive", ("suggestive — the treated unit ranks near the top of "
                                "the placebo distribution but misses the 5% bar")
    return "inconclusive", "the observed gap sits inside the placebo noise band"


def build_sheet(result, *, study: str, source: str, goal: str = "increase") -> FactSheet:
    as_of = str(datetime.date.today())
    if isinstance(result, AbResult):
        sheet = FactSheet(study=study, design="ab", as_of=as_of)
        _fill_ab(sheet, result, source)
        sheet.verdict, sheet.verdict_reason = _verdict_interval(
            result.effect_abs, result.ci_low, result.ci_high, goal, result.required_n_80)
    elif isinstance(result, DidResult):
        sheet = FactSheet(study=study, design="did", as_of=as_of)
        _fill_did(sheet, result, source)
        if not result.causal:
            sheet.verdict = "not-causal"
            sheet.verdict_reason = ("pre-period trends diverge, so this comparison has "
                                    "no causal reading — redesign the measurement")
        else:
            sheet.verdict, sheet.verdict_reason = _verdict_interval(
                result.estimate, result.ci_low, result.ci_high, goal)
    elif isinstance(result, SynthResult):
        sheet = FactSheet(study=study, design="synth", as_of=as_of)
        _fill_synth(sheet, result, source)
        sheet.verdict, sheet.verdict_reason = _verdict_synth(result, goal)
    else:
        raise TypeError(f"no fact sheet builder for {type(result).__name__}")
    sheet.warnings = list(result.warnings)
    return sheet


def _fill_ab(sheet: FactSheet, r: AbResult, source: str) -> None:
    binary = r.kind == "binary"
    scale = 100.0 if binary else 1.0
    unit = "pp" if binary else "units"
    rate_unit = "%" if binary else "units"
    sheet.add("n_treat", f"users in '{r.treat_label}'", r.n_treat, "count", source)
    sheet.add("n_control", f"users in '{r.control_label}'", r.n_control, "count", source)
    sheet.add("rate_control", f"{r.metric} in '{r.control_label}'",
              r.mean_control * scale, rate_unit, source)
    sheet.add("rate_treat", f"{r.metric} in '{r.treat_label}'",
              r.mean_treat * scale, rate_unit, source)
    sheet.add("effect", f"absolute effect on {r.metric}", r.effect_abs * scale, unit,
              "difference in group means" + (" after CUPED adjustment" if r.cuped else ""))
    sheet.add("effect_rel_pct", "relative effect", r.effect_rel_pct, "%",
              "absolute effect over the control mean")
    sheet.add("ci_low", "95% CI, lower", r.ci_low * scale, unit,
              "percentile bootstrap over users")
    sheet.add("ci_high", "95% CI, upper", r.ci_high * scale, unit,
              "percentile bootstrap over users")
    sheet.add("p_value", "p-value", r.p_value, "p",
              "two-sided permutation test (exact under the null)")
    sheet.add("welch_t", "Welch t statistic", r.t_stat, "x", "hand-rolled Welch t")
    if r.cuped:
        sheet.add("cuped_theta", "CUPED theta", r.cuped.theta, "x",
                  "cov(pre, y) / var(pre) on the pooled sample")
        sheet.add("cuped_vr_pct", "variance removed by CUPED",
                  r.cuped.var_reduction_pct, "%", "CUPED (Deng et al. 2013)")
    sheet.add("required_n_80", "per-arm n for 80% power at the observed effect",
              r.required_n_80, "count", "normal-approximation power analysis")
    sheet.assumptions = {"alpha": r.alpha, "n_boot": r.n_boot,
                         "n_perm": r.n_perm, "seed": r.seed}


def _fill_did(sheet: FactSheet, r: DidResult, source: str) -> None:
    sheet.add("estimate", "diff-in-diff estimate", r.estimate, "units",
              "(treated post - pre) - (control post - pre), unit-level means")
    sheet.add("ci_low", "95% CI, lower", r.ci_low, "units", "block bootstrap over units")
    sheet.add("ci_high", "95% CI, upper", r.ci_high, "units", "block bootstrap over units")
    sheet.add("p_value", "bootstrap p-value", r.p_value, "p", "bootstrap inversion")
    sheet.add("n_units", "units in panel", r.n_units, "count", source)
    sheet.add("n_treated", "treated units", r.n_treated, "count", source)
    for cell, v in r.cell_means.items():
        sheet.add(f"mean_{cell}", f"mean, {cell.replace('_', ' ')}", v, "units", source)
    if r.trends_gap is not None:
        sheet.add("trends_gap", "pre-period slope gap (treated - control)",
                  r.trends_gap, "units", "least squares on pre-period group means")
    sheet.add("n_units_dropped", "units dropped (missing pre or post)",
              r.n_dropped if r.n_dropped else None, "count", source)
    sheet.assumptions = {"alpha": r.alpha, "n_boot": r.n_boot, "seed": r.seed,
                         "n_pre_periods": r.n_pre_periods,
                         "n_post_periods": r.n_post_periods}


def _fill_synth(sheet: FactSheet, r: SynthResult, source: str) -> None:
    sheet.add("effect_avg_post", "average post-period gap (observed - synthetic)",
              r.effect_avg_post, "units", "synthetic control gap")
    sheet.add("gap_end", "gap in the final period", r.gap[-1], "units",
              "synthetic control gap")
    sheet.add("placebo_p", "placebo p-value", r.placebo_p, "p",
              "rank of post/pre RMSPE ratio among in-space placebos")
    sheet.add("pre_rmspe", "pre-period fit (RMSPE)", r.pre_rmspe, "units", source)
    sheet.add("post_rmspe", "post-period RMSPE", r.post_rmspe, "units", source)
    sheet.add("n_donors", "donor pool size", r.n_donors, "count", source)
    sheet.add("n_donors_dropped", "donors dropped (incomplete series)",
              r.n_dropped if r.n_dropped else None, "count", source)
    for d, w in sorted(r.weights.items(), key=lambda kv: -kv[1])[:3]:
        sheet.add(f"weight_{d}_pct", f"synthetic weight on {d}", w * 100, "%",
                  "FISTA fit on pre-period outcomes")
    sheet.assumptions = {"treat_time": r.treat_time}
