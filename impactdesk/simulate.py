"""Calibration lab: does the engine's uncertainty mean what it says?

Thousands of simulated experiments with KNOWN true effects, pushed through
the exact same analyze_ab path users run. Measured:

- false-positive rate under a true null (should be ~ alpha),
- 95% CI coverage of the true effect (should be ~95%),
- power at the designed MDE (should be ~80%, since the MDE is chosen for it),
- bias of the effect estimate (should be ~0),
- CUPED variance reduction at corr 0.6 (should be ~36%).

The README quotes this report with its exact simulation counts — never
aspirational numbers.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .experiment import analyze_ab, norm_ppf

SIGMA = 3.0
RHO = 0.6


def _one(seed: int, n: int, lift: float, rho: float, n_res: int):
    rng = np.random.default_rng(seed)
    rows = []
    for g, shift in (("control", 0.0), ("treat", lift)):
        z = rng.normal(0, 1, n)
        y = SIGMA * (rho * z + math.sqrt(1 - rho * rho) * rng.normal(0, 1, n)) + shift
        pre = z  # standardized pre-period covariate, corr(pre, y) = rho
        rows += [{"group": g, "y": float(a), "pre": float(b)} for a, b in zip(y, pre)]
    return analyze_ab(rows, "y", pre_col="pre" if rho else None,
                      n_boot=n_res, n_perm=n_res, seed=seed + 1)


def calibrate(n_sims: int = 2000, n: int = 2000, seed: int = 13,
              quick: bool = False) -> dict:
    n_res = 2000
    if quick:
        n_sims, n, n_res = 200, 1000, 500

    # MDE designed for 80% power at this n — power near 80% then validates
    # the power analysis itself.
    mde = (norm_ppf(0.975) + norm_ppf(0.8)) * SIGMA * math.sqrt(2.0 / n)

    fp = 0
    covered = powered = 0
    biases = []
    vrs = []
    cuped_covered = 0
    for i in range(n_sims):
        base = seed * 1_000_003 + i * 7919
        null = _one(base, n, 0.0, 0.0, n_res)
        if null.p_value < 0.05:
            fp += 1
        eff = _one(base + 1, n, mde, 0.0, n_res)
        covered += eff.ci_low <= mde <= eff.ci_high
        powered += eff.p_value < 0.05
        biases.append(eff.effect_abs - mde)
        cup = _one(base + 2, n, mde, RHO, n_res)
        vrs.append(cup.cuped.var_reduction_pct)
        cuped_covered += cup.ci_low <= mde <= cup.ci_high

    report = {
        "n_sims": n_sims,
        "n_per_arm": n,
        "n_resamples": n_res,
        "sigma": SIGMA,
        "mde": round(mde, 4),
        "null_fpr_pct": round(100 * fp / n_sims, 2),
        "coverage_pct": round(100 * covered / n_sims, 2),
        "power_pct": round(100 * powered / n_sims, 2),
        "mean_bias": round(float(np.mean(biases)), 5),
        "bias_pct_of_mde": round(100 * float(np.mean(biases)) / mde, 2),
        "cuped_rho": RHO,
        "cuped_vr_pct": round(float(np.mean(vrs)), 1),
        "cuped_coverage_pct": round(100 * cuped_covered / n_sims, 2),
        "seed": seed,
    }
    return report


def write_report(report: dict, path: str | Path = "data/calibration.json") -> None:
    Path(path).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    print(json.dumps(calibrate(quick=True), indent=2))
