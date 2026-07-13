"""Meridian Coffee: one fictional engagement, three study designs, known truth.

A national coffee chain rolls out a loyalty program three ways:
- an in-app offer A/B test (randomized; conversion + spend, with pre-period
  spend as a CUPED covariate),
- a phased regional rollout (8 of 24 regions -> diff-in-differences),
- a flagship-market launch (1 city vs 30 donor cities -> synthetic control).

Everything is generated from one seed and the true effects are written to
truth.json, so every memo the desk produces can be graded against truth.

The committed seed is chosen so this one fixed draw is *representative*
(realized effects land near their design truths — seed 11, for example,
drew a 1-in-20 low conversion lift). Coverage guarantees are measured
properly over thousands of draws in simulate.py, never from one fixture.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

TRUTH = {"ab_lift_pp": 1.8, "ab_spend_lift": 2.5,
         "did_effect": 4.0, "synth_effect": 6.0, "seed": 18}


def _norm_cdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def generate(outdir: str | Path = "data/scenario", seed: int = TRUTH["seed"]) -> dict:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # --- offer A/B: 24,000 users --------------------------------------------
    n = 24_000
    offer = rng.permutation(np.repeat([0, 1], n // 2))
    z = rng.normal(0, 1, n)                    # latent loyalty propensity
    pre_spend = 40.0 * np.exp(0.5 * z)         # last-quarter spend, $
    p = 0.10 + TRUTH["ab_lift_pp"] / 100 * offer + 0.05 * (_norm_cdf(z) - 0.5)
    converted = (rng.random(n) < p).astype(int)
    spend = 20.0 + 8.0 * z + TRUTH["ab_spend_lift"] * offer + rng.normal(0, 6, n)
    with (out / "offer_ab.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["userid", "group", "pre_spend", "converted", "spend"])
        for i in range(n):
            w.writerow([f"u{i:05d}", "offer" if offer[i] else "control",
                        f"{pre_spend[i]:.2f}", converted[i], f"{spend[i]:.2f}"])

    # --- regional rollout: 24 regions, months 1..18, treated from month 13 --
    with (out / "regional_did.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["unit", "time", "treated", "y"])
        for i in range(24):
            is_t = int(i < 8)
            fe = rng.normal(0, 8)
            for month in range(1, 19):
                y = (100 + fe + 0.6 * month
                     + TRUTH["did_effect"] * is_t * (month >= 13)
                     + rng.normal(0, 2))
                w.writerow([f"r{i + 1:02d}", month, is_t, f"{y:.3f}"])

    # --- flagship launch: 1 city + 30 donors, weeks 1..80, treated week 61 --
    weeks = np.arange(1, 81)
    donors = {}
    for i in range(30):
        base = rng.uniform(40, 90)
        season = rng.uniform(2, 6) * np.sin(weeks / rng.uniform(6, 12) + rng.uniform(0, 6))
        donors[f"d{i + 1:02d}"] = base + 0.05 * base * weeks / 80 + season + rng.normal(0, 0.8, 80)
    mix = rng.dirichlet(np.ones(4) * 2.0)      # flagship = blend of 4 donor cities
    picks = rng.choice(sorted(donors), 4, replace=False)
    flagship = sum(m * donors[p] for m, p in zip(mix, picks)) + rng.normal(0, 0.5, 80)
    flagship[weeks >= 61] += TRUTH["synth_effect"]
    with (out / "flagship_synth.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["unit", "time", "y"])
        for name, ys in {**donors, "flagship": flagship}.items():
            for t, v in zip(weeks, ys):
                w.writerow([name, t, f"{v:.3f}"])

    (out / "truth.json").write_text(json.dumps(TRUTH, indent=2) + "\n")
    return dict(TRUTH)


if __name__ == "__main__":
    print(json.dumps(generate(), indent=2))
