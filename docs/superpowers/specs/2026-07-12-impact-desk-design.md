# impact-desk — design spec

**Date:** 2026-07-12 · **Status:** approved (full-menu v1)

## What it is

A causal measurement engine that answers the question every consulting engagement ends with: *did the initiative actually work?* Hand-rolled statistics compute every number; an LLM writes the client-facing "measurement memo"; a citation guard rejects any memo containing a number that does not trace to the fact sheet. Sibling of `equity-desk` (same house DNA): equity-desk grounds words in numbers, impact-desk grounds decisions in evidence.

**Audience:** consulting recruiters (Deloitte / Accenture / BCG X tier). The memo is the star; the repo demonstrates classical-statistics depth the rest of the portfolio doesn't cover.

## Scope (v1, "full menu")

Three study designs, all hand-rolled on numpy + stdlib:

1. **Randomized experiment (A/B)** — `experiment.py`
   - Power analysis / required sample size (normal approximation, `math.erf` + bisection for the inverse CDF; no scipy anywhere).
   - Welch t statistic with Welch–Satterthwaite df; **p-values by permutation test** (seeded, two-sided, default 10,000 shuffles).
   - **Bootstrap percentile CIs** (seeded, default 10,000 resamples) for mean and proportion differences.
   - **CUPED** variance reduction using a pre-period covariate: θ = cov(pre, y)/var(pre); report achieved variance reduction.
2. **Difference-in-differences (2×2)** — `did.py`
   - Estimate = (T_post − T_pre) − (C_post − C_pre); CI via block bootstrap over units.
   - Parallel-trends check when ≥2 pre-periods exist (bootstrap CI on treat-vs-control pre-slope gap); with exactly one pre-period it reports "assumed, not testable" rather than silently passing.
   - No staggered adoption, no covariates (honest limitation; phase-2).
3. **Synthetic control** — `synth.py`
   - Donor weights on the probability simplex minimizing pre-period outcome distance; solved by projected gradient descent (Duchi simplex projection), deterministic.
   - Outputs: weights, observed-vs-synthetic series, gap series, pre/post RMSPE.
   - **Inference by in-space placebo tests** (Abadie's method): run every donor as a fake treated unit, p = rank of treated post/pre RMSPE ratio.

**Design rule — resampling everywhere:** permutation p-values, bootstrap CIs, placebo inference. "Exact under the null" beats distribution tables, and it keeps the dependency list at `numpy`.

## Refusal as a feature

Degenerate inputs get reasons, not numbers: underpowered design → says so and states the n it would need; DiD without a pre-period → declines; pre-trend violation → estimate flagged **not causal**; donor pool < 5 or pre-periods < 5 → synth declines. Schema validation at every CSV load (trust boundary).

## Data story (two tiers)

**Validation tier — canonical datasets as golden fixtures in `data/cache/`:**

| Dataset | Design | Known answer asserted in tests |
|---|---|---|
| Cookie Cats (mobile A/B, ~90k users) | experiment | 7-day retention drop at gate_40, ≈ −0.8pp, significant |
| Card & Krueger 1994 (NJ/PA minimum wage) | DiD | ≈ +2.75 FTE relative employment gain |
| Abadie Prop 99 (CA tobacco, 39 states) | synth | ≈ −20 packs/capita gap by 2000, placebo p ≤ 0.1 |

Fetched by a committed script; licensing checked at build time; if redistribution of any set is unclear, replace with a simulated stand-in calibrated to published moments and say so in the README.

**Engagement tier — fictional client "Meridian Coffee" loyalty-program rollout**, one seeded generator (`scenario.py`) producing all three designs: in-app offer A/B (with pre-period spend for CUPED), phased regional rollout (DiD), flagship-market launch (synthetic control). The generator writes `truth.json` so memos are graded against known ground truth.

## Calibration (the headline metric)

`simulate.py` runs seeded batches of synthetic experiments with known effects and reports: bias, 95% CI coverage, false-positive rate at α = 0.05, power at the designed MDE, CUPED variance reduction. Target claims for the README badge row: coverage ≈ 95%, FPR ≈ 5%, literature reproductions within tolerance. Exact simulation counts are stated wherever the numbers appear.

## Fact sheet → memo → guard (ported from equity-desk)

- `facts.py`: same `Fact`/`FactSheet` contract (key, label, value, unit, source); `unit` gains counts and "pp" (percentage points).
- `memo.py`: writers `mock` (deterministic template — CI default), `ollama` (local qwen2.5:3b), `claude` (opt-in). The verdict (worked / didn't / can't tell) is **decided by code**, never by the LLM. Memo sections: Executive answer, Effect estimate with CI, Design & threats, Recommendation.
- `guard.py`: same number-extraction + tolerance audit; TRIVIA adapted (small counts, years); violations reject the memo loudly.

## Surfaces

- **CLI** (`impactdesk.cli`, argparse): `analyze <csv> --design ab|did|synth`, `scenario` (regenerate Meridian data), `calibrate`, `demo`, plus `--provider`, `--json`, `--out`.
- **Dashboard** (`impactdesk.web`, FastAPI + one static page): experiment cards; effect estimate with CI band; DiD trend chart; synthetic-control observed-vs-synthetic + gap charts; memo pane with guard verdict rendered, including rejections. Same dark "desk" family as equity-desk, its own accent color.
- **MCP server** (`mcp_server.py`, FastMCP): `analyze_csv`, `fact_sheet`, `write_memo` (guard-enforced).

## Repo layout

```
impactdesk/            # package: data.py, experiment.py, did.py, synth.py,
                       #   facts.py, factsheet.py, memo.py, guard.py,
                       #   scenario.py, simulate.py, cli.py, web.py
mcp_server.py
static/index.html
data/cache/            # canonical fixtures        data/scenario/  # Meridian CSVs + truth.json
tests/                 # known-answer, calibration (small-n smoke), guard, scenario recovery, CLI, web, MCP
docs/superpowers/      # this spec + the plan
.github/workflows/ci.yml · LICENSE (MIT) · requirements.txt · requirements-dev.txt
```

## Testing

pytest, all offline via fixtures: literature known-answer tests (the three datasets), seeded calibration smoke (small n in CI; full run via CLI), CUPED/power unit tests against textbook values, refusal tests for every degenerate case, guard tests (violation + pass + rounding tolerance), scenario ground-truth recovery, CLI smoke, web endpoint tests (httpx), MCP tool tests. CI = the equity-desk 13-liner (Python 3.12 on ubuntu).

## Honest limitations (README section)

Percentile bootstrap (not BCa); 2×2 DiD only — no staggered adoption (Goodman-Bacon territory), no covariate adjustment beyond CUPED; synthetic control matches pre-period outcomes only (no covariate V-matrix); placebo p-values are coarse with small donor pools; no IV, no RDD; the LLM memo quality depends on the local model — the guard catches fabricated numbers, not bad prose.

## Phase-2 backlog

Staggered-adoption DiD, BCa intervals, covariate synth, RDD, uplift/heterogeneous effects, PDF memo export.

## Success criteria

1. `pytest` green offline; CI badge.
2. Reproduces all three literature results within stated tolerance.
3. Calibration report: CI coverage within 1pp of 95%, FPR within 1pp of 5% (stated simulation counts).
4. `demo` produces a guard-passing Meridian memo whose estimates cover the generator's true effects.
5. Dashboard renders all three designs + a guard rejection.
