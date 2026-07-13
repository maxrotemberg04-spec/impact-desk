# impact-desk

![CI](https://github.com/maxrotemberg04-spec/impact-desk/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12+-2563eb)
![License](https://img.shields.io/badge/license-MIT-059669)
![Coverage](https://img.shields.io/badge/CI%20coverage-94.95%25%20of%2095%25-2FA893)
![FPR](https://img.shields.io/badge/false--positive%20rate-4.6%25%20at%20α%3D5%25-2FA893)

**A grounded causal-measurement engine** — the question every initiative faces is *"did it actually work?"* impact-desk answers it with hand-rolled statistics (randomized experiments, difference-in-differences, synthetic control), writes a client-ready measurement memo, and **enforces that every number in that memo traces to a computed fact. The LLM is never allowed to invent a figure — or a verdict.**

![impact-desk dashboard](docs/dashboard.png)

## Why grounded?

"AI analyst" demos hand data to an LLM and hope. But measurement is exactly where invented numbers do the most damage: a hallucinated lift estimate scales a program that doesn't work. impact-desk inverts the trust, the same way its sibling [equity-desk](https://github.com/maxrotemberg04-spec/equity-desk) does for equity research:

1. **Hand-rolled statistics compute every number** — effects, intervals, p-values, placebo ranks — on numpy and the standard library. No scipy, no statsmodels.
2. **The verdict is decided by code** (interval rules, trend checks, placebo ranks). The LLM receives a fact sheet and writes prose around a decision already made.
3. **A citation guard scans the finished memo** and rejects it if any number matches no fact. Fail loud, not quiet.

```mermaid
flowchart LR
    C[CSV] --> V[schema validation\nrefuses bad designs]
    V --> E[stats engine\nA/B · DiD · synthetic control\nhand-rolled numpy]
    E --> F[fact sheet\nevery number + its source\nverdict decided by code]
    F --> W[LLM writer\nqwen local / claude opt-in\nprose only]
    W --> G{citation guard}
    G -->|every number traces| M[measurement memo ✓]
    G -->|invented number| X[memo rejected ✗]
    S[simulation lab\nknown true effects] -.calibrates.-> E
```

## The three designs (all hand-rolled)

| Design | Estimator | Inference |
|---|---|---|
| **Randomized A/B** | difference in means, Welch t, CUPED variance reduction, power analysis on a bisected `math.erf` inverse | permutation test (exact under the null) + percentile bootstrap CI |
| **Difference-in-differences (2×2)** | interaction of group × period on unit-level means, parallel-trends check when ≥2 pre-periods exist | block bootstrap over whole units |
| **Synthetic control** | donor weights on the probability simplex, fitted by FISTA (accelerated projected gradient) | Abadie's in-space placebo ranks |

One deliberate rule: **inference is resampling-based everywhere** — permutation p-values, bootstrap intervals, placebo ranks. "Exact under the null" beats distribution tables, and it keeps the runtime dependency list at `numpy` (+ FastAPI for the dashboard, `mcp` for the server).

## Does the math tell the truth?

Two ways to check a measurement engine: feed it experiments where the answer is **known by construction**, and feed it the most famous datasets in the causal-inference literature.

**Calibration lab** — 2,000 simulated experiments per row, n=2,000/arm, 2,000 resamples, seed 13 (`python -m impactdesk calibrate --full`, results in `data/calibration.json`):

| What should happen | Target | Measured |
|---|---|---|
| 95% CIs cover the true effect | 95% | **94.95%** |
| False positives under a true null | 5.0% | **4.6%** |
| Power at the designed MDE | 80% | **79.55%** |
| Bias of the effect estimate | 0 | **−1.15% of MDE** |
| CUPED variance reduction at ρ=0.6 | ~36% (ρ²) | **35.9%** |

**Literature reproduction** — the canonical datasets ship as fixtures and the known answers are pytest assertions:

| Study | Published | impact-desk |
|---|---|---|
| Cookie Cats A/B (90,189 players) | 7-day retention 19.02% → 18.20% at gate 40 | −0.82pp, 95% CI [−1.33, −0.31], p 0.001 → verdict **did-not-work** |
| Card & Krueger 1994 (NJ/PA minimum wage) | +2.75 FTE | **+2.75 FTE**, 95% CI [0.20, 5.32] |
| Abadie Prop 99 (California tobacco) | ≈26 packs/capita below synthetic CA by 2000 | **−26.6 packs** by 2000; avg post gap −19.5 |

On Prop 99 the desk's verdict is deliberately **inconclusive**: with outcomes-only weights California ranks 3rd of 39 placebo ratios (p 0.077), where the paper's covariate-weighted fit ranks it 1st. The rules don't bend for famous datasets — that's the point of having rules.

## Refusal as a feature

A tool consultants can trust says *"this data cannot answer that question"*:

- underpowered test → the memo states the per-arm n it would have needed
- no pre-period → DiD declines to run
- diverging pre-trends → verdict **NOT CAUSAL**, whatever the point estimate says
- donor pool < 5 or pre-periods < 5 → synthetic control declines
- zero-variance metric, switching units, missing columns → named refusals, not numbers

## The Meridian demo — graded against known truth

`data/scenario/` holds one fictional engagement: **Meridian Coffee** rolls out a loyalty program as an in-app offer A/B (with pre-period spend for CUPED), a phased regional rollout (DiD), and a flagship-market launch (synthetic control). The generator is seeded and commits `truth.json`, so every memo the desk writes is graded against the true effect — the dashboard draws the truth tick on each chart:

| Study | True effect | Desk estimate (95% CI) |
|---|---|---|
| offer → conversion | +1.8pp | +1.70pp [0.92, 2.49] ✓ |
| offer → spend (CUPED, 56% variance cut) | +$2.50 | +$2.42 [2.25, 2.59] ✓ |
| regional rollout | +4.0 | +4.53 [3.59, 5.49] ✓ |
| flagship launch | +6.0 | +6.07, placebo p 0.032 ✓ |

## Run it (no API key, no network needed)

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m impactdesk demo            # four guarded memos, graded vs truth
.venv/bin/python -m impactdesk.web             # dashboard at http://127.0.0.1:8000
.venv/bin/python -m impactdesk calibrate       # quick calibration (~10s)
.venv/bin/python -m impactdesk analyze your.csv --design ab --metric converted
```

Memo writers: `mock` (deterministic, default — CI runs offline), `ollama` (local qwen2.5:3b, nothing leaves the machine), `claude` (opt-in, sees only the fact sheet). The guard treats all three identically.

**MCP server** — plug the desk into any local agent: `impact-desk` exposes `list_studies`, `fact_sheet`, `write_measurement_memo`, and `analyze_csv` via `mcp_server.py`.

**Tests**: `pytest -q` — 75 tests, all offline: literature known-answers, calibration smoke, byte-reproducible scenario, guard rejections, refusal cases, CLI/web/MCP surfaces.

## Honest limitations

- Percentile bootstrap, not BCa; fine at these n's, understated tails at small n.
- 2×2 DiD only — no staggered adoption (Goodman-Bacon territory), no covariates beyond CUPED.
- Synthetic control matches pre-period outcomes only (no covariate V-matrix); with small donor pools placebo p-values are coarse (39 donors → steps of 1/39), and near-perfect pre-fits need the built-in ratio floor.
- CUPED on binary metrics is honest but weak (correlation is capped); it shines on continuous spend-like metrics.
- The guard checks that numbers trace, not that prose is wise. A local 3B model writes clumsy sentences around correct figures; the mock writer is the reference output.
- `goal=increase|decrease` covers one metric direction per study; multi-metric verdicts are not modeled.

## Phase-2 backlog

Staggered-adoption DiD, BCa intervals, covariate synthetic control, regression discontinuity, uplift/heterogeneous effects, PDF memo export.

## House thesis

Same as the sibling repo: **the interesting work in applied AI is the guardrails.** equity-desk grounds words in computed finance; impact-desk grounds decisions in computed statistics. ~1,500 lines of framework-free Python in `impactdesk/`, readable and defensible line by line.

MIT — see [LICENSE](LICENSE). Dataset provenance and citations: [data/cache/SOURCES.md](data/cache/SOURCES.md).
