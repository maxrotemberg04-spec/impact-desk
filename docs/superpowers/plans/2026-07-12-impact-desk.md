# impact-desk Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build impact-desk — a hand-rolled causal measurement engine (A/B, diff-in-diff, synthetic control) whose LLM-written measurement memos are citation-guarded, validated against three literature datasets and a seeded simulation lab.

**Architecture:** Pure-numpy stats engine → keyed FactSheet → LLM writes prose only → citation guard audits every number. Three surfaces (CLI, FastAPI dashboard, MCP server) over the same analyzers. All inference is resampling-based (permutation p, bootstrap CI, placebo tests) — no scipy.

**Tech Stack:** Python 3.12+ (dev box: 3.14), numpy, FastAPI + uvicorn, mcp (FastMCP), requests (Ollama), pytest + httpx. Venv at `.venv/`.

## Global Constraints

- Dependencies: exactly `numpy, fastapi, uvicorn, mcp>=1.0, requests` (runtime) + `pytest, httpx` (dev). No scipy, no pandas, no statsmodels.
- Every stochastic routine takes an explicit `seed`; identical seed ⇒ identical output (tests depend on it).
- Every analyzer refuses degenerate designs with a reason string, never silently returns numbers (spec: "refusal as a feature").
- All tests run offline from committed fixtures.
- LLM verdicts are forbidden: `verdict`/`verdict_reason` are computed in `factsheet.py`, the writer only narrates.
- Commit messages: plain conventional style, **no Co-Authored-By / attribution trailers**.
- Package `impactdesk/`, same repo shape as equity-desk (`requirements.txt`, root `mcp_server.py`, `static/index.html`).

---

### Task 1: Package scaffold, facts contract, citation guard

**Files:** Create `impactdesk/__init__.py` (empty), `impactdesk/facts.py`, `impactdesk/guard.py`, `requirements.txt`, `requirements-dev.txt`, `LICENSE` (MIT, 2026 Max Rotemberg), `tests/test_guard.py`

**Interfaces (produced):**
```python
# facts.py
@dataclass Fact: key: str; label: str; value: float; unit: str; source: str
@dataclass FactSheet:
    study: str            # e.g. "meridian-offer-ab"
    design: str           # "ab" | "did" | "synth"
    as_of: str
    facts: list[Fact]; assumptions: dict[str, float]
    verdict: str = ""     # "worked" | "did-not-work" | "inconclusive" | "not-causal"
    verdict_reason: str = ""
    warnings: list[str] = field(default_factory=list)
    .add(key, label, value, unit, source)   # skips None
    .get(key) -> Fact | None; .to_dict(); .to_json()
# guard.py  (port of equity-desk guard, adapted TRIVIA)
extract_numbers(text: str) -> list[float]
audit(memo: str, sheet: FactSheet) -> list[tuple[float, bool]]
check(memo: str, sheet: FactSheet) -> list[str]   # [] = pass
```
TRIVIA = counts 0–12, 52, years 1960–2035, and 95 / 80 / 5 / 0.05 (confidence/power/alpha conventions stated in every memo). Tolerance: `abs(abs(n)-abs(a)) <= max(0.051, 0.005*abs(a))`.

- [ ] Write `tests/test_guard.py`: a sheet with facts {lift_pp: 1.8, ci_low_pp: 0.4, ci_high_pp: 3.2, p_value: 0.003}; assert memo "lift of 1.8pp (95% CI 0.4–3.2, p=0.003)" → `check == []`; memo "revenue rose 14.2%" → one violation naming 14.2; rounding "1.80pp" passes; year "2026" and "3 designs" ignored.
- [ ] Run `pytest tests/test_guard.py -v` → FAIL (module missing). Implement `facts.py`, `guard.py`. Run → PASS.
- [ ] Commit `feat: facts contract + citation guard`.

### Task 2: Stats kernel — inverse normal, power analysis

**Files:** Create `impactdesk/experiment.py`, `tests/test_experiment.py`

**Interfaces (produced):**
```python
norm_ppf(q: float) -> float          # bisection on stdlib math.erf, |err| < 1e-9
required_n_two_proportions(p_base, mde_abs, alpha=0.05, power=0.8) -> int
required_n_two_means(sd, mde_abs, alpha=0.05, power=0.8) -> int
```
Formula (unpooled normal approx, ceil): `n = (z_{1-α/2}+z_{power})² · (p₁(1-p₁)+p₂(1-p₂)) / mde²`; means: `n = (z_{1-α/2}+z_{power})² · 2sd² / mde²`.

- [ ] Tests: `norm_ppf(0.975) ≈ 1.959964` (1e-6); `norm_ppf(0.8) ≈ 0.841621`; `required_n_two_proportions(0.5, 0.02) == 9804`; `required_n_two_means(1.0, 0.1) == 1570`; symmetric `norm_ppf(0.5) == 0`.
- [ ] FAIL → implement → PASS → commit `feat: power analysis on a hand-rolled inverse normal`.

### Task 3: Welch t, permutation p, bootstrap CI, two-proportion path

**Files:** Modify `impactdesk/experiment.py`; create `impactdesk/data.py`; extend `tests/test_experiment.py`; create `tests/test_data.py`

**Interfaces (produced):**
```python
# data.py
class SchemaError(ValueError)
load_csv(path) -> list[dict]           # floats coerced where possible, '' -> None
require_columns(rows, cols: list[str]) # SchemaError on missing/empty
# experiment.py
welch(x: np.ndarray, y: np.ndarray) -> tuple[float, float]          # (t, df)
permutation_p(x, y, n_perm=10000, seed=7) -> float                  # two-sided, mean diff
bootstrap_ci_diff(x, y, n_boot=10000, alpha=0.05, seed=7) -> tuple  # percentile, vectorized resample matrix
@dataclass CupedInfo: theta: float; var_reduction_pct: float
@dataclass AbResult: metric,kind,n_a,n_b,mean_a,mean_b,effect_abs,effect_rel_pct,
    ci_low,ci_high,p_value,t_stat,df,cuped: CupedInfo|None,required_n_80,warnings: list[str]
analyze_ab(rows, metric_col, group_col="group", pre_col=None, *,
           alpha=0.05, n_boot=10000, n_perm=10000, seed=7) -> AbResult
```
Refusals: <2 groups or >2 groups → SchemaError naming the groups; n<30/arm → warning "underpowered pilot"; binary metric detected when values ⊆ {0,1} (kind="binary").

- [ ] Tests: welch on fixed arrays vs hand-computed t/df (x=[1,2,3,4,5], y=[2,4,6,8,10] → t≈-1.897367, df≈5.882353); identical-distribution permutation p > 0.2 (seed 7); planted 0.5σ shift on n=200 → p < 0.01, CI excludes 0; seed reproducibility (two calls equal); bootstrap CI on known arrays brackets true diff; analyze_ab on 3-group data raises SchemaError.
- [ ] FAIL → implement → PASS → commit `feat: resampling core — permutation p + bootstrap CI`.

### Task 4: CUPED

**Files:** Modify `impactdesk/experiment.py`; extend `tests/test_experiment.py`

**Interfaces:** `cuped_adjust(y, pre) -> (y_adj, CupedInfo)`; `analyze_ab(pre_col=...)` wires it in and reports both raw and adjusted (facts get `_cuped` suffix keys).

- [ ] Tests: θ on tiny arrays equals `cov(pre,y)/var(pre)` hand-value; simulated ρ=0.6 (seed 5, n=4000) → var_reduction_pct ∈ [25, 45] and CI covers true lift; uncorrelated pre → var_reduction_pct ∈ [-3, 3]; mean(y_adj) == mean(y) (1e-9).
- [ ] FAIL → implement → PASS → commit `feat: CUPED variance reduction`.

### Task 5: Difference-in-differences

**Files:** Create `impactdesk/did.py`, `tests/test_did.py`

**Interfaces (produced):**
```python
@dataclass DidResult: estimate, ci_low, ci_high, p_value, n_units, n_treated, n_pre_periods,
    cell_means: dict[str, float],   # keys: treated_pre, treated_post, control_pre, control_post
    trends: str,      # "tested-ok" | "tested-violated" | "assumed-untestable"
    trends_gap: float|None, trends_ci: tuple|None, causal: bool, warnings: list[str]
analyze_did(rows, *, unit="unit", time="time", y="y", treated="treated",
            treat_time: float, alpha=0.05, n_boot=5000, seed=7) -> DidResult
```
Estimate = 2×2 on unit-period means; CI/p by block bootstrap over units (resample units with replacement, recompute). Pre-trends: ≥2 distinct pre times → per-group OLS slope on period means (closed form), bootstrap CI on slope gap; violated ⇒ `causal=False`, verdict later becomes "not-causal". Refusals: no pre or no post rows → SchemaError; single group → SchemaError.

- [ ] Tests: toy 4-unit/2-period panel with hand-computed DiD estimate (construct cells 10→12 treated, 10→11 control ⇒ estimate 1.0); planted-effect panel (20 units, 6 periods, effect +3, seed 3) → CI covers 3, trends "tested-ok", causal True; divergent pre-trends panel → trends "tested-violated", causal False; 1 pre-period → "assumed-untestable" + warning; missing pre rows → SchemaError.
- [ ] FAIL → implement → PASS → commit `feat: 2x2 diff-in-diff with block bootstrap + trends check`.

### Task 6: Synthetic control

**Files:** Create `impactdesk/synth.py`, `tests/test_synth.py`

**Interfaces (produced):**
```python
project_simplex(v: np.ndarray) -> np.ndarray            # Duchi et al. 2008, O(n log n)
fit_weights(X_donors_pre, y_treated_pre, n_iter=5000) -> np.ndarray  # projected gradient, lr=1/L
@dataclass SynthResult: treated_unit, weights: dict[str, float], pre_rmspe, post_rmspe,
    rmspe_ratio, placebo_p, times: list, observed: list, synthetic: list,
    gap: list, effect_avg_post, warnings: list[str]
analyze_synth(rows, *, unit, time, y, treated_unit, treat_time, seed=7) -> SynthResult
```
Placebo: refit for each donor-as-treated, p = rank(treated ratio)/(n_donors+1). Refusals: donors < 5 → SchemaError "donor pool too thin (k, need ≥5)"; pre periods < 5 → SchemaError.

- [ ] Tests: `project_simplex([0.9, 0.6, -0.1]) == [0.65, 0.35, 0]` (hand value); treated built as exact 0.4/0.6 combo of two donors (8 donors, 20 pre-periods, seed 2) → recovered weights within 0.05, pre_rmspe < 0.05; planted post-treatment effect −5 → effect_avg_post ∈ [−6.5, −3.5], placebo_p ≤ 2/9; 3 donors → SchemaError.
- [ ] FAIL → implement → PASS → commit `feat: synthetic control via simplex-projected gradient + placebo inference`.

### Task 7: Canonical fixtures + literature known-answer tests

**Files:** Create `data/fetch.py` (documented fetch script), `data/cache/cookie_cats.csv`, `data/cache/card_krueger.csv`, `data/cache/prop99.csv`, `tests/test_literature.py`, `data/cache/SOURCES.md` (provenance + license notes)

Fetch via mirrors (WebSearch at build time for stable raw URLs; Card & Krueger from David Card's public njmin archive or an academic mirror; Prop 99 from a synth-package data mirror; Cookie Cats from a public teaching mirror). **Fallback rule (from spec):** if a mirror is dead or license unclear → generate a calibrated stand-in from published moments, name it `*_sim.csv`, and document that in SOURCES.md + README. Normalize columns: cookie_cats(userid, version, sum_gamerounds, retention_1, retention_7); card_krueger(unit, time, treated, y[FTE]); prop99(unit, time, y[packs per capita]).

- [ ] Tests (tolerances absorb cleaning differences):
  - Cookie Cats: `analyze_ab(retention_7)` → effect_abs ∈ [−0.012, −0.005] (≈ −0.82pp), p < 0.02, CI excludes 0.
  - Card & Krueger: `analyze_did(treat_time=1)` → estimate ∈ [2.4, 3.1] (paper: +2.75 FTE), trends "assumed-untestable" (one pre-wave).
  - Prop 99: `analyze_synth(treated_unit="California", treat_time=1989)` → gap at year 2000 ∈ [−30, −15], pre_rmspe < 3, placebo_p ≤ 3/39.
- [ ] FAIL → fetch/normalize → PASS → commit `feat: canonical datasets — cookie cats, card-krueger, prop99 — with literature answers as tests`.

### Task 8: Meridian scenario generator

**Files:** Create `impactdesk/scenario.py`, `tests/test_scenario.py`, committed outputs `data/scenario/{offer_ab.csv, regional_did.csv, flagship_synth.csv, truth.json}`

**Interfaces:** `generate(outdir="data/scenario", seed=11) -> dict` (the truth dict, also written as truth.json). Story constants inside: offer A/B n=24,000 with pre-period spend (ρ≈0.55), true lift +1.8pp on conversion; regional DiD 24 regions (8 treated), 12 pre + 6 post months, true effect +4.0 revenue units; flagship synth 1 city + 30 donors, 60 pre + 20 post weeks, true effect +6.0.

- [ ] Tests: regenerate to tmpdir with seed 11 → byte-identical CSVs to committed ones; each analyzer's CI covers its truth.json value; truth.json keys {ab_lift_pp: 1.8, ab_spend_lift: 2.5, did_effect: 4.0, synth_effect: 6.0} (spend metric added so CUPED has a continuous covariate worth demoing).
- [ ] FAIL → implement → PASS → commit `feat: meridian coffee scenario with committed ground truth`.

### Task 9: Fact sheets, verdict logic, memo writers

**Files:** Create `impactdesk/factsheet.py`, `impactdesk/memo.py`, `tests/test_factsheet.py`, `tests/test_memo.py`

**Interfaces (produced):**
```python
# factsheet.py
build_sheet(result: AbResult|DidResult|SynthResult, *, study: str, source: str) -> FactSheet
# verdict rules (code, not LLM):
#   causal False                      -> "not-causal"
#   CI excludes 0, effect > 0        -> "worked"       (sign per metric goodness, v1: bigger=better)
#   CI excludes 0, effect < 0        -> "did-not-work" (backfired)
#   CI covers 0                     -> "inconclusive" (+ required_n note when underpowered)
# memo.py  (port of equity-desk writer)
write_memo(sheet, provider="mock") -> str   # mock | ollama (qwen2.5:3b) | claude (opt-in)
```
Memo sections: Executive answer / Effect estimate / Design & threats / Recommendation; ends "Estimates are observational tools, not guarantees." Mock writer templates each design from sheet keys only. LLM prompt = HARD RULES (numbers only from sheet, verdict already decided) + sheet JSON.

- [ ] Tests: verdict table (4 cases via synthetic results); every sheet key referenced by mock memos exists; `check(write_memo(sheet), sheet) == []` for all three Meridian sheets + all three literature sheets; a doctored memo with an invented number is rejected.
- [ ] FAIL → implement → PASS → commit `feat: coded verdicts, fact sheets, guarded memo writers`.

### Task 10: Calibration lab

**Files:** Create `impactdesk/simulate.py`, `tests/test_calibration.py`

**Interfaces:** `calibrate(n_sims=2000, n=2000, seed=13, quick=False) -> dict` with keys `{null_fpr_pct, coverage_pct, power_pct, mean_bias, cuped_vr_pct, n_sims, params}`; writes `data/calibration.json` when invoked via CLI. quick=True → n_sims=200, n_boot/n_perm=1000 (CI-friendly).

- [ ] Tests (quick mode, seed 13): coverage_pct ∈ [90, 99]; null_fpr_pct ∈ [1, 10]; power at designed MDE ∈ [70, 95]; mean_bias |·| < 0.15·MDE; cuped_vr_pct ∈ [20, 45].
- [ ] FAIL → implement → PASS → commit `feat: calibration lab — coverage, FPR, power, bias on known truth`.

### Task 11: CLI

**Files:** Create `impactdesk/cli.py`, `impactdesk/__main__.py`, `tests/test_cli.py`

**Interfaces:** `main(argv) -> int`. Subcommands: `analyze <csv> --design ab|did|synth [design args] [--provider mock|ollama|claude] [--json] [--out memos]`; `scenario [--seed 11]`; `calibrate [--quick] [--sims 2000]`; `demo [--provider mock]` (runs all three Meridian analyses → three guarded memos in `memos/`, prints verdict lines). Guard failure ⇒ exit 2 with violations on stderr (equity-desk behavior).

- [ ] Tests: `main(["analyze", "data/scenario/offer_ab.csv", "--design", "ab", "--metric", "converted", "--pre", "pre_spend", "--json"])` returns 0 and prints valid JSON with verdict; `demo` returns 0 and writes 3 files to tmp out dir; bad design flag returns 2.
- [ ] FAIL → implement → PASS → commit `feat: cli — analyze, scenario, calibrate, demo`.

### Task 12: Dashboard (FastAPI + static page)

**Files:** Create `impactdesk/web.py`, `static/index.html`, `tests/test_web.py`

**Interfaces:** GET `/` → index.html; GET `/api/studies` → the three Meridian + three literature studies with precomputed results; GET `/api/analyze/{study_id}?provider=mock` → `{**sheet.to_dict(), memo, guard:{passed, numbers, violations}, chart: {…per-design series}}`. Chart payloads: ab → effect + CI bar; did → group-mean time series + estimate band; synth → observed/synthetic + gap series. A guard-rejected memo is returned and rendered, not hidden (equity-desk demo rule).

Design: dark "desk" family sibling of equity-desk (its own accent — decided with the frontend-design + dataviz skills at build time); charts hand-rolled inline SVG (no chart library — house DNA).

- [ ] Tests (httpx ASGI): `/` 200 text/html; `/api/studies` lists 6 ids; `/api/analyze/meridian-offer-ab` → guard.passed true, chart.kind == "ab"; unknown id → 404.
- [ ] FAIL → implement → PASS → commit `feat: measurement desk dashboard`.

### Task 13: MCP server

**Files:** Create `mcp_server.py`, `tests/test_mcp.py`

**Interfaces:** FastMCP("impact-desk") tools: `analyze_csv(path, design, **design_args) -> str(JSON sheet)`; `fact_sheet(study_id) -> str` (the six built-ins); `write_measurement_memo(study_id, provider="mock") -> str` (raises on guard failure).

- [ ] Tests: import server, call the three tool fns directly on Meridian ids; guard-violating provider path raises ValueError.
- [ ] FAIL → implement → PASS → commit `feat: mcp server — impact-desk as an agent tool`.

### Task 14: README, CI, real calibration numbers, ship

**Files:** Create `README.md`, `.github/workflows/ci.yml` (equity-desk 13-liner, python 3.12); run `calibrate` full (2000 sims) → `data/calibration.json`; final polish.

README contract (house DNA): badge row (CI, python, MIT, headline metrics), one-paragraph pitch ("did it actually work?"), demo memo excerpt, mermaid flow diagram, quickstart (venv + `python -m impactdesk demo`), **defend-every-line table** (method → formula → why resampling), literature-reproduction table with our numbers vs published, calibration table with exact sim counts, honest limitations, phase-2 backlog, sibling link to equity-desk. No AI attribution anywhere.

- [ ] Run full test suite `pytest -q` → all green. Run `python -m impactdesk calibrate --sims 2000` → paste real numbers into README (no aspirational figures).
- [ ] Commit `docs: readme + ci`. Create public GitHub repo `maxrotemberg04-spec/impact-desk`, push main.

## Self-review

- **Spec coverage:** positioning→T14 README; three designs→T2–6; refusals→T3/5/6 tests; canonical data→T7; Meridian→T8; calibration headline→T10/T14; fact sheet/memo/guard→T1/T9; CLI/dashboard/MCP→T11/12/13; testing→every task; limitations→T14. No gaps.
- **Type consistency:** `AbResult/DidResult/SynthResult` names + field lists match between producing tasks (3/5/6) and consumers (9/11/12/13); `FactSheet.design` distinguishes builders; guard consumes `FactSheet` from Task 1 everywhere.
- **Placeholders:** none — every step names exact assertions, values, and commands; the two build-time lookups (dataset mirror URLs, dashboard accent color) are explicit bounded decisions with stated fallbacks, not TBDs.
