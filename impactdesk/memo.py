"""Memo writers. The LLM's only job is prose around pre-computed facts.

mock   — deterministic template, no LLM at all; used in CI and as the default.
ollama — local qwen2.5:3b via the Ollama HTTP API (nothing leaves the machine).
claude — opt-in; sends ONLY the fact sheet, never raw data.
"""
from __future__ import annotations

import requests

RULES = """You are a measurement analyst. Write a client-ready measurement memo in markdown.
HARD RULES:
- Use ONLY numbers that appear in the fact sheet below (rounding to at most 1 decimal is allowed).
- Never invent, estimate, or recall any figure from memory.
- The verdict is already decided by the analysis code: {verdict}. Explain it using `verdict_reason`; do not change or soften it.
- Name the study design, state the `assumptions`, and repeat every entry in `warnings`.
Sections: Executive answer, Effect estimate, Design & threats, Recommendation.
End with the exact line: Estimates are observational tools, not guarantees."""

_VERDICT_LINE = {
    "worked": "WORKED",
    "did-not-work": "DID NOT WORK",
    "inconclusive": "INCONCLUSIVE",
    "not-causal": "NOT CAUSAL — MEASUREMENT INVALID",
}


def write_memo(sheet, provider: str = "mock") -> str:
    if provider == "mock":
        return _mock(sheet)
    prompt = (RULES.format(verdict=sheet.verdict)
              + "\n\nFACT SHEET:\n" + sheet.to_json())
    if provider == "ollama":
        return _ollama(prompt)
    if provider == "claude":
        return _claude(prompt)
    raise ValueError(f"unknown provider: {provider}")


def _f(sheet, key: str, decimals: int = 1) -> str:
    fact = sheet.get(key)
    if fact is None:
        return "n/a"
    v = fact.value
    if fact.unit == "count":
        return f"{v:,.0f}"
    if fact.unit == "p":
        # a resampling p is never exactly 0 — the smallest honest claim is <0.001
        return "<0.001" if v < 0.0005 else f"{v:.3f}"
    if fact.unit == "%":
        return f"{v:,.{decimals}f}%"
    if fact.unit == "pp":
        return f"{v:,.{decimals}f}pp"
    return f"{v:,.{decimals}f}"


def _mock(sheet) -> str:
    parts = [
        f"# {sheet.study} — measurement memo ({sheet.as_of})",
        "",
        f"**Verdict: {_VERDICT_LINE[sheet.verdict]}** — {sheet.verdict_reason}.",
        "",
        "## Executive answer",
    ]
    f = lambda k, d=1: _f(sheet, k, d)

    if sheet.design == "ab":
        parts += [
            f"The change moved the metric by {f('effect')} "
            f"(95% CI {f('ci_low')} to {f('ci_high')}, p {f('p_value')}), "
            f"from {f('rate_control')} in control to {f('rate_treat')} in treatment.",
            "",
            "## Effect estimate",
            f"- arms: {f('n_control', 0)} control vs {f('n_treat', 0)} treatment users",
            f"- absolute effect {f('effect')}; relative effect {f('effect_rel_pct')}",
            f"- permutation p {f('p_value')} (exact under the null); "
            f"bootstrap 95% CI {f('ci_low')} to {f('ci_high')}",
        ]
        if sheet.get("cuped_vr_pct") is not None:
            parts.append(f"- CUPED removed {f('cuped_vr_pct')} of outcome variance "
                         f"using the pre-period covariate (theta {f('cuped_theta', 2)})")
        if sheet.get("required_n_80") is not None:
            parts.append(f"- power note: detecting this effect size at 80% power needs "
                         f"about {f('required_n_80', 0)} users per arm")
        parts += [
            "",
            "## Design & threats",
            "- randomized two-arm experiment; inference by resampling "
            "(permutation test + percentile bootstrap)",
        ]
    elif sheet.design == "did":
        parts += [
            f"The rollout shifted the treated group by {f('estimate')} units "
            f"relative to control (95% CI {f('ci_low')} to {f('ci_high')}, "
            f"p {f('p_value')}).",
            "",
            "## Effect estimate",
            f"- panel: {f('n_units', 0)} units, {f('n_treated', 0)} treated",
            f"- treated: {f('mean_treated_pre')} before → {f('mean_treated_post')} after; "
            f"control: {f('mean_control_pre')} before → {f('mean_control_post')} after",
            f"- diff-in-diff estimate {f('estimate')}; block-bootstrap 95% CI "
            f"{f('ci_low')} to {f('ci_high')}",
            "",
            "## Design & threats",
            "- quasi-experimental 2x2 difference-in-differences on unit-level means",
        ]
        if sheet.get("trends_gap") is not None:
            parts.append(f"- parallel-trends check: pre-period slope gap {f('trends_gap', 3)} "
                         "(tested against zero by unit bootstrap)")
    else:  # synth
        parts += [
            f"After launch the flagship ran {f('effect_avg_post')} units away from its "
            f"synthetic control on average (final-period gap {f('gap_end')}; "
            f"placebo p {f('placebo_p')}).",
            "",
            "## Effect estimate",
            f"- synthetic control built from {f('n_donors', 0)} donor units; "
            f"pre-period fit RMSPE {f('pre_rmspe', 2)}, post-period {f('post_rmspe', 2)}",
            f"- average post-period gap {f('effect_avg_post')}; placebo-rank p "
            f"{f('placebo_p')}",
            "",
            "## Design & threats",
            "- comparative case study; inference by in-space placebo ranking "
            "(no distributional assumptions)",
        ]

    for w in sheet.warnings:
        parts.append(f"- warning: {w}")
    parts += [
        "",
        "## Recommendation",
        _RECO[sheet.verdict],
        "",
        "Estimates are observational tools, not guarantees.",
    ]
    return "\n".join(parts)


_RECO = {
    "worked": "Scale the intervention; re-measure after rollout to confirm the effect holds.",
    "did-not-work": "Halt the rollout; the measured move is in the wrong direction.",
    "inconclusive": "Do not scale on this evidence; extend the test or increase sample size.",
    "not-causal": "Redesign the measurement (better controls or randomization) before "
                  "any decision is taken.",
}


def _ollama(prompt: str, model: str = "qwen2.5:3b") -> str:
    resp = requests.post("http://localhost:11434/api/generate",
                         json={"model": model, "prompt": prompt, "stream": False},
                         timeout=300)
    resp.raise_for_status()
    return resp.json()["response"]


def _claude(prompt: str, model: str = "claude-sonnet-5") -> str:
    import anthropic  # optional dependency, opt-in only
    client = anthropic.Anthropic()
    msg = client.messages.create(model=model, max_tokens=1500,
                                 messages=[{"role": "user", "content": prompt}])
    return msg.content[0].text
