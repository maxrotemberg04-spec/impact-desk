"""The built-in study registry: three Meridian studies + three literature classics.

One place that knows how to load, analyze, and sheet each study — shared by
the CLI demo, the dashboard, and the MCP server.
"""
from __future__ import annotations

from pathlib import Path

from . import factsheet
from .data import load_csv
from .did import analyze_did
from .experiment import analyze_ab
from .synth import analyze_synth

REPO = Path(__file__).resolve().parent.parent

STUDIES: dict[str, dict] = {
    "meridian-offer-ab": dict(
        design="ab", path="data/scenario/offer_ab.csv", goal="increase",
        label="Meridian Coffee: in-app offer → conversion (randomized A/B)",
        source="Meridian scenario generator (seeded, truth committed)",
        params=dict(metric_col="converted", group_col="group")),
    "meridian-spend-ab": dict(
        design="ab", path="data/scenario/offer_ab.csv", goal="increase",
        label="Meridian Coffee: in-app offer → spend, CUPED (randomized A/B)",
        source="Meridian scenario generator (seeded, truth committed)",
        params=dict(metric_col="spend", group_col="group", pre_col="pre_spend")),
    "meridian-regional-did": dict(
        design="did", path="data/scenario/regional_did.csv", goal="increase",
        label="Meridian Coffee: phased regional rollout (diff-in-diff)",
        source="Meridian scenario generator (seeded, truth committed)",
        params=dict(treat_time=13)),
    "meridian-flagship-synth": dict(
        design="synth", path="data/scenario/flagship_synth.csv", goal="increase",
        label="Meridian Coffee: flagship-market launch (synthetic control)",
        source="Meridian scenario generator (seeded, truth committed)",
        params=dict(treated_unit="flagship", treat_time=61)),
    "cookie-cats-ab": dict(
        design="ab", path="data/cache/cookie_cats.csv", goal="increase",
        label="Cookie Cats: progression gate 30 → 40 (randomized A/B, n=90k)",
        source="Tactile Entertainment via DataCamp (see data/cache/SOURCES.md)",
        params=dict(metric_col="retention_7", group_col="group")),
    "card-krueger-did": dict(
        design="did", path="data/cache/card_krueger.csv", goal="increase",
        label="Card & Krueger 1994: NJ minimum wage vs PA (diff-in-diff)",
        source="authors' public archive (see data/cache/SOURCES.md)",
        params=dict(treat_time=1)),
    "prop99-synth": dict(
        design="synth", path="data/cache/prop99.csv", goal="decrease",
        label="Proposition 99: California tobacco program (synthetic control)",
        source="Tax Burden on Tobacco via synthdid (see data/cache/SOURCES.md)",
        params=dict(treated_unit="California", treat_time=1989)),
}

_ANALYZERS = {"ab": analyze_ab, "did": analyze_did, "synth": analyze_synth}


def run_study(study_id: str, **overrides):
    """Load, analyze, and sheet a built-in study. Returns (result, sheet)."""
    if study_id not in STUDIES:
        raise KeyError(f"unknown study '{study_id}'; known: {', '.join(STUDIES)}")
    s = STUDIES[study_id]
    rows = load_csv(REPO / s["path"])
    params = {**s["params"], **overrides}
    if s["design"] == "ab":
        result = _ANALYZERS["ab"](rows, **params)
    else:
        result = _ANALYZERS[s["design"]](rows, **params)
    sheet = factsheet.build_sheet(result, study=study_id, source=s["source"],
                                  goal=s["goal"])
    return result, sheet
