"""Web dashboard: the measurement desk, in a browser.

    python -m impactdesk.web        # http://127.0.0.1:8000

One JSON endpoint drives the page. A guard-rejected memo is returned, not
hidden — the UI renders the rejection, which is the whole point of the demo.
Meridian studies also return their generator truth so the charts can draw a
"truth tick": the desk grades its own homework in public.
"""
from __future__ import annotations

import json
from functools import lru_cache

import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from . import guard, memo
from .data import SchemaError, load_csv
from .studies import REPO, STUDIES, run_study

STATIC = REPO / "static"
TRUTH_KEYS = {"meridian-offer-ab": "ab_lift_pp",
              "meridian-spend-ab": "ab_spend_lift",
              "meridian-regional-did": "did_effect",
              "meridian-flagship-synth": "synth_effect"}

app = FastAPI(title="impact-desk", docs_url=None, redoc_url=None)


@lru_cache(maxsize=None)
def _study(study_id: str):
    return run_study(study_id)


def _truth(study_id: str) -> float | None:
    if study_id not in TRUTH_KEYS:
        return None
    t = json.loads((REPO / "data" / "scenario" / "truth.json").read_text())
    return t[TRUTH_KEYS[study_id]]


def _did_series(study_id: str):
    s = STUDIES[study_id]
    rows = load_csv(REPO / s["path"])
    times = sorted({r["time"] for r in rows})
    series = {1: [], 0: []}
    for flag in (1, 0):
        for t in times:
            vals = [r["y"] for r in rows if r["time"] == t and bool(r["treated"]) == bool(flag)]
            series[flag].append(sum(vals) / len(vals))
    return times, series[1], series[0]


def _chart(study_id: str, result) -> dict:
    design = STUDIES[study_id]["design"]
    truth = _truth(study_id)
    if design == "ab":
        binary = result.kind == "binary"
        scale = 100.0 if binary else 1.0
        return {"kind": "ab", "unit": "pp" if binary else "units",
                "effect": result.effect_abs * scale,
                "ci_low": result.ci_low * scale, "ci_high": result.ci_high * scale,
                "truth": truth}
    if design == "did":
        times, treated, control = _did_series(study_id)
        p = STUDIES[study_id]["params"]
        return {"kind": "did", "times": times, "treated": treated, "control": control,
                "treat_time": p["treat_time"], "estimate": result.estimate,
                "ci_low": result.ci_low, "ci_high": result.ci_high, "truth": truth}
    return {"kind": "synth", "times": result.times, "observed": result.observed,
            "synthetic": result.synthetic, "gap": result.gap,
            "treat_time": result.treat_time,
            "effect_avg_post": result.effect_avg_post, "truth": truth}


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/studies")
def studies():
    return {"studies": [{"id": k, "label": v["label"], "design": v["design"],
                         "goal": v["goal"], "graded": k in TRUTH_KEYS}
                        for k, v in STUDIES.items()]}


@app.get("/api/analyze/{study_id}")
def analyze(study_id: str, provider: str = "mock"):
    if study_id not in STUDIES:
        raise HTTPException(404, f"unknown study '{study_id}'")
    try:
        result, sheet = _study(study_id)
    except SchemaError as e:
        raise HTTPException(422, f"refused: {e}")
    try:
        text = memo.write_memo(sheet, provider=provider)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except requests.RequestException:
        raise HTTPException(503, f"provider '{provider}' is not reachable — is it running?")

    numbers = guard.audit(text, sheet)
    return {
        **sheet.to_dict(),
        "label": STUDIES[study_id]["label"],
        "memo": text,
        "guard": {
            "passed": all(traced for _, traced in numbers),
            "numbers": [{"n": n, "traced": traced} for n, traced in numbers],
            "violations": guard.check(text, sheet),
        },
        "chart": _chart(study_id, result),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
