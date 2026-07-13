"""MCP server: lets local AI agents use impact-desk as a measurement tool."""
from mcp.server.fastmcp import FastMCP

from impactdesk import factsheet, guard, memo
from impactdesk.data import load_csv
from impactdesk.did import analyze_did
from impactdesk.experiment import analyze_ab
from impactdesk.studies import STUDIES, run_study
from impactdesk.synth import analyze_synth

mcp = FastMCP("impact-desk")


@mcp.tool()
def list_studies() -> str:
    """The built-in studies (three Meridian demos + three literature classics).

    Returns one line per study: id — label."""
    return "\n".join(f"{k} — {v['label']}" for k, v in STUDIES.items())


@mcp.tool()
def fact_sheet(study_id: str) -> str:
    """Grounded measurement facts for a built-in study, as JSON.

    Every number is computed by hand-rolled statistics (permutation tests,
    bootstrap, placebo ranks) and carries its source. The verdict is decided
    by code, never by a model."""
    _, sheet = run_study(study_id)
    return sheet.to_json()


@mcp.tool()
def write_measurement_memo(study_id: str, provider: str = "mock") -> str:
    """Full cited measurement memo (markdown) for a built-in study.

    provider: mock (no LLM) | ollama (local) | claude (opt-in).
    The memo is citation-guarded: it is rejected if any number lacks a source."""
    _, sheet = run_study(study_id)
    text = memo.write_memo(sheet, provider=provider)
    violations = guard.check(text, sheet)
    if violations:
        raise ValueError("citation guard failed: " + "; ".join(violations))
    return text


@mcp.tool()
def analyze_csv(path: str, design: str, metric: str = "y", group: str = "group",
                pre: str = "", treated_unit: str = "", treat_time: float = 0.0,
                goal: str = "increase") -> str:
    """Analyze a local CSV with one of the three designs and return the fact
    sheet as JSON (verdict included).

    design: "ab" (columns: group + metric, optional pre for CUPED)
          | "did" (columns: unit, time, treated, y; requires treat_time)
          | "synth" (columns: unit, time, y; requires treated_unit + treat_time).
    goal: "increase" or "decrease" — which direction is good for the client."""
    rows = load_csv(path)
    if design == "ab":
        result = analyze_ab(rows, metric, group_col=group, pre_col=pre or None)
    elif design == "did":
        result = analyze_did(rows, treat_time=treat_time)
    elif design == "synth":
        result = analyze_synth(rows, unit="unit", time="time", y="y",
                               treated_unit=treated_unit, treat_time=treat_time)
    else:
        raise ValueError(f"unknown design '{design}' (ab | did | synth)")
    sheet = factsheet.build_sheet(result, study=path.rsplit("/", 1)[-1],
                                  source=f"local file {path}", goal=goal)
    return sheet.to_json()


if __name__ == "__main__":
    mcp.run()
