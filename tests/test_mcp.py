import json

import pytest

import mcp_server as srv


def test_list_studies_names_all_seven():
    out = srv.list_studies()
    assert len(out.splitlines()) == 7
    assert "prop99-synth" in out


def test_fact_sheet_tool():
    sheet = json.loads(srv.fact_sheet("meridian-regional-did"))
    assert sheet["design"] == "did"
    assert sheet["verdict"] == "worked"


def test_memo_tool_is_guarded():
    text = srv.write_measurement_memo("meridian-regional-did")
    assert text.endswith("Estimates are observational tools, not guarantees.")


def test_analyze_csv_tool():
    sheet = json.loads(srv.analyze_csv("data/scenario/offer_ab.csv", "ab",
                                       metric="converted"))
    assert sheet["verdict"] == "worked"


def test_analyze_csv_rejects_unknown_design():
    with pytest.raises(ValueError, match="unknown design"):
        srv.analyze_csv("data/scenario/offer_ab.csv", "uplift")
