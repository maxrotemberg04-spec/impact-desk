import json
from pathlib import Path

from impactdesk import scenario
from impactdesk.data import load_csv
from impactdesk.did import analyze_did
from impactdesk.experiment import analyze_ab
from impactdesk.synth import analyze_synth

SCEN = Path(__file__).parent.parent / "data" / "scenario"


def test_generator_is_byte_reproducible(tmp_path):
    scenario.generate(tmp_path)
    for name in ("offer_ab.csv", "regional_did.csv", "flagship_synth.csv", "truth.json"):
        assert (tmp_path / name).read_bytes() == (SCEN / name).read_bytes(), name


def test_truth_file_matches_constants():
    assert json.loads((SCEN / "truth.json").read_text()) == scenario.TRUTH


def test_offer_ab_recovers_conversion_lift():
    rows = load_csv(SCEN / "offer_ab.csv")
    res = analyze_ab(rows, "converted", group_col="group", n_boot=2000, n_perm=2000)
    truth = scenario.TRUTH["ab_lift_pp"] / 100
    assert res.treat_label == "offer"
    assert res.ci_low < truth < res.ci_high
    assert res.p_value < 0.05


def test_offer_ab_spend_cuped_recovers_lift_and_cuts_variance():
    rows = load_csv(SCEN / "offer_ab.csv")
    res = analyze_ab(rows, "spend", group_col="group", pre_col="pre_spend",
                     n_boot=2000, n_perm=2000)
    assert res.ci_low < scenario.TRUTH["ab_spend_lift"] < res.ci_high
    assert res.cuped.var_reduction_pct > 40
    assert res.p_value < 0.01


def test_regional_did_recovers_effect():
    rows = load_csv(SCEN / "regional_did.csv")
    res = analyze_did(rows, treat_time=13)
    assert res.ci_low < scenario.TRUTH["did_effect"] < res.ci_high
    assert res.trends == "tested-ok"
    assert res.causal is True


def test_flagship_synth_recovers_effect():
    rows = load_csv(SCEN / "flagship_synth.csv")
    res = analyze_synth(rows, treated_unit="flagship", treat_time=61)
    truth = scenario.TRUTH["synth_effect"]
    assert truth - 1.5 < res.effect_avg_post < truth + 1.5
    assert res.placebo_p <= 2 / 31
    assert res.pre_rmspe < 1.0
