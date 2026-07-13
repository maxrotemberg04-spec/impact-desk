"""Known-answer tests: the engine must reproduce three published results.

Tolerances absorb data-cleaning differences, not method differences.
"""
from pathlib import Path

from impactdesk.data import load_csv
from impactdesk.did import analyze_did
from impactdesk.experiment import analyze_ab
from impactdesk.synth import analyze_synth

CACHE = Path(__file__).parent.parent / "data" / "cache"


def test_cookie_cats_gate_move_hurt_retention():
    rows = load_csv(CACHE / "cookie_cats.csv")
    res = analyze_ab(rows, "retention_7", group_col="group",
                     n_boot=2000, n_perm=2000)
    assert res.treat_label == "gate_40" and res.kind == "binary"
    assert abs(res.mean_control - 0.1902) < 0.001   # published 19.02%
    assert abs(res.mean_treat - 0.1820) < 0.001     # published 18.20%
    assert -0.012 < res.effect_abs < -0.005         # ≈ -0.82pp
    assert res.p_value < 0.02
    assert res.ci_high < 0                          # CI excludes zero


def test_card_krueger_did_estimate():
    rows = load_csv(CACHE / "card_krueger.csv")
    res = analyze_did(rows, treat_time=1)
    assert 2.4 < res.estimate < 3.1                 # paper: +2.75 FTE
    assert res.trends == "assumed-untestable"       # single pre-wave
    assert res.n_units > 380
    assert res.ci_low > 0                           # positive, excludes zero


def test_prop99_synthetic_california():
    rows = load_csv(CACHE / "prop99.csv")
    res = analyze_synth(rows, treated_unit="California", treat_time=1989)
    gap_2000 = res.gap[res.times.index(2000.0)]
    assert -30 < gap_2000 < -15                     # paper: ≈ -26 packs by 2000
    assert res.pre_rmspe < 3
    assert res.effect_avg_post < -10
    assert res.placebo_p <= 3 / 39                  # most extreme ratio among placebos
