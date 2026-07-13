"""Quick-mode calibration smoke: the engine's claims are honest on known truth.

Full 2000-sim numbers live in data/calibration.json (regenerate with
`python -m impactdesk calibrate --full`).
"""
from impactdesk.simulate import calibrate


def test_calibration_quick_mode():
    r = calibrate(quick=True, seed=13)
    assert r["n_sims"] == 200
    assert 90 <= r["coverage_pct"] <= 99
    assert 1 <= r["null_fpr_pct"] <= 10
    assert 70 <= r["power_pct"] <= 95
    assert abs(r["bias_pct_of_mde"]) < 15
    assert 20 <= r["cuped_vr_pct"] <= 45
    assert 90 <= r["cuped_coverage_pct"] <= 99
