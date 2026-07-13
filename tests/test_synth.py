import numpy as np
import pytest

from impactdesk.data import SchemaError
from impactdesk.synth import analyze_synth, project_simplex


def test_project_simplex_hand_computed():
    w = project_simplex(np.array([0.9, 0.6, -0.1]))
    assert np.allclose(w, [0.65, 0.35, 0.0], atol=1e-9)
    assert abs(w.sum() - 1.0) < 1e-12


def _panel(effect=-5.0, seed=2, n_donors=8, treat_time=20):
    rng = np.random.default_rng(seed)
    times = np.arange(25)
    donors = {f"d{i}": 50 + 5 * i + 3 * np.sin(times / 3 + i) + rng.normal(0, 0.3, 25)
              for i in range(n_donors)}
    treated = 0.4 * donors["d0"] + 0.6 * donors["d1"] + rng.normal(0, 0.01, 25)
    treated[times >= treat_time] += effect
    rows = []
    for name, ys in {**donors, "flagship": treated}.items():
        rows += [{"unit": name, "time": float(t), "y": float(v)}
                 for t, v in zip(times, ys)]
    return rows


def test_recovers_known_convex_combination():
    res = analyze_synth(_panel(), treated_unit="flagship", treat_time=20)
    assert abs(res.weights.get("d0", 0) - 0.4) < 0.05
    assert abs(res.weights.get("d1", 0) - 0.6) < 0.05
    assert res.pre_rmspe < 0.05
    assert -6.5 < res.effect_avg_post < -3.5
    assert res.placebo_p <= 2 / 9


def test_null_effect_gives_high_placebo_p():
    res = analyze_synth(_panel(effect=0.0), treated_unit="flagship", treat_time=20)
    assert res.placebo_p > 0.2
    assert abs(res.effect_avg_post) < 1.0


def test_refuses_thin_donor_pool():
    with pytest.raises(SchemaError, match="donor pool too thin"):
        analyze_synth(_panel(n_donors=3), treated_unit="flagship", treat_time=20)


def test_refuses_short_pre_period():
    with pytest.raises(SchemaError, match="pre-periods"):
        analyze_synth(_panel(treat_time=3), treated_unit="flagship", treat_time=3)


def test_refuses_unknown_treated_unit():
    with pytest.raises(SchemaError, match="not found"):
        analyze_synth(_panel(), treated_unit="atlantis", treat_time=20)
