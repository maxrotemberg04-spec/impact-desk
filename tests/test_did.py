import numpy as np
import pytest

from impactdesk.data import SchemaError
from impactdesk.did import analyze_did


def _rows(unit, times, ys, treated):
    return [{"unit": unit, "time": float(t), "y": float(v), "treated": float(treated)}
            for t, v in zip(times, ys)]


def test_two_by_two_hand_computed():
    rows = (_rows("t1", [0, 1], [10, 12], 1) + _rows("t2", [0, 1], [10, 12], 1)
            + _rows("c1", [0, 1], [10, 11], 0) + _rows("c2", [0, 1], [10, 11], 0))
    res = analyze_did(rows, treat_time=1)
    assert res.estimate == 1.0
    assert res.cell_means == {"treated_pre": 10.0, "treated_post": 12.0,
                              "control_pre": 10.0, "control_post": 11.0}
    assert res.trends == "assumed-untestable"
    assert res.causal is True
    assert any("assumed" in w for w in res.warnings)


def _panel(effect=3.0, treated_extra_slope=0.0, seed=3):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(20):
        is_t = i < 8
        fe = rng.normal(0, 8)
        for t in range(1, 7):
            val = 100 + fe + 0.6 * t + rng.normal(0, 0.5)
            if is_t:
                val += treated_extra_slope * t
                if t >= 5:
                    val += effect
            rows.append({"unit": f"u{i}", "time": float(t), "y": float(val),
                         "treated": float(is_t)})
    return rows


def test_planted_effect_recovered():
    res = analyze_did(_panel(), treat_time=5, seed=7)
    assert res.ci_low < 3.0 < res.ci_high
    assert res.p_value < 0.01
    assert res.trends == "tested-ok"
    assert res.causal is True
    assert res.n_pre_periods == 4 and res.n_post_periods == 2


def test_divergent_pre_trends_flagged_not_causal():
    res = analyze_did(_panel(treated_extra_slope=2.0), treat_time=5, seed=7)
    assert res.trends == "tested-violated"
    assert res.causal is False


def test_refuses_without_pre_period():
    rows = _rows("t1", [5, 6], [1, 2], 1) + _rows("c1", [5, 6], [1, 2], 0)
    with pytest.raises(SchemaError, match="pre and post"):
        analyze_did(rows, treat_time=5)


def test_refuses_single_group():
    rows = _rows("t1", [0, 1], [1, 2], 1) + _rows("t2", [0, 1], [1, 2], 1)
    with pytest.raises(SchemaError, match="treated and control"):
        analyze_did(rows, treat_time=1)


def test_refuses_switching_unit():
    rows = _rows("u1", [0], [1], 1) + _rows("u1", [1], [2], 0)
    with pytest.raises(SchemaError, match="switches treatment"):
        analyze_did(rows, treat_time=1)
