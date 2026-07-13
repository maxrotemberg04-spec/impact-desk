import numpy as np
import pytest

from impactdesk import experiment as ex
from impactdesk.data import SchemaError


def test_norm_ppf_known_values():
    assert abs(ex.norm_ppf(0.975) - 1.959964) < 1e-6
    assert abs(ex.norm_ppf(0.8) - 0.841621) < 1e-6
    assert abs(ex.norm_ppf(0.5)) < 1e-9


def test_norm_ppf_rejects_bounds():
    with pytest.raises(ValueError):
        ex.norm_ppf(0.0)


def test_required_n_two_proportions_textbook():
    # 50% base rate, +2pp MDE, alpha .05, power .8 (unpooled approximation)
    assert ex.required_n_two_proportions(0.5, 0.02) == 9804


def test_required_n_two_means_textbook():
    assert ex.required_n_two_means(1.0, 0.1) == 1570


def test_welch_hand_computed():
    t, df = ex.welch([1, 2, 3, 4, 5], [2, 4, 6, 8, 10])
    assert abs(t - (-1.897367)) < 1e-5
    assert abs(df - 5.882353) < 1e-5


def test_permutation_p_null_is_one_for_identical_samples():
    x = np.arange(50.0)
    assert ex.permutation_p(x, x.copy(), n_perm=500, seed=7) > 0.99


def test_permutation_detects_planted_shift():
    rng = np.random.default_rng(1)
    x = rng.normal(0.5, 1.0, 200)
    y = rng.normal(0.0, 1.0, 200)
    assert ex.permutation_p(x, y, n_perm=2000, seed=7) < 0.01


def test_permutation_seed_reproducible():
    rng = np.random.default_rng(2)
    x, y = rng.normal(0, 1, 80), rng.normal(0.2, 1, 80)
    a = ex.permutation_p(x, y, n_perm=1000, seed=7)
    assert a == ex.permutation_p(x, y, n_perm=1000, seed=7)


def test_bootstrap_ci_brackets_true_diff():
    rng = np.random.default_rng(3)
    x = rng.normal(5.0, 1.0, 500)
    y = rng.normal(3.0, 1.0, 500)
    lo, hi = ex.bootstrap_ci_diff(x, y, n_boot=2000, seed=7)
    assert 1.6 < lo < 2.0 < hi < 2.4


def test_cuped_theta_hand_computed():
    y_adj, info = ex.cuped_adjust([2, 4, 5, 9], [1, 2, 3, 4])
    assert abs(info.theta - 2.2) < 1e-9
    assert abs(np.mean(y_adj) - 5.0) < 1e-9  # adjustment preserves the mean


def test_cuped_variance_reduction_at_rho_06():
    rng = np.random.default_rng(5)
    n = 4000
    pre = rng.normal(0, 1, n)
    y = 0.6 * pre + 0.8 * rng.normal(0, 1, n)
    _, info = ex.cuped_adjust(y, pre)
    assert 25 < info.var_reduction_pct < 45


def test_cuped_no_op_when_uncorrelated():
    rng = np.random.default_rng(6)
    _, info = ex.cuped_adjust(rng.normal(0, 1, 3000), rng.normal(0, 1, 3000))
    assert -3 < info.var_reduction_pct < 3


def _ab_rows(n=2000, lift=0.3, seed=8):
    rng = np.random.default_rng(seed)
    rows = []
    for g, shift in (("control", 0.0), ("treat", lift)):
        pre = rng.normal(10, 1, n)
        y = 0.6 * (pre - 10) + rng.normal(0, 0.8, n) + shift
        rows += [{"group": g, "y": float(yi), "pre": float(pi)}
                 for yi, pi in zip(y, pre)]
    return rows


def test_analyze_ab_cuped_covers_truth_and_reduces_variance():
    res = ex.analyze_ab(_ab_rows(), "y", pre_col="pre", n_boot=2000, n_perm=1000)
    assert res.treat_label == "treat" and res.kind == "continuous"
    assert res.ci_low < 0.3 < res.ci_high
    assert res.cuped.var_reduction_pct > 25
    assert res.p_value < 0.01


def test_analyze_ab_refuses_three_groups():
    rows = [{"group": g, "y": 1.0} for g in ("a", "b", "c")] * 40
    with pytest.raises(SchemaError, match="exactly 2 groups"):
        ex.analyze_ab(rows, "y")


def test_analyze_ab_flags_tiny_pilot():
    rng = np.random.default_rng(9)
    rows = [{"group": g, "y": float(rng.normal(1.0 + (g == "b"), 0.5))}
            for g in ("a", "b") * 10]
    res = ex.analyze_ab(rows, "y", n_boot=200, n_perm=200)
    assert any("underpowered pilot" in w for w in res.warnings)


def test_welch_refuses_zero_variance():
    with pytest.raises(SchemaError, match="zero variance"):
        ex.welch([1.0, 1.0, 1.0], [2.0, 2.0, 2.0])
