import pytest

from impactdesk import experiment as ex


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
