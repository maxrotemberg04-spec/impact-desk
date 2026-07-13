from impactdesk import guard
from impactdesk.facts import FactSheet


def make_sheet():
    s = FactSheet(study="unit-test", design="ab", as_of="2026-07-12")
    s.add("lift_pp", "lift", 1.8, "pp", "test")
    s.add("ci_low_pp", "ci low", 0.4, "pp", "test")
    s.add("ci_high_pp", "ci high", 3.2, "pp", "test")
    s.add("p_value", "p", 0.003, "p", "test")
    return s


def test_grounded_memo_passes():
    memo = "The offer lifted conversion by 1.8pp (95% CI 0.4-3.2pp, p=0.003) in 2026."
    assert guard.check(memo, make_sheet()) == []


def test_invented_number_rejected():
    violations = guard.check("Revenue rose 14.2% after launch.", make_sheet())
    assert len(violations) == 1
    assert "14.2" in violations[0]


def test_rounding_tolerance():
    assert guard.check("a 1.80pp lift", make_sheet()) == []


def test_trivia_ignored():
    memo = "Across 3 designs in 2026, at 95% confidence and 80% power."
    assert guard.check(memo, make_sheet()) == []


def test_assumptions_are_allowed():
    sheet = make_sheet()
    sheet.assumptions = {"n_perm": 10000.0}
    assert guard.check("p from 10,000 permutations", sheet) == []
