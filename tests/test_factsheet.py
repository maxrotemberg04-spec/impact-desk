from functools import lru_cache

import pytest

from impactdesk import factsheet, guard, memo
from impactdesk.experiment import AbResult
from impactdesk.studies import STUDIES, run_study

FAST = {"ab": dict(n_boot=1000, n_perm=1000), "did": dict(n_boot=1000), "synth": {}}


@lru_cache(maxsize=None)
def _run(study_id):
    return run_study(study_id, **FAST[STUDIES[study_id]["design"]])


def _ab(effect, ci_low, ci_high, required=None):
    return AbResult(metric="m", kind="continuous", treat_label="t", control_label="c",
                    n_treat=100, n_control=100, mean_treat=1 + effect, mean_control=1.0,
                    effect_abs=effect, effect_rel_pct=effect * 100, ci_low=ci_low,
                    ci_high=ci_high, p_value=0.5, t_stat=1.0, df=99.0, alpha=0.05,
                    cuped=None, required_n_80=required)


def test_verdict_worked():
    s = factsheet.build_sheet(_ab(0.5, 0.2, 0.8), study="x", source="t")
    assert s.verdict == "worked"


def test_verdict_backfired():
    s = factsheet.build_sheet(_ab(-0.5, -0.8, -0.2), study="x", source="t")
    assert s.verdict == "did-not-work"


def test_verdict_goal_decrease_flips_reading():
    s = factsheet.build_sheet(_ab(-0.5, -0.8, -0.2), study="x", source="t",
                              goal="decrease")
    assert s.verdict == "worked"


def test_verdict_inconclusive_names_required_n():
    s = factsheet.build_sheet(_ab(0.1, -0.1, 0.3, required=4200), study="x", source="t")
    assert s.verdict == "inconclusive"
    assert "4,200" in s.verdict_reason


@pytest.mark.parametrize("study_id", list(STUDIES))
def test_builtin_studies_produce_guarded_memos(study_id):
    _, sheet = _run(study_id)
    text = memo.write_memo(sheet, provider="mock")
    assert guard.check(text, sheet) == [], f"guard violations in {study_id}"
    assert text.endswith("Estimates are observational tools, not guarantees.")


def test_expected_verdicts_on_builtins():
    # prop99 is deliberately "inconclusive": our outcomes-only synth ranks
    # California 3rd of 39 placebo ratios (p=0.077); ADH's covariate-weighted
    # fit ranks it 1st. The rules don't bend for famous datasets.
    expected = {"meridian-offer-ab": "worked", "meridian-spend-ab": "worked",
                "meridian-regional-did": "worked", "meridian-flagship-synth": "worked",
                "cookie-cats-ab": "did-not-work", "card-krueger-did": "worked",
                "prop99-synth": "inconclusive"}
    for study_id, want in expected.items():
        _, sheet = _run(study_id)
        assert sheet.verdict == want, f"{study_id}: {sheet.verdict} != {want}"


def test_doctored_memo_is_rejected():
    _, sheet = run_study("meridian-offer-ab", n_boot=500, n_perm=500)
    text = memo.write_memo(sheet, provider="mock")
    doctored = text.replace("## Recommendation",
                            "Separately, revenue is up 37.4% this quarter.\n\n## Recommendation")
    violations = guard.check(doctored, sheet)
    assert violations and "37.4" in violations[0]


def test_unknown_provider_raises():
    _, sheet = run_study("meridian-offer-ab", n_boot=200, n_perm=200)
    with pytest.raises(ValueError, match="unknown provider"):
        memo.write_memo(sheet, provider="gpt")
