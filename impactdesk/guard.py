"""Citation guard: every number in a memo must trace to a fact.

This is the enforcement behind the repo's headline claim. The LLM writes
prose; if it smuggles in a number that matches no fact (within rounding
tolerance), the memo is rejected loudly.
"""
from __future__ import annotations

import re

# Harmless prose numbers: small counts ("2 groups"), weeks/year, calendar
# years, and the stats conventions restated in every memo (95% confidence,
# 80% power, alpha 0.05 / 5%).
TRIVIA = ({float(n) for n in range(0, 13)} | {52.0, 95.0, 80.0, 5.0, 0.05}
          | {float(y) for y in range(1960, 2036)})

# Identifiers, not quantities — stripped before number extraction.
_IDENTIFIERS = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")

_NUM = re.compile(
    r"\$?(-?\d[\d,]*(?:\.\d+)?)\s*(%|pp\b|billion|million|[BMbm]\b)?")
_MULT = {"b": 1e9, "billion": 1e9, "m": 1e6, "million": 1e6}


def extract_numbers(text: str) -> list[float]:
    text = _IDENTIFIERS.sub(" ", text)
    out = []
    for num, suffix in _NUM.findall(text):
        v = float(num.replace(",", ""))
        s = suffix.lower()
        if s in _MULT:
            v *= _MULT[s]
        out.append(v)
    return out


def allowed_numbers(sheet) -> set[float]:
    return {f.value for f in sheet.facts} | set(sheet.assumptions.values())


def audit(memo: str, sheet) -> list[tuple[float, bool]]:
    """Every number found in the memo, with whether it traces to a fact.

    Magnitudes are compared, not signs: "a drop of 0.8pp" and "-0.8pp" are
    the same figure in prose. Direction can't flip the verdict anyway — the
    verdict is decided by code, not by the memo. The study's own slug is an
    identifier, not a quantity ("prop99" is a name, not ninety-nine).
    """
    allowed = allowed_numbers(sheet)
    text = memo.replace(sheet.study, " ")
    return [(n, n in TRIVIA
             or any(abs(abs(n) - abs(a)) <= max(0.051, 0.005 * abs(a)) for a in allowed))
            for n in extract_numbers(text)]


def check(memo: str, sheet) -> list[str]:
    """Return violations (empty list = fully grounded memo)."""
    return [f"{n:g} does not trace to any fact in the {sheet.study} fact sheet"
            for n, traced in audit(memo, sheet) if not traced]
