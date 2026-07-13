"""The contract between hand-rolled statistics and LLM prose.

A FactSheet is the ONLY thing the memo writer ever sees, and the citation
guard later asserts that every number in the memo appears here. The verdict
is decided by code before any LLM is involved.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field


@dataclass
class Fact:
    key: str      # machine name, e.g. "effect_pp"
    label: str    # human name, e.g. "lift in conversion, percentage points"
    value: float
    unit: str     # "pp" | "%" | "count" | "units" | "p" | "x"
    source: str   # e.g. "permutation test, 10,000 shuffles, seed 7"


@dataclass
class FactSheet:
    study: str    # e.g. "meridian-offer-ab"
    design: str   # "ab" | "did" | "synth"
    as_of: str    # ISO date the sheet was built
    facts: list[Fact] = field(default_factory=list)
    assumptions: dict[str, float] = field(default_factory=dict)  # alpha, resample counts, seed
    verdict: str = ""         # "worked" | "did-not-work" | "inconclusive" | "not-causal"
    verdict_reason: str = ""  # decided by code, never by the LLM
    warnings: list[str] = field(default_factory=list)

    def add(self, key: str, label: str, value, unit: str, source: str) -> None:
        if value is not None:
            self.facts.append(Fact(key, label, float(value), unit, source))

    def get(self, key: str) -> Fact | None:
        return next((f for f in self.facts if f.key == key), None)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)
