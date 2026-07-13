"""CSV loading + schema validation — the trust boundary for every analyzer."""
from __future__ import annotations

import csv
from pathlib import Path


class SchemaError(ValueError):
    """The data cannot answer the question — refuse with a reason."""


def load_csv(path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        raise SchemaError(f"no such file: {p}")
    with p.open(newline="") as fh:
        rows = []
        for raw in csv.DictReader(fh):
            row = {}
            for k, v in raw.items():
                if k is None:
                    raise SchemaError(f"{p}: row has more cells than the header")
                if v is None or v == "":
                    row[k] = None
                else:
                    try:
                        row[k] = float(v)
                    except ValueError:
                        row[k] = v
            rows.append(row)
    if not rows:
        raise SchemaError(f"{p} has a header but no rows")
    return rows


def require_columns(rows: list[dict], cols: list[str]) -> None:
    missing = [c for c in cols if c not in rows[0]]
    if missing:
        raise SchemaError("missing required columns: " + ", ".join(missing))
    for c in cols:
        if all(r[c] is None for r in rows):
            raise SchemaError(f"column '{c}' is entirely empty")
