"""Fetch + normalize the three canonical datasets into data/cache/.

The normalized CSVs are committed so tests run offline; this script is the
provenance trail — run it to rebuild them from primary/mirror sources.

    python data/fetch.py

Sources (see data/cache/SOURCES.md for provenance and license notes):
- Cookie Cats mobile A/B test (Tactile Entertainment / DataCamp)
- Card & Krueger 1994 NJ/PA minimum-wage survey (the authors' own archive)
- Abadie/Diamond/Hainmueller Proposition 99 tobacco panel (synthdid mirror)
"""
from __future__ import annotations

import csv
import io
import urllib.request
import zipfile
from pathlib import Path

CACHE = Path(__file__).parent / "cache"

COOKIE_CATS = ("https://raw.githubusercontent.com/ryanschaub/"
               "Mobile-Games-A-B-Testing-with-Cookie-Cats/master/cookie_cats.csv")
COOKIE_CATS_BYTES = 2_707_297  # identical across independent mirrors
NJMIN = "http://davidcard.berkeley.edu/data_sets/njmin.zip"
PROP99 = ("https://raw.githubusercontent.com/synth-inference/synthdid/"
          "master/data/california_prop99.csv")


def _get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as resp:
        return resp.read()


def cookie_cats() -> None:
    raw = _get(COOKIE_CATS)
    if len(raw) != COOKIE_CATS_BYTES:
        raise SystemExit(f"cookie_cats.csv size {len(raw)} != expected "
                         f"{COOKIE_CATS_BYTES}; mirror changed — verify by hand")
    rows = list(csv.DictReader(io.StringIO(raw.decode())))
    with (CACHE / "cookie_cats.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["userid", "group", "sum_gamerounds", "retention_1", "retention_7"])
        for r in rows:
            w.writerow([r["userid"], r["version"], r["sum_gamerounds"],
                        int(r["retention_1"] == "True"), int(r["retention_7"] == "True")])
    print(f"cookie_cats.csv: {len(rows)} users")


# Fixed-width column positions from the archive's codebook (1-indexed, inclusive).
_FW = {"sheet": (1, 3), "state": (9, 9),
       "empft": (26, 30), "emppt": (32, 36), "nmgrs": (38, 42),
       "empft2": (122, 126), "emppt2": (128, 132), "nmgrs2": (134, 138)}


def _fw(line: str, field: str) -> float | None:
    start, end = _FW[field]
    tok = line[start - 1:end].strip()
    return None if tok in ("", ".") else float(tok)


def card_krueger() -> None:
    zf = zipfile.ZipFile(io.BytesIO(_get(NJMIN)))
    lines = zf.read("public.dat").decode("latin-1").splitlines()
    n = 0
    with (CACHE / "card_krueger.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["unit", "time", "treated", "y"])
        for i, line in enumerate(lines):
            if not line.strip():
                continue
            state = _fw(line, "state")
            for time, (ft, pt, mg) in enumerate((("empft", "emppt", "nmgrs"),
                                                 ("empft2", "emppt2", "nmgrs2"))):
                parts = (_fw(line, ft), _fw(line, pt), _fw(line, mg))
                if None in parts:
                    continue  # store closed / not reached that wave
                fte = parts[0] + parts[2] + 0.5 * parts[1]  # Card-Krueger FTE definition
                w.writerow([f"s{i}", time, int(state), f"{fte:g}"])
                n += 1
    print(f"card_krueger.csv: {n} store-waves")


def prop99() -> None:
    rows = list(csv.DictReader(io.StringIO(_get(PROP99).decode()), delimiter=";"))
    with (CACHE / "prop99.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["unit", "time", "y"])
        for r in rows:
            w.writerow([r["State"], r["Year"], r["PacksPerCapita"]])
    print(f"prop99.csv: {len(rows)} state-years, "
          f"{len({r['State'] for r in rows})} states")


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    cookie_cats()
    card_krueger()
    prop99()
