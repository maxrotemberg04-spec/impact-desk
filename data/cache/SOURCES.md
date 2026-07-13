# Canonical dataset provenance

All three normalized CSVs in this directory are produced by `python data/fetch.py`
and committed so the test suite runs offline. None are original work of this repo.

## cookie_cats.csv — mobile game A/B test

- **What:** 90,189 players of Tactile Entertainment's *Cookie Cats*, randomized to
  the first progression gate at level 30 (`gate_30`, n=44,700) vs level 40
  (`gate_40`, n=45,489); 1-day and 7-day retention flags.
- **Source:** dataset distributed with DataCamp's "Mobile Games A/B Testing" project,
  fetched from a public GitHub mirror (byte size cross-checked against three
  independent mirrors). Used here for education/validation, with attribution to
  Tactile Entertainment. Not for commercial redistribution.
- **Known result reproduced in tests:** 7-day retention 19.02% (gate_30) vs
  18.20% (gate_40) — moving the gate to level 40 *reduced* retention by ≈0.8pp.

## card_krueger.csv — NJ/PA minimum wage (diff-in-diff)

- **What:** 410 fast-food restaurants surveyed before (Feb/Mar 1992) and after
  (Nov/Dec 1992) New Jersey's minimum-wage increase; y = full-time-equivalent
  employment (EMPFT + NMGRS + 0.5·EMPPT), treated = NJ.
- **Source:** the authors' own public archive (`njmin.zip`, davidcard.berkeley.edu),
  parsed with the column positions in its codebook.
- **Citation:** Card, D. & Krueger, A. (1994), "Minimum Wages and Employment: A Case
  Study of the Fast-Food Industry in New Jersey and Pennsylvania", AER 84(4).
- **Known result reproduced in tests:** DiD estimate ≈ +2.75 FTE.

## prop99.csv — California Proposition 99 (synthetic control)

- **What:** annual per-capita cigarette pack sales, 39 states, 1970–2000;
  California passes Prop 99 (25¢/pack tax + programs) effective January 1989.
- **Source:** Orzechowski & Walker, *The Tax Burden on Tobacco*, as packaged in the
  `synth-inference/synthdid` repository data (US government statistics; facts,
  not copyrightable — attribution given).
- **Citation:** Abadie, A., Diamond, A. & Hainmueller, J. (2010), JASA 105(490).
- **Known result reproduced in tests:** by 2000 California sits ≈20 packs/capita
  below its synthetic control; the treated unit has the most extreme post/pre
  RMSPE ratio among placebos.
