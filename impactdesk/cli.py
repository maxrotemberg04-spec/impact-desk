"""CLI: the measurement desk in one command."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import factsheet, guard, memo, scenario, simulate
from .data import SchemaError, load_csv
from .did import analyze_did
from .experiment import analyze_ab
from .studies import REPO, STUDIES, run_study
from .synth import analyze_synth


def _write_memo(sheet, provider: str, outdir: str) -> int:
    text = memo.write_memo(sheet, provider=provider)
    violations = guard.check(text, sheet)
    if violations:
        print("CITATION GUARD FAILED — memo rejected:", file=sys.stderr)
        for v in violations:
            print(f"  x {v}", file=sys.stderr)
        return 2
    out = Path(outdir)
    out.mkdir(exist_ok=True)
    path = out / f"{sheet.study}-{sheet.as_of}.md"
    path.write_text(text)
    print(text)
    print(f"\n[saved {path} | verdict: {sheet.verdict} | citation guard: PASS — "
          "every number traces to the fact sheet]", file=sys.stderr)
    return 0


def _cmd_analyze(args) -> int:
    rows = load_csv(args.csv)
    if args.design == "ab":
        result = analyze_ab(rows, args.metric, group_col=args.group,
                            pre_col=args.pre, seed=args.seed)
    elif args.design == "did":
        if args.treat_time is None:
            raise SchemaError("--treat-time is required for --design did")
        result = analyze_did(rows, unit=args.unit, time=args.time, y=args.y,
                             treated=args.treated, treat_time=args.treat_time,
                             seed=args.seed)
    else:
        if args.treat_time is None or args.treated_unit is None:
            raise SchemaError("--treat-time and --treated-unit are required "
                              "for --design synth")
        result = analyze_synth(rows, unit=args.unit, time=args.time, y=args.y,
                               treated_unit=args.treated_unit,
                               treat_time=args.treat_time)
    sheet = factsheet.build_sheet(result, study=Path(args.csv).stem,
                                  source=f"local file {args.csv}", goal=args.goal)
    if args.json:
        print(sheet.to_json())
        return 0
    return _write_memo(sheet, args.provider, args.out)


def _cmd_demo(args) -> int:
    rc = 0
    for study_id in ("meridian-offer-ab", "meridian-spend-ab",
                     "meridian-regional-did", "meridian-flagship-synth"):
        print(f"\n{'=' * 72}\n{STUDIES[study_id]['label']}\n{'=' * 72}", file=sys.stderr)
        _, sheet = run_study(study_id)
        rc = max(rc, _write_memo(sheet, args.provider, args.out))
    truth = json.loads((REPO / "data" / "scenario" / "truth.json").read_text())
    print(f"\n[ground truth for grading: {truth}]", file=sys.stderr)
    return rc


def _cmd_scenario(args) -> int:
    truth = scenario.generate(seed=args.seed)
    print(json.dumps(truth, indent=2))
    return 0


def _cmd_calibrate(args) -> int:
    report = simulate.calibrate(n_sims=args.sims, quick=not args.full)
    if args.full:
        simulate.write_report(report)
        print("written to data/calibration.json", file=sys.stderr)
    print(json.dumps(report, indent=2))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="impact-desk",
        description="Did it actually work? Hand-rolled causal measurement with "
                    "citation-guarded memos.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("analyze", help="analyze a CSV and write a guarded memo")
    a.add_argument("csv")
    a.add_argument("--design", required=True, choices=["ab", "did", "synth"])
    a.add_argument("--metric", help="ab: metric column")
    a.add_argument("--group", default="group", help="ab: group column")
    a.add_argument("--pre", default=None, help="ab: pre-period covariate for CUPED")
    a.add_argument("--unit", default="unit")
    a.add_argument("--time", default="time")
    a.add_argument("--y", default="y")
    a.add_argument("--treated", default="treated", help="did: treated flag column")
    a.add_argument("--treated-unit", default=None, help="synth: treated unit name")
    a.add_argument("--treat-time", type=float, default=None)
    a.add_argument("--goal", default="increase", choices=["increase", "decrease"])
    a.add_argument("--provider", default="mock", choices=["mock", "ollama", "claude"])
    a.add_argument("--json", action="store_true", help="print the fact sheet and exit")
    a.add_argument("--out", default="memos")
    a.add_argument("--seed", type=int, default=7)
    a.set_defaults(fn=_cmd_analyze)

    d = sub.add_parser("demo", help="run the four Meridian studies end to end")
    d.add_argument("--provider", default="mock", choices=["mock", "ollama", "claude"])
    d.add_argument("--out", default="memos")
    d.set_defaults(fn=_cmd_demo)

    s = sub.add_parser("scenario", help="regenerate the Meridian data from its seed")
    s.add_argument("--seed", type=int, default=scenario.TRUTH["seed"])
    s.set_defaults(fn=_cmd_scenario)

    c = sub.add_parser("calibrate", help="measure FPR/coverage/power on known truth")
    c.add_argument("--sims", type=int, default=2000)
    c.add_argument("--full", action="store_true",
                   help="full run (writes data/calibration.json); default is quick mode")
    c.set_defaults(fn=_cmd_calibrate)

    args = ap.parse_args(argv)
    if args.cmd == "analyze" and args.design == "ab" and not args.metric:
        ap.error("--metric is required for --design ab")
    try:
        return args.fn(args)
    except SchemaError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
