"""Command line: spillcheck compare | spillcheck margins."""
from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .calibration import BUILTIN, calibration_from_csv, load_calibration
from .compare import compare
from .io import read_exposure, read_relatives, read_scores
from .rules import Knowledge


def _parser():
    p = argparse.ArgumentParser(prog="spillcheck", description="Spillover tolerance and calibrated margins for "
                                "comparing two models after decontamination.")
    p.add_argument("--version", action="version", version=f"spillcheck {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("compare", help="compare two models after deletion")
    c.add_argument("--scores", required=True, help="CSV with columns model, item, score [, unit]")
    c.add_argument("--a", required=True, help="first model")
    c.add_argument("--b", required=True, help="second model")
    c.add_argument("--task", help="task name or alias in the calibration table")
    c.add_argument("--exposure", help="CSV with columns model, item: the test items each model saw")
    c.add_argument("--relatives", help="CSV with columns item, relative: related items, deleted with exposed ones")
    know = c.add_mutually_exclusive_group()
    know.add_argument("--records-complete", action="store_true",
                      help="the exposure file lists every test item that either model saw")
    know.add_argument("--retained-unexposed", metavar="EVIDENCE",
                      help="the retained items are unexposed to both models, established as stated here")
    c.add_argument("--clean", action="append", default=[], metavar="MODEL",
                   help="a model trained without any exposure to the test data (may be given twice)")
    c.add_argument("--calibration", help=f"built-in table ({', '.join(BUILTIN)}), a JSON table, or a CSV "
                                          "with columns task, configuration, spillover")
    c.add_argument("--lower-is-better", action="store_true",
                   help="scores are errors, so the model with the lower score leads")
    c.add_argument("--draws", type=int, default=10000)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--alpha", type=float, default=0.05)
    c.add_argument("--json", action="store_true", help="print the report as JSON")

    m = sub.add_parser("margins", help="print a calibration table")
    m.add_argument("--calibration", default="hubble-v1", help="built-in name, JSON table or CSV of spillovers")
    m.add_argument("--json", action="store_true")
    return p


def _calibration(arg):
    if arg is None:
        return None
    if str(arg).lower().endswith(".csv"):
        return calibration_from_csv(arg)
    return load_calibration(arg)


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    try:
        return _run(args)
    except (ValueError, OSError) as e:
        print(f"spillcheck: {e}", file=sys.stderr)
        return 2


def _run(args) -> int:
    if args.command == "margins":
        cal = _calibration(args.calibration)
        if args.json:
            print(json.dumps(cal.to_dict(), indent=1))
            return 0
        print(f"{cal.name}: {cal.description} ({cal.unit})")
        print(f"{'task':28s} {'range':>22s} {'B_t':>9s} {'B_unknown':>10s}")
        for task, t in cal.tasks.items():
            print(f"{task:28s} [{t.lower:9.6g}, {t.upper:9.6g}] {t.B_t:9.6g} {t.B_unknown:10.6g}")
        return 0
    scores, units = read_scores(args.scores)
    exposure = read_exposure(args.exposure) if args.exposure else None
    relatives = read_relatives(args.relatives) if args.relatives else None
    if args.records_complete:
        recorded = set(exposure or {}) | set(args.clean)
        if args.a not in recorded or args.b not in recorded:
            print("spillcheck: --records-complete needs an exposure record for each model. For a model that saw "
                  "none of the test items, add a row with an empty item; give it with --clean instead if it was "
                  "trained without any exposure to the test data, which allows the narrower margin B_t",
                  file=sys.stderr)
            return 2
        knowledge = Knowledge(True, "exposure records of both models, stated to be complete", frozenset(args.clean))
    elif args.retained_unexposed:
        knowledge = Knowledge(True, args.retained_unexposed, frozenset(args.clean))
    else:
        knowledge = Knowledge(False, "", frozenset(args.clean))
    report = compare(scores, args.a, args.b, task=args.task, exposure=exposure, relatives=relatives, units=units,
                     knowledge=knowledge, calibration=_calibration(args.calibration), draws=args.draws,
                     seed=args.seed, alpha=args.alpha, higher_is_better=not args.lower_is_better)
    print(json.dumps(report.to_dict(), indent=1) if args.json else report.to_text())
    return 0
