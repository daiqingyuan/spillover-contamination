# Public copy (2026-12-23); the original, SHA-256 947937d7c3ad759a22d32596cb2359747e3dd725091729aa96486b5a29aed5e3, is not part of this release.
# The default of the environment variable PEA_ROOT, a folder of the analysis machine, is replaced by a placeholder; nothing else is changed.
"""Exploratory analysis E10 of the Hubble model comparison: the best that a single fixed margin achieves in the test
sets of the prospective test, over every margin, with the clean gaps known.

Defined on 2026-12-21, after the results of the prospective test and of E1 to E9 were known; this script, written on
2026-12-22, computes and archives the counts from the frozen records.
Design: paper/HUBBLE_COMPARISON_EXPLORATORY_E10_DESIGN_v01_zh.md.

The declaration of a comparison with interval [l, u] changes at its tolerance max(0, l, -u), and its evaluator coverage
at max(0, l - c, c - u), with c the clean estimate, so the counts of a fixed margin are constant between consecutive
values of the set formed by zero and these numbers. E10 applies the inequalities of the frozen analysis
(scripts/hubble_comparison_analysis_v01.py, functions judge and classify) at each value of this set, between each two
consecutive values and beyond the largest one, and compares the counts with the three criteria of the design.

Reads HELDOUT.json and CALIBRATION.json, each checked against its SHA-256; standard library only; writes
evidence/hubble_comparison_v01_exploratory_e10_v01/.
"""
import sys
sys.dont_write_bytecode = True
import csv
import hashlib
import json
import math
import os

ROOT = os.environ.get("PEA_ROOT", "PEA_ROOT is not set")
EVAL = "evidence/hubble_comparison_v01_evaluation"
OUT_DIR = os.path.join(ROOT, "evidence", "hubble_comparison_v01_exploratory_e10_v01")
PINS = {
    "HELDOUT": (f"{EVAL}/analysis/HELDOUT.json", "2255a3d8735b399d03dd4848585f20869c077b0f4aec5110860de41fb3773a88"),
    "CALIBRATION": (f"{EVAL}/analysis/CALIBRATION.json",
                    "eccd63b69973cd02a6e2ce07acc5d4d46d659a7f7d8d7caf392da450a2bfa987"),
}
TASKS = {"popqa_hubble": "PopQA", "mmlu_hubble": "MMLU", "hellaswag_hubble": "HellaSwag", "piqa_hubble": "PIQA",
         "winogrande_hubble_infill": "WinoGrande fill-in", "winogrande_hubble_mcq": "WinoGrande MC"}
TIMING = {"ir_0_25": "Q1", "ir_25_50": "Q2", "ir_50_75": "Q3", "ir_75_100": "Q4", "ir_0_50": "H1", "ir_50_100": "H2"}
COVERAGE_MIN, ERROR_MAX, DECLARATION_FLOOR, TOL = 0.85, 0.05, 0.20, 1e-9   # values of the frozen analysis


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pinned(key):
    rel, digest = PINS[key]
    p = os.path.join(ROOT, rel)
    if sha256(p) != digest:
        raise SystemExit(f"{rel} differs from its pinned SHA-256")
    return p


def judge(items, margin):
    """Counts of a set under margin(item), with the inequalities of the frozen analysis."""
    out = {"declared": 0, "opposite": 0, "clear_reversals": 0, "covered": 0}
    for c in items:
        b = margin(c)
        lo, hi = c["gap"]["interval"]
        gap, clean = c["gap"]["estimate"], c["clean_gap"]["estimate"]
        d = lo - b > 0 or hi + b < 0
        opposite = d and gap * clean < 0
        out["declared"] += int(d)
        out["opposite"] += int(opposite)
        out["clear_reversals"] += int(opposite and bool(c["clean_clear"]))
        out["covered"] += int(lo - b <= clean <= hi + b)
    return out


def criteria(n, s):
    """Coverage, error rate and declaration rate, as in the frozen analysis."""
    return (s["covered"] / n >= COVERAGE_MIN - TOL,
            s["opposite"] <= math.floor(ERROR_MAX * s["declared"] + TOL),
            s["declared"] / n >= DECLARATION_FLOOR - TOL)


def tolerance(c):
    lo, hi = c["gap"]["interval"]
    return max(0.0, lo, -hi)


def coverage_point(c):
    lo, hi = c["gap"]["interval"]
    clean = c["clean_gap"]["estimate"]
    return max(0.0, lo - clean, clean - hi)


def states_of(items):
    """One record for each critical value, for each gap between two consecutive values and for all larger margins."""
    values = sorted({0.0} | {tolerance(c) for c in items} | {coverage_point(c) for c in items})
    states = []
    for k, v in enumerate(values):
        states.append({"kind": "at", "margin": v, "lower": v, "upper": v})
        upper = values[k + 1] if k + 1 < len(values) else None
        middle = (v + upper) / 2 if upper is not None else v + 1.0
        states.append({"kind": "between" if upper is not None else "above", "margin": middle, "lower": v, "upper": upper})
    n = len(items)
    for s in states:
        s.update(judge(items, lambda c, b=s["margin"]: b))
        s["coverage_holds"], s["error_rate_holds"], s["declaration_rate_holds"] = criteria(n, s)
    return values, states


def short(s):
    return None if s is None else {k: s[k] for k in ("kind", "margin", "lower", "upper", "declared", "opposite",
                                                     "clear_reversals", "covered")}


def summary(items, range_rules):
    n = len(items)
    values, states = states_of(items)
    usable = [s for s in states if s["coverage_holds"] and s["declaration_rate_holds"]]
    all_three = [s for s in usable if s["error_rate_holds"]]
    clean_only = [s for s in states if s["opposite"] == 0 and s["coverage_holds"]]
    best = lambda rows: max(rows, key=lambda s: (s["declared"], s["covered"], -s["margin"])) if rows else None
    out = {"n": n, "critical_values": len(values), "states": len(states), "states_meeting_all_three": len(all_three),
           "all_three_criteria": short(best(all_three)), "no_opposite_with_coverage": short(best(clean_only)),
           "range_margins": range_rules}
    if usable:
        low = min(s["opposite"] / s["declared"] for s in usable)
        out["lowest_opposite_share"] = {"share": low, "counts": sorted({(s["opposite"], s["declared"]) for s in usable
                                                                         if s["opposite"] / s["declared"] - low < TOL})}
        first, last = usable[0], usable[-1]
        still = [[TASKS[c["task"]], TIMING[c["A"]], c["B"], tolerance(c)] for c in items
                 if c["gap"]["estimate"] * c["clean_gap"]["estimate"] < 0
                 and (c["gap"]["interval"][0] - last["margin"] > 0 or c["gap"]["interval"][1] + last["margin"] < 0)]
        out["window"] = {"coverage_and_rate_hold_from": short(first), "to": short(last),
                         "opposite_declarations_in_the_whole_window": sorted(still, key=lambda r: r[3])}
    return states, out


def main():
    held = json.load(open(pinned("HELDOUT"), encoding="utf-8"))
    cal = json.load(open(pinned("CALIBRATION"), encoding="utf-8"))
    if os.path.exists(OUT_DIR):
        raise SystemExit(f"{OUT_DIR} exists")
    sources = {"": (held["test_sets"], cal["primary"]["margins"]),
               " without three models": (held["without_models_not_passed"]["test_sets"],
                                         cal["without_models_not_passed"]["primary"]["margins"]),
               ", acc_mutual_info": (held["acc_mutual_info"]["test_sets"], cal["acc_mutual_info"]["margins"])}
    checks = {"curve_points_compared": 0, "curve_equal": True, "range_rules_compared": 0, "range_rules_equal": True}
    analyses, states_out = {}, []

    def add(name, items, margins, rules):
        kinds = {"B_unknown": "unknown", "B_t": "task_margin"}
        ranged = {r: judge(items, lambda c, k=kinds[r]: float(margins[c["task"]][k])) for r in rules}
        states, summ = summary(items, ranged)
        analyses[name] = summ
        states_out.extend(dict(set=name, **s) for s in states)
        return ranged

    for suffix, (tsets, margins) in sources.items():
        for key, rules in (("P1", ("B_unknown",)), ("P3", ("B_t", "B_unknown"))):
            items = tsets[key]["comparisons"]
            ranged = add(key + suffix, items, margins, rules)
            for point in tsets[key].get("curve") or []:
                got = judge(items, lambda c, b=point["margin"]: b)
                checks["curve_points_compared"] += 1
                checks["curve_equal"] &= (got["declared"], got["opposite"], got["covered"]) == (
                    point["declared"], point["opposite"], point["coverage_evaluator"])
            for rule, got in ranged.items():
                entry = tsets[key]["rules"].get(rule) or (tsets[key].get("reported") or {}).get(rule)
                if entry:
                    j = entry.get("judgement", entry)
                    checks["range_rules_compared"] += 1
                    checks["range_rules_equal"] &= (got["declared"], got["opposite"], got["covered"]) == (
                        j["declared"], j["opposite"], j["coverage_evaluator"])
            if key == "P1" and not suffix:
                for task, label in TASKS.items():
                    add(f"P1 without {label}", [c for c in items if c["task"] != task], margins, rules)
    result = {
        "analysis": "hubble_comparison_exploratory_e10_v01",
        "script_sha256": sha256(os.path.abspath(__file__)),
        "inputs": {k: {"path": v[0], "sha256": v[1]} for k, v in PINS.items()},
        "definition": ("states: a fixed margin at each value of {0, max(0, l, -u), max(0, l - c, c - u)}, between each "
                       "two consecutive values and above the largest; criteria: evaluator coverage at least 0.85, "
                       "opposite declarations at most floor(0.05 x declared), declarations at least one fifth of the "
                       "comparisons; all_three_criteria and no_opposite_with_coverage: the state with the most "
                       "declarations; lowest_opposite_share: among states that meet coverage and declaration rate"),
        "sets": analyses, "checks": checks,
    }
    os.makedirs(OUT_DIR)
    with open(os.path.join(OUT_DIR, "E10_STATES.csv"), "x", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(states_out[0].keys()))
        wr.writeheader()
        wr.writerows(states_out)
    with open(os.path.join(OUT_DIR, "E10_RESULT.json"), "x") as fh:
        json.dump(result, fh, indent=1, ensure_ascii=False)
    if not (checks["curve_equal"] and checks["range_rules_equal"]):
        raise SystemExit(f"a check failed: {checks}")
    return result


if __name__ == "__main__":
    out = main()
    for name, v in out["sets"].items():
        a, z, low = v["all_three_criteria"], v["no_opposite_with_coverage"], v.get("lowest_opposite_share")
        print(f"{name}: n {v['n']}; all three:", f"{a['declared']} ({a['opposite']}) at {a['margin']:.4g}" if a else
              f"none; lowest share {low['counts'] if low else 'coverage and declaration rate not met together'}",
              f"; no opposite: {z['declared']} at {z['margin']:.4g}; range:",
              {k: (r["declared"], r["opposite"]) for k, r in v["range_margins"].items()})
    print("checks", out["checks"])
