"""Recompute, from the frozen intervals, every judgement of the prospective test of the paper with SpillCheck.

    python -I reproduce/hubble_decisions.py

For each test set (P1 to P4 and the four sets of TS) and each rule, the declarations, opposite
declarations, coverage and classes are recomputed with spillcheck.rules and spillcheck.evaluate, the
margins B_t and B_unknown taken from the built-in tables of the package, and compared with the frozen
judgements; so are the curves of fixed margins, C1, the outcomes drawn in Figure 4 and the counts of E5.
Writes HUBBLE_DECISIONS_CHECK.json to reproduce/out/ or SPILLCHECK_OUT and exits with status 1 if anything differs.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from spillcheck.calibration import Calibration, load_calibration, margins_from_spillovers  # noqa: E402
from spillcheck.evaluate import classify, judge, outcome  # noqa: E402
from spillcheck.rules import TIE, declaration  # noqa: E402

FIXED = {"B=3": 3.0, "B=5.9625": 5.9625}
FIELDS = ("n", "declared", "opposite", "same_sign", "coverage_evaluator", "coverage_of_bias", "clean_order_clear",
          "recovered", "zero_by_construction", "declaration_rate", "error_rate", "coverage_evaluator_rate",
          "coverage_of_bias_rate", "recovered_share")


def same(a, b):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    return math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-12)


def margin_function(rule, table, b_star):
    if rule in FIXED:
        return lambda it: FIXED[rule]
    if rule == "B_star":
        return lambda it: b_star
    if rule == "B_unknown":
        return lambda it: table.get(it["task"]).B_unknown
    if rule == "B_t":
        return lambda it: table.get(it["task"]).B_t
    raise KeyError(rule)


def check_sets(name, test_sets, table, b_star, problems):
    summary = {}
    for set_name, entry in test_sets.items():
        items = entry["comparisons"]
        row = {}
        for group in ("rules", "reported"):
            for rule, frozen in entry[group].items():
                j = judge(items, margin_function(rule, table, b_star))
                fj = frozen["judgement"] if group == "rules" else frozen
                diff = [f for f in FIELDS if not same(j[f], fj[f])]
                if group == "rules":
                    cls = classify(j, entry["kind"])["class_"]
                    if cls != frozen["classification"]["class_"]:
                        diff.append("class")
                if diff:
                    problems.append(f"{name}/{set_name}/{rule}: {diff}")
                row[rule] = {"declared": j["declared"], "opposite": j["opposite"],
                             "coverage": j["coverage_evaluator_rate"], "matches": not diff}
        bad_curve = []
        for frozen in entry["curve"]:
            b = frozen["margin"]
            j = judge(items, lambda it, b=b: b)
            if any(not same(j[f], frozen[f]) for f in FIELDS):
                bad_curve.append(b)
        if bad_curve:
            problems.append(f"{name}/{set_name}/curve at B = {bad_curve}")
        row["curve_points"] = len(entry["curve"])
        summary[set_name] = row
    return summary


def check_c1(name, c1, table, problems):
    meets = inside = 0
    for cell in c1["cells"]:
        m = table.get(cell["task"])
        lo, hi = cell["spillover"]["interval"]
        est = cell["spillover"]["estimate"]
        meet = lo <= m.upper and hi >= m.lower
        ins = m.lower <= est <= m.upper
        if meet != cell["meets"] or ins != cell["point_inside"] or [m.lower, m.upper] != cell["range"]:
            problems.append(f"{name}/C1 cell {cell['model']} {cell['task']}")
        meets += meet
        inside += ins
    if meets != c1["meeting"] or inside != c1["point_inside"]:
        problems.append(f"{name}/C1 totals")
    return {"meeting": meets, "n": len(c1["cells"]), "point_inside": inside}


def figure4(p1, table):
    counts = {}
    for rule, margin in (("usual interval", lambda it: 0.0), ("B_unknown", lambda it: table.get(it["task"]).B_unknown)):
        c = {}
        for it in p1:
            k = outcome(it, margin(it))
            c[k] = c.get(k, 0) + 1
        counts[rule] = dict(sorted(c.items()))
    return counts


CUTS = (3.0, 6.0)


def e5(p1):
    """Every count of E5, recomputed here with the package's rules from the frozen intervals."""
    rows = []
    for it in p1:
        lo, hi = it["gap"]["interval"]
        g, c = it["gap"]["estimate"], it["clean_gap"]["estimate"]
        a = abs(g)
        band = "6_or_more" if a >= CUTS[1] - TIE else "3_to_6" if a >= CUTS[0] - TIE else "below_3"
        d0, d3 = declaration(lo, hi, 0.0) != 0, declaration(lo, hi, 3.0) != 0
        opp = d0 and g * c < 0
        rows.append(dict(key=(it["task"], it["A"], it["B"]), abs_gap=a, band=band, d0=d0, d3=d3, opp=opp,
                         rev=opp and bool(it["clean_clear"]), opp3=d3 and g * c < 0,
                         near=any(abs(a - k) <= TIE for k in CUTS)))

    def count(rs):
        dec = [r for r in rs if r["d0"]]
        return {"comparisons": len(rs), "declared": len(dec), "opposite": sum(r["opp"] for r in dec),
                "clear_reversals": sum(r["rev"] for r in dec)}

    upper = [r for r in rows if r["band"] != "below_3"]
    return {
        "all": count(rows),
        "below_3": count([r for r in rows if r["band"] == "below_3"]),
        "3_or_more": count(upper),
        "3_to_6": count([r for r in rows if r["band"] == "3_to_6"]),
        "6_or_more": count([r for r in rows if r["band"] == "6_or_more"]),
        "3_or_more_also_declared_B3": count([r for r in upper if r["d3"]]),
        "3_or_more_not_declared_B3": count([r for r in upper if not r["d3"]]),
        "declared_B3": {"declared": sum(r["d3"] for r in rows), "opposite": sum(r["opp3"] for r in rows),
                        "all_with_abs_gap_3_or_more": all(r["band"] != "below_3" for r in rows if r["d3"])},
        "largest_abs_gap_opposite": max((r["abs_gap"] for r in rows if r["opp"]), default=None),
        "largest_abs_gap_clear_reversal": max((r["abs_gap"] for r in rows if r["rev"]), default=None),
        "near_cut": sum(r["near"] for r in rows),
        "opposite_with_abs_gap_3_or_more": sorted(r["key"] for r in upper if r["opp"]),
    }


def e5_differences(name, mine, frozen):
    out = []
    for k, v in mine.items():
        f = frozen[k]
        if k == "opposite_with_abs_gap_3_or_more":
            f = sorted((x["task"], x["A"], x["B"]) for x in f)
        if v != f:
            out.append(f"E5 {name} {k}")
    missing = set(frozen) - set(mine)
    return out + [f"E5 {name} {k} not recomputed" for k in sorted(missing)]


def mutual_info_table(cal):
    tasks = {t: margins_from_spillovers(t, m["spillovers"]) for t, m in cal["acc_mutual_info"]["margins"].items()}
    for t, m in tasks.items():
        f = cal["acc_mutual_info"]["margins"][t]
        assert [m.lower, m.upper] == f["range"] and m.B_unknown == f["unknown"] and m.B_t == f["task_margin"], t
    return Calibration("hubble-v1-acc_mutual_info", "acc_mutual_info, built from the frozen record", "accuracy points",
                       tasks)


def main():
    held, cal = C.load_json("HELDOUT"), C.load_json("CALIBRATION")
    main_table, env_table = load_calibration("hubble-v1"), load_calibration("hubble-v1-env-passed")
    problems = []
    for task in C.ROWS:                       # the built-in tables against the frozen calibration
        for table, margins in ((main_table, cal["primary"]["margins"]),
                               (env_table, cal["without_models_not_passed"]["primary"]["margins"])):
            m = table.get(task)
            if [m.lower, m.upper] != margins[task]["range"] or m.B_unknown != margins[task]["unknown"] \
                    or m.B_t != margins[task]["task_margin"]:
                problems.append(f"table {table.name}/{task}")
    result = {"inputs": {k: C.FILES[k][1] for k in ("HELDOUT", "CALIBRATION", "E5")}}
    result["main"] = check_sets("main", held["test_sets"], main_table, cal["primary"]["b_star"]["value"], problems)
    result["main_c1"] = check_c1("main", held["c1"], main_table, problems)
    result["acc_mutual_info"] = check_sets("acc_mutual_info", held["acc_mutual_info"]["test_sets"],
                                           mutual_info_table(cal), cal["acc_mutual_info"]["b_star"]["value"], problems)
    w = held["without_models_not_passed"]
    result["without_models_not_passed"] = check_sets("without", w["test_sets"], env_table,
                                                     cal["without_models_not_passed"]["primary"]["b_star"]["value"],
                                                     problems)
    result["without_c1"] = check_c1("without", w["c1"], env_table, problems)
    p1 = held["test_sets"]["P1"]["comparisons"]
    result["figure4"] = figure4(p1, main_table)
    expected_fig4 = {"usual interval": {"clean_direction": 89, "clear_reversal": 18, "none": 63,
                                        "opposite_clean_unclear": 10},
                     "B_unknown": {"clean_direction": 30, "none": 150}}
    if result["figure4"] != expected_fig4:
        problems.append(f"figure 4 outcomes {result['figure4']}")
    e5_frozen = C.load_json("E5")
    groups = {"all_models": e5(p1), "without_models_not_passed": e5(w["test_sets"]["P1"]["comparisons"])}
    for name, g in groups.items():
        problems += e5_differences(name, g, e5_frozen[name])
    result["e5"] = {name: {k: (v if k != "opposite_with_abs_gap_3_or_more" else [list(x) for x in v])
                           for k, v in g.items()} for name, g in groups.items()}
    result["problems"] = problems
    result["all_match"] = not problems
    p = C.write_json("HUBBLE_DECISIONS_CHECK.json", result)
    print(f"{'all judgements match' if not problems else 'DIFFERENCES: ' + '; '.join(problems)}  ->  {p}")
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
