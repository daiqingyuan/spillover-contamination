# Public copy (2026-12-23); the original, SHA-256 32e52135a29f18a629afbc98940b38c3745963b46404ffa01d9dc014423d76e8, is not part of this release.
# The default of the environment variable PEA_ROOT, a folder of the analysis machine, is replaced by a placeholder; nothing else is changed.
"""Exploratory analysis E5 of the Hubble model comparison, from stored outputs only.

Defined on 2026-12-20, after the results of the prospective test were known.
Design: paper/HUBBLE_COMPARISON_EXPLORATORY_E5_DESIGN_v01_zh.md.

E5 groups the declarations of the usual paired 95% interval (B = 0) in P1 by the size
of the gap after deletion that an evaluator sees, |gap estimate| < 3 or >= 3 points
(with the bands 3 to 6 and >= 6), and counts opposite declarations and clear
reversals in each group, with all models and without the three models that fell
short of the environment check. Opposite and clear reversal are defined as in the
frozen analysis (scripts/hubble_comparison_analysis_v01.py, judge and category_of).

Reads evidence/hubble_comparison_v01_evaluation/analysis/HELDOUT.json and REPORT.json;
writes evidence/hubble_comparison_v01_exploratory_e5_v01/.
"""
import sys
sys.dont_write_bytecode = True
import csv
import hashlib
import json
import os

ROOT = os.environ.get("PEA_ROOT", "PEA_ROOT is not set")
IN_DIR = os.path.join(ROOT, "evidence", "hubble_comparison_v01_evaluation", "analysis")
OUT_DIR = os.path.join(ROOT, "evidence", "hubble_comparison_v01_exploratory_e5_v01")
TIE = 1e-9
CUTS = (3.0, 6.0)
B_MAIN = 3.0


def sha256(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def declared(interval, b):
    lo, hi = interval
    return lo - b > 0 or hi + b < 0


def band(abs_gap):
    if abs_gap >= CUTS[1] - TIE:
        return "6_or_more"
    if abs_gap >= CUTS[0] - TIE:
        return "3_to_6"
    return "below_3"


def rows_of(comparisons):
    rows = []
    for c in comparisons:
        g, cg = c["gap"]["estimate"], c["clean_gap"]["estimate"]
        d0 = declared(c["gap"]["interval"], 0.0)
        d3 = declared(c["gap"]["interval"], B_MAIN)
        opposite = bool(d0 and g * cg < 0)
        rows.append({
            "task": c["task"], "A": c["A"], "B": c["B"],
            "gap": g, "gap_lo": c["gap"]["interval"][0], "gap_hi": c["gap"]["interval"][1],
            "clean_gap": cg, "clean_lo": c["clean_gap"]["interval"][0], "clean_hi": c["clean_gap"]["interval"][1],
            "clean_clear": bool(c["clean_clear"]), "abs_gap": abs(g), "band": band(abs(g)),
            "declared_B0": bool(d0), "declared_B3": bool(d3), "opposite_B0": opposite,
            "clear_reversal_B0": bool(opposite and c["clean_clear"]),
            "near_cut": any(abs(abs(g) - k) <= TIE for k in CUTS),
        })
    return rows


def count(rows):
    dec = [r for r in rows if r["declared_B0"]]
    return {"comparisons": len(rows), "declared": len(dec), "opposite": sum(r["opposite_B0"] for r in dec),
            "clear_reversals": sum(r["clear_reversal_B0"] for r in dec)}


def summary(rows):
    at3 = [r for r in rows if r["band"] != "below_3"]
    opp = [r for r in rows if r["opposite_B0"]]
    rev = [r for r in rows if r["clear_reversal_B0"]]
    return {
        "all": count(rows),
        "below_3": count([r for r in rows if r["band"] == "below_3"]),
        "3_or_more": count(at3),
        "3_to_6": count([r for r in rows if r["band"] == "3_to_6"]),
        "6_or_more": count([r for r in rows if r["band"] == "6_or_more"]),
        "3_or_more_also_declared_B3": count([r for r in at3 if r["declared_B3"]]),
        "3_or_more_not_declared_B3": count([r for r in at3 if not r["declared_B3"]]),
        "declared_B3": {"declared": sum(r["declared_B3"] for r in rows),
                        "opposite": sum(r["declared_B3"] and r["gap"] * r["clean_gap"] < 0 for r in rows),
                        "all_with_abs_gap_3_or_more": all(r["band"] != "below_3" for r in rows if r["declared_B3"])},
        "largest_abs_gap_opposite": max((r["abs_gap"] for r in opp), default=None),
        "largest_abs_gap_clear_reversal": max((r["abs_gap"] for r in rev), default=None),
        "near_cut": sum(r["near_cut"] for r in rows),
        "opposite_with_abs_gap_3_or_more": [{k: r[k] for k in ("task", "A", "B", "gap", "gap_lo", "gap_hi", "clean_gap",
                                                                "clean_lo", "clean_hi", "clear_reversal_B0",
                                                                "declared_B3")}
                                             for r in opp if r["band"] != "below_3"],
    }


def main():
    paths = {n: os.path.join(IN_DIR, n) for n in ("HELDOUT.json", "REPORT.json")}
    held = json.load(open(paths["HELDOUT.json"]))
    result = {
        "analysis": "hubble_comparison_exploratory_e5_v01",
        "status": "exploratory and descriptive, defined on 2026-12-20 after the results of the prospective test were known",
        "inputs": {n: sha256(p) for n, p in paths.items()},
        "script_sha256": sha256(os.path.abspath(__file__)) if "__file__" in globals() else None,
        "definition": ("P1 comparisons declared by the usual paired 95% interval (B = 0), grouped by the absolute "
                       "point estimate of the gap after deletion (below 3 points, 3 or more; bands 3 to 6 and 6 or "
                       "more; values within 1e-9 of a cut go to the higher band); opposite: declared and the point "
                       "estimates of the gap after deletion and of the clean gap have opposite signs; clear reversal: "
                       "opposite and the interval of the clean gap excludes 0"),
    }
    sets = {"all_models": held["test_sets"]["P1"]["comparisons"],
            "without_models_not_passed": held["without_models_not_passed"]["test_sets"]["P1"]["comparisons"]}
    os.makedirs(OUT_DIR, exist_ok=True)
    for name, comps in sets.items():
        rows = rows_of(comps)
        result[name] = summary(rows)
        with open(os.path.join(OUT_DIR, f"E5_P1_{name}.csv"), "x", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for r in rows:
                w.writerow(r)
    a = result["all_models"]
    checks = {
        "B0_counts_equal_frozen": (a["all"]["declared"], a["all"]["opposite"], a["all"]["clear_reversals"]) == (117, 28, 18),
        "B3_counts_equal_frozen": (a["declared_B3"]["declared"], a["declared_B3"]["opposite"]) == (70, 10),
        "B3_declarations_have_abs_gap_3_or_more": a["declared_B3"]["all_with_abs_gap_3_or_more"],
        "groups_add_up": all(result[n]["below_3"][k] + result[n]["3_or_more"][k] == result[n]["all"][k]
                             for n in sets for k in ("comparisons", "declared", "opposite", "clear_reversals")),
    }
    result["checks"] = checks
    with open(os.path.join(OUT_DIR, "E5_RESULT.json"), "x") as fh:
        json.dump(result, fh, indent=1, ensure_ascii=False)
    if not all(checks.values()):
        raise SystemExit(f"a check failed: {checks}")
    return result


if __name__ == "__main__":
    out = main()
    for name in ("all_models", "without_models_not_passed"):
        s = out[name]
        print(name, {k: s[k] for k in ("all", "below_3", "3_or_more", "3_to_6", "6_or_more", "3_or_more_also_declared_B3",
                                       "3_or_more_not_declared_B3", "largest_abs_gap_opposite",
                                       "largest_abs_gap_clear_reversal", "near_cut")})
    print("checks", out["checks"])
