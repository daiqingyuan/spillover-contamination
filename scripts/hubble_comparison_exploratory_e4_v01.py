# Public copy (2026-12-23); the original, SHA-256 cabeeac1c64c7a812f2022ebd95eb7ab966a10100cfb2fc1703ef21026537ac8, is not part of this release.
# The default of the environment variable PEA_ROOT, a folder of the analysis machine, is replaced by a placeholder; nothing else is changed.
"""Exploratory analysis E4 of the Hubble model comparison, from stored outputs only.

Defined on 2026-12-19, after the results of the prospective test were known.
Design: paper/HUBBLE_COMPARISON_EXPLORATORY_E4_DESIGN_v01_zh.md.

E4 judges each P1 comparison with a range rule whose spillover range is recomputed
without the configuration being compared (variant "five"), and, in a stricter
variant, also without 1B/100B, the configuration of the timing models (variant
"four"). Both are computed with all models and without the three models that fell
short of the environment check.

Reads evidence/hubble_comparison_v01_evaluation/analysis/HELDOUT.json,
CALIBRATION.json and REPORT.json; writes evidence/hubble_comparison_v01_exploratory_e4_v01/.
"""
import sys
sys.dont_write_bytecode = True
import csv
import hashlib
import json
import os

ROOT = os.environ.get("PEA_ROOT", "PEA_ROOT is not set")
IN_DIR = os.path.join(ROOT, "evidence", "hubble_comparison_v01_evaluation", "analysis")
OUT_DIR = os.path.join(ROOT, "evidence", "hubble_comparison_v01_exploratory_e4_v01")
TOL = 1e-9
TIMING_CONFIGURATION = "1B/100B"


def sha256(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def sign(x):
    return 0 if abs(x) <= TOL else (1 if x > 0 else -1)


def declare(interval, margin):
    lo, hi = interval
    if lo - margin > 0:
        return 1
    if hi + margin < 0:
        return -1
    return 0


def width_without(spill, task, drop):
    values = [s[task] for c, s in spill.items() if c not in drop]
    return max(0.0, max(values)) - min(0.0, min(values))


def judge(comparisons, spill, registered_margins, drop_extra):
    rows = []
    for c in comparisons:
        task, lo_hi = c["task"], c["gap"]["interval"]
        clean = c["clean_gap"]["estimate"]
        margin = width_without(spill, task, {c["B"]} | drop_extra)
        d = declare(lo_hi, margin)
        d_reg = declare(lo_hi, registered_margins[task]["unknown"])
        opposite = bool(d != 0 and sign(clean) not in (0, d))
        rows.append({
            "task": task, "A": c["A"], "B": c["B"],
            "gap": c["gap"]["estimate"], "gap_lo": lo_hi[0], "gap_hi": lo_hi[1],
            "clean_gap": clean, "clean_lo": c["clean_gap"]["interval"][0], "clean_hi": c["clean_gap"]["interval"][1],
            "clean_clear": bool(c["clean_clear"]),
            "margin_registered": registered_margins[task]["unknown"], "margin_recomputed": margin,
            "declared_registered": d_reg, "declared_recomputed": d,
            "opposite": opposite, "clear_reversal": bool(opposite and c["clean_clear"]),
            "covered": bool(lo_hi[0] - margin - TOL <= clean <= lo_hi[1] + margin + TOL),
        })
    return rows


def summary(rows):
    declared = [r for r in rows if r["declared_recomputed"] != 0]
    return {
        "n": len(rows),
        "declared": len(declared),
        "opposite": sum(r["opposite"] for r in rows),
        "clear_reversals": sum(r["clear_reversal"] for r in rows),
        "covered": sum(r["covered"] for r in rows),
        "coverage": sum(r["covered"] for r in rows) / len(rows),
        "declared_registered": sum(r["declared_registered"] != 0 for r in rows),
        "added": sum(r["declared_recomputed"] != 0 and r["declared_registered"] == 0 for r in rows),
        "lost": sum(r["declared_recomputed"] == 0 and r["declared_registered"] != 0 for r in rows),
        "error_limit_5_percent": int(0.05 * len(declared) + TOL),
        "opposite_list": [{k: r[k] for k in ("task", "A", "B", "gap", "gap_lo", "gap_hi", "clean_gap", "clean_lo",
                                             "clean_hi", "clear_reversal", "margin_recomputed")}
                          for r in rows if r["opposite"]],
    }


def spill_of(calibration):
    return {cfg: {t: v["sigma_X"]["estimate"] for t, v in tasks.items()}
            for cfg, tasks in calibration["configurations"].items()}


def main():
    paths = {name: os.path.join(IN_DIR, name) for name in ("HELDOUT.json", "CALIBRATION.json", "REPORT.json")}
    held, cal, report = (json.load(open(paths[n])) for n in ("HELDOUT.json", "CALIBRATION.json", "REPORT.json"))
    result = {
        "analysis": "hubble_comparison_exploratory_e4_v01",
        "status": "exploratory, defined on 2026-12-19 after the results of the prospective test were known",
        "inputs": {n: sha256(p) for n, p in paths.items()},
        "script_sha256": sha256(os.path.abspath(__file__)) if "__file__" in globals() else None,
        "definition": ("each P1 comparison of a timing model A with the perturbed model of configuration B is judged "
                       "with B_unknown recomputed as the width of [min(0, min sigma_c), max(0, max sigma_c)] over the "
                       "calibration configurations c other than B (variant five) or other than B and 1B/100B "
                       "(variant four); a winner is declared when the paired 95% interval of the gap after deletion "
                       "clears the recomputed margin"),
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    analyses = {
        "all_models": (held["test_sets"]["P1"]["comparisons"], spill_of(cal["primary"]), report["margins"]),
        "without_models_not_passed": (held["without_models_not_passed"]["test_sets"]["P1"]["comparisons"],
                                      spill_of(cal["without_models_not_passed"]["primary"]),
                                      report["without_models_not_passed"]["margins"]),
    }
    for name, (comps, spill, margins) in analyses.items():
        result[name] = {"configurations": sorted(spill)}
        for variant, drop_extra in (("five", set()), ("four", {TIMING_CONFIGURATION})):
            rows = judge(comps, spill, margins, drop_extra)
            result[name][variant] = summary(rows)
            with open(os.path.join(OUT_DIR, f"E4_P1_{name}_{variant}.csv"), "x", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                for r in rows:
                    w.writerow(r)
    with open(os.path.join(OUT_DIR, "E4_RESULT.json"), "x") as fh:
        json.dump(result, fh, indent=1, ensure_ascii=False)
    return result


if __name__ == "__main__":
    out = main()
    for name in ("all_models", "without_models_not_passed"):
        for variant in ("five", "four"):
            s = out[name][variant]
            print(name, variant, {k: s[k] for k in ("n", "declared", "opposite", "clear_reversals", "covered",
                                                     "coverage", "declared_registered", "added", "lost",
                                                     "error_limit_5_percent")})
