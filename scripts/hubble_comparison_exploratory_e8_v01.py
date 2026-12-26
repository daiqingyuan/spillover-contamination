# Public copy (2026-12-23); the original, SHA-256 e50c5b0974256d2c26b23625ac186b0e5ce696769876fa53c449bca750945880, is not part of this release.
# The default of the environment variable PEA_ROOT, a folder of the analysis machine, is replaced by a placeholder; nothing else is changed.
"""Exploratory analysis E8 of the Hubble model comparison: how much undetected exposure among the retained
items the declarations of P1 and P3 can absorb, from the frozen held-out intervals.

Defined on 2026-12-20, after the results of the prospective test and of E1 to E7 were known.
Design: paper/HUBBLE_COMPARISON_EXPLORATORY_E8_DESIGN_v01_zh.md.

If a share eps of the retained items was exposed to at least one model and not deleted, and the spillover
difference on the other items is at most the margin B, the gap after deletion differs from the clean gap by
at most (1 - eps) B + eps M, where M is the worst difference of the two models' changes on one such item: 100
points of accuracy when the two changes cannot have opposite signs (in P3, where one model is a clean twin),
200 in general. A declaration survives eps when B_crit exceeds that bound; its tolerance is
eps_crit = (B_crit - B) / (M - B).

Reads HELDOUT.json and CALIBRATION.json, each checked against its SHA-256; writes
evidence/hubble_comparison_v01_exploratory_e8_v01/.
"""
import sys
sys.dont_write_bytecode = True
import csv
import hashlib
import json
import os
import statistics

ROOT = os.environ.get("PEA_ROOT", "PEA_ROOT is not set")
EVAL = "evidence/hubble_comparison_v01_evaluation"
OUT_DIR = os.path.join(ROOT, "evidence", "hubble_comparison_v01_exploratory_e8_v01")
PINS = {
    "HELDOUT": (f"{EVAL}/analysis/HELDOUT.json", "2255a3d8735b399d03dd4848585f20869c077b0f4aec5110860de41fb3773a88"),
    "CALIBRATION": (f"{EVAL}/analysis/CALIBRATION.json",
                    "eccd63b69973cd02a6e2ce07acc5d4d46d659a7f7d8d7caf392da450a2bfa987"),
}
EPS = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.10)
RUNS = (("P1", "B_unknown", 100.0), ("P1", "B_unknown", 200.0), ("P3", "B_t", 100.0), ("P3", "B_unknown", 100.0))
EXAMPLE = ("popqa_hubble", "ir_0_50", "8B/500B")
TIE = 1e-9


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


def declaration(lo, hi, margin):
    """+1 when l - B > 0, -1 when u + B < 0, 0 otherwise (ties within TIE unresolved), as in SpillCheck."""
    if lo - margin > TIE:
        return 1
    if hi + margin < -TIE:
        return -1
    return 0


def tolerance(lo, hi):
    return max(0.0, lo, -hi)


def margin_value(rule, margins, task):
    return float(margins[task][{"B_unknown": "unknown", "B_t": "task_margin"}[rule]])


def run(comps, rule, M, margins):
    rows = []
    for c in comps:
        lo, hi = c["gap"]["interval"]
        b = margin_value(rule, margins, c["task"])
        bc = tolerance(lo, hi)
        declared = declaration(lo, hi, b) != 0
        row = {"task": c["task"], "A": c["A"], "B": c["B"], "lo": lo, "hi": hi, "B_crit": bc, "margin": b,
               "declared": declared, "eps_crit": (bc - b) / (M - b) if declared else None}
        for e in EPS:
            row[f"declared_at_{e:g}"] = declaration(lo, hi, (1 - e) * b + M * e) != 0
        rows.append(row)
    tol = sorted(r["eps_crit"] for r in rows if r["declared"])
    return rows, {
        "rule": rule, "M": M, "comparisons": len(rows),
        "declared_by_eps": {f"{e:g}": sum(r[f"declared_at_{e:g}"] for r in rows) for e in EPS},
        "eps_crit_min": tol[0] if tol else None, "eps_crit_median": statistics.median(tol) if tol else None,
        "eps_crit_max": tol[-1] if tol else None,
        "eps_crit_at_least_1pc": sum(t >= 0.01 for t in tol), "eps_crit_at_least_5pc": sum(t >= 0.05 for t in tol),
    }


def main():
    held = json.load(open(pinned("HELDOUT"), encoding="utf-8"))
    cal = json.load(open(pinned("CALIBRATION"), encoding="utf-8"))
    if os.path.exists(OUT_DIR):
        raise SystemExit(f"{OUT_DIR} exists")
    sets = {"all_models": (held["test_sets"], cal["primary"]["margins"]),
            "without_models_not_passed": (held["without_models_not_passed"]["test_sets"],
                                          cal["without_models_not_passed"]["primary"]["margins"])}
    result = {
        "analysis": "hubble_comparison_exploratory_e8_v01",
        "script_sha256": sha256(os.path.abspath(__file__)),
        "inputs": {k: {"path": v[0], "sha256": v[1]} for k, v in PINS.items()},
        "definition": ("a declaration survives a share eps of undetected exposed items among the retained items when "
                       "l - m > 0 or u + m < 0 for m = (1 - eps) B + eps M (tie 1e-9); M = 100 points when the two "
                       "models' changes on such an item cannot have opposite signs (P3: one model is a clean twin), "
                       "M = 200 in general; eps_crit = (B_crit - B) / (M - B) for declared comparisons; margins from "
                       "the frozen calibration of each set of models"),
        "eps": list(EPS),
    }
    os.makedirs(OUT_DIR)
    frozen_ok = True
    for name, (tsets, margins) in sets.items():
        result[name] = {}
        rows_out = []
        for s, rule, M in RUNS:
            rows, summ = run(tsets[s]["comparisons"], rule, M, margins)
            frozen = tsets[s]["rules"][rule]["judgement"]["declared"]
            summ["frozen_declared"] = frozen
            frozen_ok &= summ["declared_by_eps"]["0"] == frozen
            result[name][f"{s} {rule} M={M:g}"] = summ
            rows_out += [dict(set=s, rule=rule, M=M, **r) for r in rows]
            if name == "all_models" and s == "P1":
                ex = [r for r in rows if (r["task"], r["A"], r["B"]) == EXAMPLE]
                if len(ex) == 1:
                    result.setdefault("example", {"task": EXAMPLE[0], "A": EXAMPLE[1], "B": EXAMPLE[2],
                                                  "B_crit": ex[0]["B_crit"], "margin": ex[0]["margin"]})
                    result["example"][f"eps_crit_M{M:g}"] = ex[0]["eps_crit"]
        with open(os.path.join(OUT_DIR, f"E8_comparisons_{name}.csv"), "x", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys()))
            wr.writeheader()
            wr.writerows(rows_out)
    result["checks"] = {"eps_zero_equals_frozen_declarations": frozen_ok, "example_found": "example" in result}
    with open(os.path.join(OUT_DIR, "E8_RESULT.json"), "x") as fh:
        json.dump(result, fh, indent=1, ensure_ascii=False)
    if not all(result["checks"].values()):
        raise SystemExit(f"a check failed: {result['checks']}")
    return result


if __name__ == "__main__":
    out = main()
    for name in ("all_models", "without_models_not_passed"):
        for k, v in out[name].items():
            print(name, k, v["declared_by_eps"], "| eps_crit min/median/max",
                  *(None if x is None else round(x, 4) for x in (v["eps_crit_min"], v["eps_crit_median"], v["eps_crit_max"])),
                  "| >=1%:", v["eps_crit_at_least_1pc"], ">=5%:", v["eps_crit_at_least_5pc"])
    print("example", out["example"])
    print("checks", out["checks"])
