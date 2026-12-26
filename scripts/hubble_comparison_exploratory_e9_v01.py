# Public copy (2026-12-23); the original, SHA-256 edac060672a0fc025c3fdb3098508e671a34f5eee5d7b7091d79afdb2502dab6, is not part of this release.
# The default of the environment variable PEA_ROOT, a folder of the analysis machine, is replaced by a placeholder; nothing else is changed.
"""Exploratory analysis E9 of the Hubble model comparison: the asymmetric margins that Proposition 5 gives when one
model is known to be clean, applied to P3 and P4 from the frozen held-out intervals and the frozen calibration.

Defined on 2026-12-20, after the results of the prospective test and of E1 to E8 were known.
Design: paper/HUBBLE_COMPARISON_EXPLORATORY_E9_DESIGN_v01_zh.md.

In P3 and P4, A is an exposed timing model and B a clean twin. The asymmetric rule declares A ahead when the
interval of the gap after deletion has l > r_+ and B ahead when u < r_-, with [r_-, r_+] the calibrated range of
the task. The registered rule B_t uses the symmetric margin max(-r_-, r_+).

Reads HELDOUT.json and CALIBRATION.json, each checked against its SHA-256; writes
evidence/hubble_comparison_v01_exploratory_e9_v01/.
"""
import sys
sys.dont_write_bytecode = True
import csv
import hashlib
import json
import os

ROOT = os.environ.get("PEA_ROOT", "PEA_ROOT is not set")
EVAL = "evidence/hubble_comparison_v01_evaluation"
OUT_DIR = os.path.join(ROOT, "evidence", "hubble_comparison_v01_exploratory_e9_v01")
PINS = {
    "HELDOUT": (f"{EVAL}/analysis/HELDOUT.json", "2255a3d8735b399d03dd4848585f20869c077b0f4aec5110860de41fb3773a88"),
    "CALIBRATION": (f"{EVAL}/analysis/CALIBRATION.json",
                    "eccd63b69973cd02a6e2ce07acc5d4d46d659a7f7d8d7caf392da450a2bfa987"),
}
SETS = ("P3", "P4")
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


def asymmetric(lo, hi, r_minus, r_plus):
    """+1 when l > r_+, -1 when u < r_-, 0 otherwise (ties within TIE unresolved)."""
    if lo - r_plus > TIE:
        return 1
    if hi - r_minus < -TIE:
        return -1
    return 0


def symmetric(lo, hi, margin):
    if lo - margin > TIE:
        return 1
    if hi + margin < -TIE:
        return -1
    return 0


def sign(x):
    return (x > 0) - (x < 0)


def run(comps, margins, zero):
    rows = []
    for c in comps:
        lo, hi = c["gap"]["interval"]
        r_minus, r_plus = (float(v) for v in margins[c["task"]]["range"])
        b_t = float(margins[c["task"]]["task_margin"])
        clean = c["clean_gap"]["estimate"]
        rows.append({"task": c["task"], "A": c["A"], "B": c["B"], "lo": lo, "hi": hi, "r_minus": r_minus,
                     "r_plus": r_plus, "B_t": b_t, "clean_gap": clean, "clean_clear": bool(c.get("clean_clear", False)),
                     "asymmetric": asymmetric(lo, hi, r_minus, r_plus), "B_t_rule": symmetric(lo, hi, b_t)})

    def count(key):
        dec = [r for r in rows if r[key] != 0]
        if zero:
            return {"declared": len(dec)}
        opp = [r for r in dec if r[key] * sign(r["clean_gap"]) < 0]
        return {"declared": len(dec), "opposite": len(opp), "clear_reversals": sum(r["clean_clear"] for r in opp),
                "opposite_list": [[r["task"], r["A"], r["B"], r["lo"], r["hi"], r["clean_gap"]] for r in opp]}

    only_asym = [r for r in rows if r["asymmetric"] != 0 and r["B_t_rule"] == 0]
    nested = all(r["asymmetric"] == r["B_t_rule"] for r in rows if r["B_t_rule"] != 0)
    summ = {"comparisons": len(rows), "asymmetric": count("asymmetric"), "B_t": count("B_t_rule"),
            "declared_by_asymmetric_only": len(only_asym), "B_t_declarations_kept_by_asymmetric": nested}
    if zero:
        summ["asymmetric"]["declared_list"] = [[r["task"], r["A"], r["lo"], r["hi"]] for r in rows if r["asymmetric"] != 0]
    return rows, summ


def main():
    held = json.load(open(pinned("HELDOUT"), encoding="utf-8"))
    cal = json.load(open(pinned("CALIBRATION"), encoding="utf-8"))
    if os.path.exists(OUT_DIR):
        raise SystemExit(f"{OUT_DIR} exists")
    sets = {"all_models": (held["test_sets"], cal["primary"]["margins"]),
            "without_models_not_passed": (held["without_models_not_passed"]["test_sets"],
                                          cal["without_models_not_passed"]["primary"]["margins"])}
    result = {
        "analysis": "hubble_comparison_exploratory_e9_v01",
        "script_sha256": sha256(os.path.abspath(__file__)),
        "inputs": {k: {"path": v[0], "sha256": v[1]} for k, v in PINS.items()},
        "definition": ("A is the exposed timing model and B the clean twin; the asymmetric rule declares A ahead when "
                       "l > r_+ and B ahead when u < r_- (tie 1e-9), with [r_-, r_+] the calibrated range of the task; "
                       "opposite: declared sign times the sign of the clean point estimate below zero; clear reversal: "
                       "opposite with a clean interval that excludes zero; in P4 the clean gap is zero by construction; "
                       "ranges and B_t from the frozen calibration of each set of models"),
    }
    os.makedirs(OUT_DIR)
    frozen_ok, nested_ok = True, True
    for name, (tsets, margins) in sets.items():
        result[name] = {}
        rows_out = []
        for s in SETS:
            zero = tsets[s]["kind"] == "zero"
            rows, summ = run(tsets[s]["comparisons"], margins, zero)
            frozen = tsets[s]["rules"]["B_t"]["judgement"]["declared"]
            summ["frozen_B_t_declared"] = frozen
            frozen_ok &= summ["B_t"]["declared"] == frozen
            nested_ok &= summ["B_t_declarations_kept_by_asymmetric"]
            result[name][s] = summ
            rows_out += [dict(set=s, **r) for r in rows]
        with open(os.path.join(OUT_DIR, f"E9_comparisons_{name}.csv"), "x", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys()))
            wr.writeheader()
            wr.writerows(rows_out)
    result["checks"] = {"B_t_equals_frozen_declarations": frozen_ok, "B_t_declarations_kept_by_asymmetric": nested_ok}
    with open(os.path.join(OUT_DIR, "E9_RESULT.json"), "x") as fh:
        json.dump(result, fh, indent=1, ensure_ascii=False)
    if not all(result["checks"].values()):
        raise SystemExit(f"a check failed: {result['checks']}")
    return result


if __name__ == "__main__":
    out = main()
    for name in ("all_models", "without_models_not_passed"):
        for s in SETS:
            v = out[name][s]
            print(name, s, "asymmetric", {k: x for k, x in v["asymmetric"].items() if not k.endswith("list")},
                  "| B_t", {k: x for k, x in v["B_t"].items() if not k.endswith("list")},
                  "| only asymmetric", v["declared_by_asymmetric_only"])
            for k in ("opposite_list", "declared_list"):
                if v["asymmetric"].get(k):
                    print("   ", k, v["asymmetric"][k])
    print("checks", out["checks"])
