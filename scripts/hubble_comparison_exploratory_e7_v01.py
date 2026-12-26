# Public copy (2026-12-23); the original, SHA-256 a2c3579cb94187fbbd9a63f91133ff83bfedea8dc6258ba45427f70ce2b3543a, is not part of this release.
# The default of the environment variable PEA_ROOT, a folder of the analysis machine, is replaced by a placeholder; nothing else is changed.
"""Exploratory analysis E7 of the Hubble model comparison: the comparisons of P1 and P3 counted by their
clean gaps, from the frozen held-out intervals.

Defined on 2026-12-20, after the results of the prospective test and of E1 to E6 were known.
Design: paper/HUBBLE_COMPARISON_EXPLORATORY_E7_DESIGN_v01_zh.md.

The 180 comparisons of P1 and of P3 rest on 30 clean gaps, those of the 1B/100B twin against the twins of
the five other configurations on six tasks; each clean gap stands behind the comparisons of the six timing
models. For each rule, E7 counts the declarations, the opposite declarations and the clear reversals by
comparison and by clean gap, with all models and without the three models that fell short of the
environment check.

Reads HELDOUT.json and CALIBRATION.json, each checked against its SHA-256; writes
evidence/hubble_comparison_v01_exploratory_e7_v01/.
"""
import sys
sys.dont_write_bytecode = True
import csv
import hashlib
import json
import os
from collections import defaultdict

ROOT = os.environ.get("PEA_ROOT", "PEA_ROOT is not set")
EVAL = "evidence/hubble_comparison_v01_evaluation"
OUT_DIR = os.path.join(ROOT, "evidence", "hubble_comparison_v01_exploratory_e7_v01")
PINS = {
    "HELDOUT": (f"{EVAL}/analysis/HELDOUT.json", "2255a3d8735b399d03dd4848585f20869c077b0f4aec5110860de41fb3773a88"),
    "CALIBRATION": (f"{EVAL}/analysis/CALIBRATION.json",
                    "eccd63b69973cd02a6e2ce07acc5d4d46d659a7f7d8d7caf392da450a2bfa987"),
}
TASKS = ("popqa_hubble", "mmlu_hubble", "hellaswag_hubble", "piqa_hubble", "winogrande_hubble_infill",
         "winogrande_hubble_mcq")
RULES = {"P1": ("B=0", "B=3", "B_unknown"), "P3": ("B=0", "B_t", "B_unknown")}
FIXED = {"B=0": 0.0, "B=3": 3.0}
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


def margin_of(rule, margins):
    if rule in FIXED:
        return lambda c: FIXED[rule]
    key = {"B_unknown": "unknown", "B_t": "task_margin"}[rule]
    return lambda c: float(margins[c["task"]][key])


def outcome(c, b):
    """As in the frozen analysis: none, clean_direction, opposite_clean_unclear, clear_reversal or
    declared_zero_clean_gap."""
    lo, hi = c["gap"]["interval"]
    if declaration(lo, hi, b) == 0:
        return "none"
    prod = c["gap"]["estimate"] * c["clean_gap"]["estimate"]
    if prod < 0:
        return "clear_reversal" if c["clean_clear"] else "opposite_clean_unclear"
    return "clean_direction" if prod > 0 else "declared_zero_clean_gap"


def frozen_judgement(entry, rule):
    """The frozen counts of a rule: registered or reported judgements, or the point of the curve."""
    if rule in entry["rules"]:
        return entry["rules"][rule]["judgement"]
    if rule in entry["reported"]:
        return entry["reported"][rule]
    b = FIXED[rule]
    for point in entry["curve"]:
        if abs(point["margin"] - b) <= TIE:
            return point
    raise KeyError(rule)


def by_clean_gap(comparisons):
    groups = defaultdict(list)
    for c in comparisons:
        groups[(c["task"], c["B"])].append(c)
    return groups


def summarise(entry, rule, margins):
    comps = entry["comparisons"]
    m = margin_of(rule, margins)
    outs = [(c, outcome(c, m(c))) for c in comps]
    declared = sum(o != "none" for _, o in outs)
    opposite = sum(o in ("clear_reversal", "opposite_clean_unclear") for _, o in outs)
    clear = sum(o == "clear_reversal" for _, o in outs)
    groups = by_clean_gap(comps)
    gap_rows = []
    for (task, conf), cs in sorted(groups.items(), key=lambda kv: (TASKS.index(kv[0][0]), kv[0][1])):
        o = [outcome(c, m(c)) for c in cs]
        cg = cs[0]["clean_gap"]
        gap_rows.append({
            "task": task, "configuration": conf, "comparisons": len(cs),
            "clean_estimate": cg["estimate"], "clean_lo": cg["interval"][0], "clean_hi": cg["interval"][1],
            "clean_clear": bool(cs[0]["clean_clear"]),
            "declared": sum(x != "none" for x in o),
            "clean_direction": sum(x == "clean_direction" for x in o),
            "opposite": sum(x in ("clear_reversal", "opposite_clean_unclear") for x in o),
            "clear_reversal": sum(x == "clear_reversal" for x in o),
        })
    with_clear = [g for g in gap_rows if g["clear_reversal"]]
    fj = frozen_judgement(entry, rule)
    return {
        "comparisons": len(comps), "declared": declared, "opposite": opposite, "clear_reversals": clear,
        "clean_gaps": len(gap_rows), "clean_gaps_clear": sum(g["clean_clear"] for g in gap_rows),
        "clean_gaps_with_declaration": sum(g["declared"] > 0 for g in gap_rows),
        "clean_gaps_with_clean_direction_declaration": sum(g["clean_direction"] > 0 for g in gap_rows),
        "clean_gaps_with_opposite": sum(g["opposite"] > 0 for g in gap_rows),
        "clean_gaps_with_clear_reversal": len(with_clear),
        "clean_gaps_with_clear_reversal_by_task": {t: sum(g["task"] == t for g in with_clear) for t in TASKS},
        "tasks_with_clear_reversal": sum(any(g["task"] == t for g in with_clear) for t in TASKS),
        "largest_opposite_on_one_clean_gap": max((g["opposite"] for g in gap_rows), default=0),
        "clean_gaps_with_opposite_list": [(g["task"], g["configuration"], g["opposite"], g["clear_reversal"],
                                           g["clean_estimate"]) for g in gap_rows if g["opposite"]],
        "frozen_declared": fj["declared"], "frozen_opposite": fj["opposite"],
        "matches_frozen": declared == fj["declared"] and opposite == fj["opposite"],
    }, gap_rows


def main():
    held = json.load(open(pinned("HELDOUT"), encoding="utf-8"))
    cal = json.load(open(pinned("CALIBRATION"), encoding="utf-8"))
    if os.path.exists(OUT_DIR):
        raise SystemExit(f"{OUT_DIR} exists")
    sets = {"all_models": (held["test_sets"], cal["primary"]["margins"]),
            "without_models_not_passed": (held["without_models_not_passed"]["test_sets"],
                                          cal["without_models_not_passed"]["primary"]["margins"])}
    result = {
        "analysis": "hubble_comparison_exploratory_e7_v01",
        "script_sha256": sha256(os.path.abspath(__file__)),
        "inputs": {k: {"path": v[0], "sha256": v[1]} for k, v in PINS.items()},
        "definition": ("clean gap: the gap of the 1B/100B twin against the twin of the other configuration on one "
                       "task, shared by the comparisons of the six timing models; declared: l - B > 0 or u + B < 0 "
                       "(tie 1e-9); opposite: declared with point estimates of the gap after deletion and of the clean "
                       "gap of opposite signs; clear reversal: opposite with a clean interval that excludes zero; "
                       "margins B_unknown and B_t from the frozen calibration of each set of models"),
    }
    os.makedirs(OUT_DIR)
    shared = True
    for name, (tsets, margins) in sets.items():
        result[name] = {}
        rows_out = []
        for s, rules in RULES.items():
            groups = by_clean_gap(tsets[s]["comparisons"])
            shared &= all(len({json.dumps(c["clean_gap"], sort_keys=True) for c in cs}) == 1 for cs in groups.values())
            result[name][s] = {}
            for rule in rules:
                summ, gap_rows = summarise(tsets[s], rule, margins)
                result[name][s][rule] = summ
                rows_out += [dict(set=s, rule=rule, **g) for g in gap_rows]
        with open(os.path.join(OUT_DIR, f"E7_clean_gaps_{name}.csv"), "x", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys()))
            wr.writeheader()
            wr.writerows(rows_out)
    result["checks"] = {
        "counts_equal_frozen": all(result[n][s][r]["matches_frozen"] for n in sets for s in RULES for r in RULES[s]),
        "clean_gap_shared_within_group": shared,
        "p1_p3_clean_gaps_30_and_24": all(result["all_models"][s][RULES[s][0]]["clean_gaps"] == 30 and
                                          result["without_models_not_passed"][s][RULES[s][0]]["clean_gaps"] == 24
                                          for s in RULES),
    }
    with open(os.path.join(OUT_DIR, "E7_RESULT.json"), "x") as fh:
        json.dump(result, fh, indent=1, ensure_ascii=False)
    if not all(result["checks"].values()):
        raise SystemExit(f"a check failed: {result['checks']}")
    return result


if __name__ == "__main__":
    out = main()
    for name in ("all_models", "without_models_not_passed"):
        for s in RULES:
            for rule, v in out[name][s].items():
                print(name, s, rule, {k: v[k] for k in ("comparisons", "declared", "opposite", "clear_reversals",
                                                         "clean_gaps", "clean_gaps_clear", "clean_gaps_with_declaration",
                                                         "clean_gaps_with_opposite", "clean_gaps_with_clear_reversal",
                                                         "tasks_with_clear_reversal",
                                                         "largest_opposite_on_one_clean_gap")})
    print("checks", out["checks"])
