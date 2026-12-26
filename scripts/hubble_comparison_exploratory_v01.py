# Public copy (2026-12-23); the original, SHA-256 552d6f5c33483740ff7e72b52e4d26b7a3ba84f9af9f89cc3bee81e0dea161b2, is not part of this release.
# The default of the environment variable PEA_ROOT, a folder of the analysis machine, is replaced by a placeholder; nothing else is changed.
"""Exploratory analyses E1-E3 of the Hubble model comparison, from stored outputs only.

Defined after the frozen analysis was known (post hoc). Design:
paper/HUBBLE_COMPARISON_EXPLORATORY_DESIGN_v01_zh.md. Reads
evidence/hubble_comparison_v01_evaluation/analysis/HELDOUT.json and REPORT.json;
writes evidence/hubble_comparison_v01_exploratory_v01/.
"""
import sys
sys.dont_write_bytecode = True
import collections
import csv
import hashlib
import json
import os

ROOT = os.environ.get("PEA_ROOT", "PEA_ROOT is not set")
IN_DIR = os.path.join(ROOT, "evidence", "hubble_comparison_v01_evaluation", "analysis")
OUT_DIR = os.path.join(ROOT, "evidence", "hubble_comparison_v01_exploratory_v01")
TOL = 1e-9
HALF = "1B/100B half depth"
STRATA = [(0.0, 1.0), (1.0, 3.0), (3.0, 6.0), (6.0, float("inf"))]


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


def threshold(interval):
    lo, hi = interval
    if lo > 0:
        return lo
    if hi < 0:
        return -hi
    return 0.0


def stratum(value):
    a = abs(value)
    for lo, hi in STRATA:
        if lo <= a < hi:
            return f"[{lo:g}, {hi:g})"
    raise ValueError(value)


def margin_for(rule, task, margins):
    if rule == "B=3":
        return 3.0
    if rule == "B_t":
        return margins[task]["task_margin"]
    if rule == "B_unknown":
        return margins[task]["unknown"]
    raise ValueError(rule)


def main():
    heldout_path = os.path.join(IN_DIR, "HELDOUT.json")
    report_path = os.path.join(IN_DIR, "REPORT.json")
    held = json.load(open(heldout_path))
    report = json.load(open(report_path))
    margins = report["margins"]
    sets = held["test_sets"]
    os.makedirs(OUT_DIR, exist_ok=True)
    result = {
        "analysis": "hubble_comparison_exploratory_v01",
        "status": "exploratory, defined after the frozen analysis was known",
        "inputs": {"HELDOUT.json": sha256(heldout_path), "REPORT.json": sha256(report_path)},
        "script_sha256": sha256(os.path.abspath(__file__)) if "__file__" in globals() else None,
    }
    spill = {(c["model"], c["task"]): c["spillover"] for c in held["c1"]["cells"]}

    # E1
    e1 = []
    for c in sets["P1"]["comparisons"]:
        if c["task"] != "popqa_hubble" or c["B"] != HALF:
            continue
        row = {"A": c["A"], "B": c["B"], "clean_gap": c["clean_gap"]["estimate"],
               "clean_gap_interval": c["clean_gap"]["interval"], "gap_after_deletion": c["gap"]["estimate"],
               "gap_interval": c["gap"]["interval"], "spillover_difference": c["bias"]["estimate"],
               "spillover_difference_interval": c["bias"]["interval"], "category": c["category"],
               "spillover_A": spill[(c["A"], "popqa_hubble")]["estimate"]}
        row["spillover_B"] = row["spillover_A"] - row["spillover_difference"]
        for rule in ("B=3", "B_unknown"):
            d = declare(c["gap"]["interval"], margin_for(rule, c["task"], margins))
            row[f"declared_{rule}"] = d
            row[f"opposite_{rule}"] = bool(d != 0 and sign(c["clean_gap"]["estimate"]) not in (0, d))
        e1.append(row)
    result["E1_popqa_half_depth"] = e1

    # E2
    e2 = {}
    for set_name, rule_u in (("P1", "B_unknown"), ("P3", "B_unknown")):
        comps = sets[set_name]["comparisons"]
        unknown_ids = [i for i, c in enumerate(comps)
                       if declare(c["gap"]["interval"], margin_for(rule_u, c["task"], margins)) != 0]
        k = len(unknown_ids)
        order = sorted(range(len(comps)), key=lambda i: -threshold(comps[i]["gap"]["interval"]))
        t_sorted = [threshold(comps[i]["gap"]["interval"]) for i in order]
        lo_b, hi_b = t_sorted[k], t_sorted[k - 1]
        fixed_ids = order[:k] if hi_b > lo_b else []
        def opposite_list(ids, rule_margin):
            out = []
            for i in ids:
                c = comps[i]
                d = declare(c["gap"]["interval"], rule_margin(c))
                if d != 0 and sign(c["clean_gap"]["estimate"]) not in (0, d):
                    out.append({"task": c["task"], "A": c["A"], "B": c["B"], "gap": c["gap"]["estimate"],
                                "clean_gap": c["clean_gap"]["estimate"]})
            return out
        mid = (lo_b + hi_b) / 2 if hi_b > lo_b else None
        fixed_opp = opposite_list(fixed_ids, lambda c: mid) if mid is not None else None
        unknown_opp = opposite_list(unknown_ids, lambda c: margin_for(rule_u, c["task"], margins))
        e2[set_name] = {
            "declared_by_B_unknown": k,
            "fixed_margin_interval_with_same_count": [lo_b, hi_b] if hi_b > lo_b else None,
            "fixed_margin_opposite": len(fixed_opp) if fixed_opp is not None else None,
            "fixed_margin_opposite_list": fixed_opp,
            "B_unknown_opposite": len(unknown_opp),
            "overlap_of_declared_sets": len(set(fixed_ids) & set(unknown_ids)),
            "fixed_declared_by_task": dict(collections.Counter(comps[i]["task"] for i in fixed_ids)),
            "B_unknown_declared_by_task": dict(collections.Counter(comps[i]["task"] for i in unknown_ids)),
            "registered_curve": sets[set_name]["curve"],
        }
        with open(os.path.join(OUT_DIR, f"E2_{set_name}_registered_curve.csv"), "w", newline="") as fh:
            curve = sets[set_name]["curve"]
            keys = list(curve[0].keys())
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            for r in curve:
                w.writerow(r)
    result["E2_equal_declarations"] = e2

    # E3
    rules = {"P1": ("B=3", "B_unknown"), "P3": ("B_t", "B_unknown")}
    gaps = {}
    strata_rows = []
    correct_unknown = []
    for set_name, rule_names in rules.items():
        comps = sets[set_name]["comparisons"]
        agg = collections.defaultdict(lambda: collections.Counter())
        uniq = collections.defaultdict(set)
        for c in comps:
            key = (c["task"], c["B"])
            cg = c["clean_gap"]["estimate"]
            gaps.setdefault(key, {"task": c["task"], "config": c["B"], "clean_gap": cg,
                                  "clean_gap_interval": c["clean_gap"]["interval"], "clean_clear": c["clean_clear"]})
            s = stratum(cg)
            for label in (s, "|clean gap| < 3" if abs(cg) < 3 else None):
                if label is None:
                    continue
                agg[label]["comparisons"] += 1
                uniq[label].add(key)
                agg[label]["clean_clear"] += int(bool(c["clean_clear"]))
                for rule in rule_names:
                    d = declare(c["gap"]["interval"], margin_for(rule, c["task"], margins))
                    if d == 0:
                        continue
                    agg[label][f"{rule}:declared"] += 1
                    if sign(cg) == d:
                        agg[label][f"{rule}:same_direction"] += 1
                        if c["clean_clear"]:
                            agg[label][f"{rule}:recovered"] += 1
                    elif sign(cg) == -d:
                        agg[label][f"{rule}:opposite"] += 1
            d_u = declare(c["gap"]["interval"], margin_for("B_unknown", c["task"], margins))
            if d_u != 0 and sign(cg) == d_u:
                correct_unknown.append((set_name, key, cg, bool(c["clean_clear"])))
            for rule in rule_names:
                d = declare(c["gap"]["interval"], margin_for(rule, c["task"], margins))
                gaps[key][f"{set_name}:{rule}:declared"] = gaps[key].get(f"{set_name}:{rule}:declared", 0) + int(d != 0)
        for label in sorted(agg):
            row = {"set": set_name, "stratum": label, "unique_clean_gaps": len(uniq[label])}
            row.update(agg[label])
            for rule in rule_names:
                cc = agg[label]["clean_clear"]
                row[f"{rule}:recovered_share"] = (agg[label][f"{rule}:recovered"] / cc) if cc else None
            strata_rows.append(row)
    for set_name, rule_names in (("P2", ("B=3", "B_unknown")), ("P4", ("B_t", "B_unknown"))):
        comps = sets[set_name]["comparisons"]
        row = {"set": set_name, "stratum": "zero by construction", "comparisons": len(comps)}
        for rule in rule_names:
            row[f"{rule}:declared"] = sum(declare(c["gap"]["interval"], margin_for(rule, c["task"], margins)) != 0
                                          for c in comps)
        strata_rows.append(row)
    uniq_correct = sorted({k for _, k, _, _ in correct_unknown})
    result["E3_strata"] = strata_rows
    result["E3_B_unknown_same_direction"] = {
        "declarations": len(correct_unknown),
        "unique_clean_gaps": len(uniq_correct),
        "unique_clean_gaps_by_stratum": dict(collections.Counter(stratum(gaps[k]["clean_gap"]) for k in uniq_correct)),
        "declarations_with_clean_order_clear": sum(1 for x in correct_unknown if x[3]),
        "smallest_abs_clean_gap": min(abs(gaps[k]["clean_gap"]) for k in uniq_correct) if uniq_correct else None,
        "unique_clean_gaps_list": [{"task": k[0], "config": k[1], "clean_gap": gaps[k]["clean_gap"]} for k in uniq_correct],
    }
    result["E3_unique_clean_gaps"] = sorted(gaps.values(), key=lambda g: (g["task"], g["config"]))

    with open(os.path.join(OUT_DIR, "E1_popqa_half_depth.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(e1[0].keys()))
        w.writeheader()
        for r in e1:
            w.writerow(r)
    keys = sorted({k for r in strata_rows for k in r}, key=lambda x: (x not in ("set", "stratum"), x))
    with open(os.path.join(OUT_DIR, "E3_strata.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in strata_rows:
            w.writerow(r)
    gkeys = sorted({k for g in gaps.values() for k in g}, key=lambda x: (x not in ("task", "config", "clean_gap"), x))
    with open(os.path.join(OUT_DIR, "E3_unique_clean_gaps.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=gkeys)
        w.writeheader()
        for g in result["E3_unique_clean_gaps"]:
            w.writerow(g)
    with open(os.path.join(OUT_DIR, "EXPLORATORY_RESULT.json"), "x") as fh:
        json.dump(result, fh, indent=1, ensure_ascii=False)
    return result


if __name__ == "__main__":
    main()
