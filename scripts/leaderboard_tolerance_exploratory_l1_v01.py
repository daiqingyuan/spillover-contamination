# Public copy (2026-12-23); the original, SHA-256 e88636772a83c8d0a0d7b90af6175bd35267e21f7102a085312e09b745bda19e, is not part of this release.
# The default of the environment variable PEA_ROOT, a folder of the analysis machine, is replaced by a placeholder; nothing else is changed.
"""Exploratory analysis L1 of the leaderboard tolerances: ties among neighbouring pairs, and reversals on the
paraphrased items grouped by the tolerance of each lead on the original items, from the frozen outputs.

Defined on 2026-12-20, after the results of the frozen leaderboard analysis were known.
Design: paper/LEADERBOARD_EXPLORATORY_L1_DESIGN_v01_zh.md.

Reads LEADERBOARD_RESULT.json and the eight LB_*.csv files of evidence/leaderboard_tolerance_v01/, each recorded
with its SHA-256; writes evidence/leaderboard_tolerance_v01_exploratory_l1_v01/L1_RESULT.json.
"""
import sys
sys.dont_write_bytecode = True
import csv
import hashlib
import json
import os

ROOT = os.environ.get("PEA_ROOT", "PEA_ROOT is not set")
SRC = "evidence/leaderboard_tolerance_v01"
OUT_DIR = os.path.join(ROOT, "evidence", "leaderboard_tolerance_v01_exploratory_l1_v01")
BENCH = ("arc", "gsm8k", "hellaswag", "mmlu")
TIE = 1e-9
GROUPS = (("B_crit = 0", lambda b: b <= TIE), ("0 < B_crit <= 1", lambda b: TIE < b <= 1 + TIE),
          ("B_crit > 1", lambda b: b > 1 + TIE))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main():
    if os.path.exists(OUT_DIR):
        raise SystemExit(f"{OUT_DIR} exists")
    res_path = os.path.join(ROOT, SRC, "LEADERBOARD_RESULT.json")
    lb = json.load(open(res_path, encoding="utf-8"))
    inputs = {"LEADERBOARD_RESULT.json": sha256(res_path)}
    out = {"analysis": "leaderboard_tolerance_exploratory_l1_v01", "script_sha256": sha256(os.path.abspath(__file__)),
           "definition": ("tie: |gap on original items| <= 1e-9; reversed: listed in adjacent_reversed_on_rephrase_list "
                          "(gap on paraphrased items of leader minus follower below zero); strict reversal: reversed "
                          "with an original gap above 1e-9; tie broken the other way: reversed tie; groups of strict "
                          "leads by B_crit on the original items: <= 1e-9, (0, 1], > 1"),
           "benchmarks": {}}
    pooled = {"neighbours": 0, "ties": 0, "strict_leads": 0, "reported_reversed": 0, "strict_reversals": 0,
              "ties_broken": 0, "all_pairs": 0, "all_pair_ties": 0,
              "groups": {g: {"leads": 0, "reversed": 0} for g, _ in GROUPS}}
    checks = {"ties_plus_leads_equal_46": True, "strict_plus_ties_equal_reported": True}
    for b in BENCH:
        adj_path = os.path.join(ROOT, SRC, f"LB_{b}_adjacent.csv")
        pairs_path = os.path.join(ROOT, SRC, f"LB_{b}_pairs.csv")
        inputs[f"LB_{b}_adjacent.csv"], inputs[f"LB_{b}_pairs.csv"] = sha256(adj_path), sha256(pairs_path)
        adj, pairs = read_csv(adj_path), read_csv(pairs_path)
        rev = {(d["leader"], d["follower"]) for d in lb["benchmarks"][b]["adjacent_reversed_on_rephrase_list"]}
        v = {"neighbours": len(adj), "ties": 0, "strict_leads": 0, "reported_reversed": len(rev), "strict_reversals": 0,
             "ties_broken": 0, "all_pairs": len(pairs), "all_pair_ties": sum(abs(float(p["gap"])) <= TIE for p in pairs),
             "groups": {g: {"leads": 0, "reversed": 0} for g, _ in GROUPS}, "strict_reversals_with_positive_B_crit": []}
        for row in adj:
            gap, bc, r = float(row["gap"]), float(row["B_crit"]), (row["leader"], row["follower"]) in rev
            if abs(gap) <= TIE:
                v["ties"] += 1
                v["ties_broken"] += r
                continue
            v["strict_leads"] += 1
            v["strict_reversals"] += r
            for g, f in GROUPS:
                if f(bc):
                    v["groups"][g]["leads"] += 1
                    v["groups"][g]["reversed"] += r
            if r and bc > TIE:
                v["strict_reversals_with_positive_B_crit"].append([row["leader"], row["follower"], gap, bc])
        checks["ties_plus_leads_equal_46"] &= v["ties"] + v["strict_leads"] == 46
        checks["strict_plus_ties_equal_reported"] &= v["strict_reversals"] + v["ties_broken"] == v["reported_reversed"]
        out["benchmarks"][b] = v
        for k in ("neighbours", "ties", "strict_leads", "reported_reversed", "strict_reversals", "ties_broken",
                  "all_pairs", "all_pair_ties"):
            pooled[k] += v[k]
        for g, _ in GROUPS:
            for k in ("leads", "reversed"):
                pooled["groups"][g][k] += v["groups"][g][k]
    positive = pooled["groups"]["0 < B_crit <= 1"]["leads"] + pooled["groups"]["B_crit > 1"]["leads"]
    checks["positive_B_crit_equals_frozen_survivors_at_0"] = positive == lb["pooled"]["adjacent_survival"]["0"]["survive"]
    for g, _ in GROUPS:
        d = pooled["groups"][g]
        d["share_reversed"] = d["reversed"] / d["leads"] if d["leads"] else None
    out["pooled"], out["inputs"], out["checks"] = pooled, inputs, checks
    os.makedirs(OUT_DIR)
    with open(os.path.join(OUT_DIR, "L1_RESULT.json"), "x") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    if not all(checks.values()):
        raise SystemExit(f"a check failed: {checks}")
    return out


if __name__ == "__main__":
    o = main()
    for b, v in o["benchmarks"].items():
        print(b, {k: v[k] for k in ("ties", "strict_leads", "reported_reversed", "strict_reversals", "ties_broken", "all_pair_ties")},
              {g: (d["leads"], d["reversed"]) for g, d in v["groups"].items()}, v["strict_reversals_with_positive_B_crit"])
    print("pooled", {k: o["pooled"][k] for k in o["pooled"] if k != "groups"}, o["pooled"]["groups"])
    print("checks", o["checks"])
