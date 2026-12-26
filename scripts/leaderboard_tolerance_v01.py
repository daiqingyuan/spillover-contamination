# Public copy (2026-12-23); the original, SHA-256 3ff46e14c9f3486175894b5c2979a52cea8d12e1a7894ae8f4bf34ef640017e9, is not part of this release.
# The default of the environment variable PEA_ROOT, a folder of the analysis machine, is replaced by a placeholder; nothing else is changed.
"""Tolerance of comparisons on public leaderboards: the 47 public models of the anchor-dif release of ConStat
model outputs, on ARC, GSM8K, HellaSwag and MMLU.

Design: protocol/LEADERBOARD_TOLERANCE_DESIGN_v01_zh.md, frozen with this script by
protocol/leaderboard_tolerance_freeze_record_v01.json before the correctness matrices were opened.

For each benchmark the models are ranked by their accuracy on the original items. For every pair, a paired
bootstrap over items gives the 95% percentile interval of the gap and its tolerance B_crit = max(0, l, -u),
the bias in favour of the leading model that would erase the evidence for its lead. The script counts how
many adjacent and how many of all leads survive a bias of b points, separates the leads that are already
undecided at b = 0, compares the leaderboard on the original items with the one on the paraphrased items,
and counts the models that cannot be told apart from the top model at bias b.

Reads data/anchor_dif_v01/ (checked against its MANIFEST.json) and the frozen design; writes
evidence/leaderboard_tolerance_v01/.
"""
import sys
sys.dont_write_bytecode = True
import csv
import datetime
import hashlib
import json
import os

import numpy as np

ROOT = os.environ.get("PEA_ROOT", "PEA_ROOT is not set")
DATA = "data/anchor_dif_v01"
DESIGN = "protocol/LEADERBOARD_TOLERANCE_DESIGN_v01_zh.md"
FREEZE = "protocol/leaderboard_tolerance_freeze_record_v01.json"
OUT_DIR = os.path.join(ROOT, "evidence", "leaderboard_tolerance_v01")
BENCHES = ("arc", "gsm8k", "hellaswag", "mmlu")
METRIC = {"arc": "acc_norm", "gsm8k": "exact_match", "hellaswag": "acc_norm", "mmlu": "acc"}
BIASES = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0)
SEED, DRAWS, TIE = 20261220, 10000, 1e-9


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_inputs():
    freeze = json.load(open(os.path.join(ROOT, FREEZE), encoding="utf-8"))
    if sha256(os.path.join(ROOT, DESIGN)) != freeze["design_sha256"]:
        raise SystemExit("the design differs from its frozen SHA-256")
    if sha256(os.path.abspath(__file__)) != freeze["script_sha256"]:
        raise SystemExit("this script differs from its frozen SHA-256")
    manifest_path = os.path.join(ROOT, DATA, "MANIFEST.json")
    if sha256(manifest_path) != freeze["data_manifest_sha256"]:
        raise SystemExit("MANIFEST.json differs from its frozen SHA-256")
    manifest = json.load(open(manifest_path, encoding="utf-8"))
    for name, rec in manifest["files"].items():
        if sha256(os.path.join(ROOT, DATA, name)) != rec["sha256"]:
            raise SystemExit(f"{name} differs from its SHA-256 in MANIFEST.json")
    return freeze, manifest


def real_models():
    with open(os.path.join(ROOT, DATA, "models_meta.csv"), encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    models = sorted(r["model"] for r in rows if r["group"] == "real")
    if len(models) != 47:
        raise SystemExit(f"expected 47 real models, found {len(models)}")
    return models


def matrix(bench, version, models):
    """Rows of the models in the given order, columns in file order; 1, 0 or NaN (no response)."""
    with open(os.path.join(ROOT, DATA, f"{bench}_{version}.csv"), encoding="utf-8", newline="") as fh:
        rd = csv.reader(fh)
        header = next(rd)
        rows = {r[0]: r[1:] for r in rd}
    missing = [m for m in models if m not in rows]
    if missing:
        raise SystemExit(f"{bench}_{version}: models missing: {missing[:3]}")
    conv = {"1": 1.0, "0": 0.0, "": np.nan, "1.0": 1.0, "0.0": 0.0, "nan": np.nan, "NaN": np.nan}
    X = np.array([[conv[v.strip()] for v in rows[m]] for m in models], dtype=float)
    return header[1:], X


def ranks_average(x):
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), dtype=float)
    xs = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    rx, ry = ranks_average(np.asarray(x)), ranks_average(np.asarray(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def kendall_tau_b(x, y):
    n, conc, disc, tx, ty = len(x), 0, 0, 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = np.sign(x[i] - x[j]), np.sign(y[i] - y[j])
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif dx == dy:
                conc += 1
            else:
                disc += 1
    return float((conc - disc) / np.sqrt((conc + disc + tx) * (conc + disc + ty)))


def boot_means(X, rng):
    """Means (in points) of every model over DRAWS resamples of the items; X is models x items, no NaN."""
    n = X.shape[1]
    idx = rng.integers(0, n, size=(DRAWS, n))
    W = np.zeros((DRAWS, n), dtype=np.float64)
    rows = np.repeat(np.arange(DRAWS), n)
    np.add.at(W, (rows, idx.ravel()), 1.0)
    return 100.0 * (W @ X.T) / n


def tolerance(lo, hi):
    return max(0.0, lo, -hi)


def analyse(names, X, rng, models):
    """Leaderboard, adjacent and all pairs, with intervals and tolerances."""
    score = 100.0 * X.mean(axis=1)
    order = sorted(range(len(models)), key=lambda i: (-score[i], models[i]))
    B = boot_means(X, rng)
    pairs = []
    for a in range(len(order)):
        for b in range(a + 1, len(order)):
            i, j = order[a], order[b]
            d = B[:, i] - B[:, j]
            lo, hi = (float(v) for v in np.percentile(d, [2.5, 97.5]))
            gap = float(score[i] - score[j])
            pairs.append({"rank_leader": a + 1, "rank_follower": b + 1, "leader": models[i], "follower": models[j],
                          "gap": gap, "lo": lo, "hi": hi, "B_crit": tolerance(lo, hi)})
    adjacent = [p for p in pairs if p["rank_follower"] == p["rank_leader"] + 1]
    return score, order, adjacent, pairs


def survival(items, biases=BIASES):
    out = {}
    for b in biases:
        survive = sum(p["B_crit"] > b + TIE for p in items)
        undecided0 = sum(p["B_crit"] <= TIE for p in items)
        out[f"{b:g}"] = {"survive": survive, "share": survive / len(items), "undecided_at_0": undecided0,
                         "lost_between_0_and_b": len(items) - survive - undecided0}
    return out


def quartiles(v):
    q = np.percentile(np.asarray(v, dtype=float), [25, 50, 75])
    return {"q25": float(q[0]), "median": float(q[1]), "q75": float(q[2])}


def main():
    freeze, manifest = check_inputs()
    if os.path.exists(OUT_DIR):
        raise SystemExit(f"{OUT_DIR} exists")
    models = real_models()
    rng = np.random.default_rng(SEED)
    result = {
        "analysis": "leaderboard_tolerance_v01",
        "written_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "script_sha256": sha256(os.path.abspath(__file__)),
        "design": {"path": DESIGN, "sha256": freeze["design_sha256"]},
        "freeze_record": FREEZE,
        "data": {"path": DATA, "source": manifest["source"], "commit": manifest["commit"],
                 "manifest_sha256": freeze["data_manifest_sha256"]},
        "numpy_version": np.__version__, "seed": SEED, "draws": DRAWS, "biases": list(BIASES),
        "models": len(models), "benchmarks": {}, "secondary_empty_as_wrong": {},
    }
    os.makedirs(OUT_DIR)
    checks = {"gaps_equal_score_differences": True, "adjacent_gaps_nonnegative": True,
              "adjacent_equal_all_pairs_rows": True}
    data = {}
    for bench in BENCHES:
        items, N = matrix(bench, "normal", models)
        items_r, R = matrix(bench, "rephrase", models)
        if items_r != items:
            raise SystemExit(f"{bench}: the rephrase items differ from the normal items")
        data[bench] = (items, N, R)
    adjacent_all, pairs_all = [], []
    for bench in BENCHES:
        items, N, R = data[bench]
        keep = ~np.isnan(N).any(axis=0)
        X = N[:, keep]
        score, order, adjacent, pairs = analyse(items, X, rng, models)
        for p in pairs:
            i, j = models.index(p["leader"]), models.index(p["follower"])
            checks["gaps_equal_score_differences"] &= bool(abs(p["gap"] - float(score[i] - score[j])) <= 1e-9)
        checks["adjacent_gaps_nonnegative"] &= all(p["gap"] >= 0 for p in adjacent)
        checks["adjacent_equal_all_pairs_rows"] &= adjacent == [p for p in pairs if p["rank_follower"] == p["rank_leader"] + 1]
        # question 3: the leaderboards on the original and on the paraphrased items, on items answered in both
        keep3 = keep & ~np.isnan(R).any(axis=0)
        s_norm = 100.0 * N[:, keep3].mean(axis=1)
        s_reph = 100.0 * R[:, keep3].mean(axis=1)
        reversed_adjacent = []
        for p in adjacent:
            i, j = models.index(p["leader"]), models.index(p["follower"])
            if s_reph[i] < s_reph[j]:
                reversed_adjacent.append({"rank_leader": p["rank_leader"], "leader": p["leader"],
                                          "follower": p["follower"], "B_crit": p["B_crit"],
                                          "rephrase_gap": float(s_reph[i] - s_reph[j])})
        top = models[order[0]]
        top_pairs = [p for p in pairs if p["leader"] == top]
        result["benchmarks"][bench] = {
            "metric": METRIC[bench], "items_in_file": len(items), "items_used": int(keep.sum()),
            "items_dropped_for_missing_responses": int((~keep).sum()), "items_question_3": int(keep3.sum()),
            "top_model": top, "top_score": float(score[order[0]]),
            "scores": {models[i]: float(score[i]) for i in order},
            "adjacent_gap": quartiles([p["gap"] for p in adjacent]),
            "adjacent_B_crit": quartiles([p["B_crit"] for p in adjacent]),
            "adjacent_survival": survival(adjacent), "all_pairs_survival": survival(pairs),
            "spearman_normal_rephrase": spearman(s_norm, s_reph),
            "kendall_tau_b_normal_rephrase": kendall_tau_b(s_norm, s_reph),
            "adjacent_reversed_on_rephrase": len(reversed_adjacent),
            "adjacent_reversed_on_rephrase_list": reversed_adjacent,
            "models_not_separable_from_top": {f"{b:g}": sum(p["B_crit"] <= b + TIE for p in top_pairs) for b in BIASES},
        }
        adjacent_all += [dict(benchmark=bench, **p) for p in adjacent]
        pairs_all += [dict(benchmark=bench, **p) for p in pairs]
        for kind, rows in (("adjacent", adjacent), ("pairs", pairs)):
            with open(os.path.join(OUT_DIR, f"LB_{bench}_{kind}.csv"), "x", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                wr.writeheader()
                wr.writerows(rows)
    result["pooled"] = {"adjacent": len(adjacent_all), "all_pairs": len(pairs_all),
                        "adjacent_gap": quartiles([p["gap"] for p in adjacent_all]),
                        "adjacent_B_crit": quartiles([p["B_crit"] for p in adjacent_all]),
                        "adjacent_survival": survival(adjacent_all), "all_pairs_survival": survival(pairs_all)}
    # secondary analysis: empty cells counted as wrong, all items
    for bench in BENCHES:
        items, N, R = data[bench]
        X = np.nan_to_num(N, nan=0.0)
        score, order, adjacent, pairs = analyse(items, X, rng, models)
        result["secondary_empty_as_wrong"][bench] = {
            "items_used": len(items), "adjacent_B_crit": quartiles([p["B_crit"] for p in adjacent]),
            "adjacent_survival": survival(adjacent), "all_pairs_survival": survival(pairs)}
    result["checks"] = checks
    with open(os.path.join(OUT_DIR, "LEADERBOARD_RESULT.json"), "x") as fh:
        json.dump(result, fh, indent=1, ensure_ascii=False)
    if not all(checks.values()):
        raise SystemExit(f"a check failed: {checks}")
    return result


if __name__ == "__main__":
    out = main()
    for bench, v in out["benchmarks"].items():
        print(bench, "items", v["items_used"], "of", v["items_in_file"], "| q3 items", v["items_question_3"],
              "| top", v["top_model"], round(v["top_score"], 2))
        print("   adjacent gap", {k: round(x, 3) for k, x in v["adjacent_gap"].items()},
              "B_crit", {k: round(x, 3) for k, x in v["adjacent_B_crit"].items()})
        print("   adjacent survive", {b: s["survive"] for b, s in v["adjacent_survival"].items()},
              "| undecided at 0:", v["adjacent_survival"]["0"]["undecided_at_0"])
        print("   all pairs share", {b: round(s["share"], 3) for b, s in v["all_pairs_survival"].items()})
        print("   spearman", round(v["spearman_normal_rephrase"], 4), "kendall", round(v["kendall_tau_b_normal_rephrase"], 4),
              "| adjacent reversed on rephrase", v["adjacent_reversed_on_rephrase"],
              "| not separable from top", v["models_not_separable_from_top"])
    print("pooled", json.dumps(out["pooled"]["adjacent_survival"]))
    print("pooled all pairs", {b: round(s["share"], 3) for b, s in out["pooled"]["all_pairs_survival"].items()})
    print("secondary", {b: v["adjacent_survival"]["1"]["survive"] for b, v in out["secondary_empty_as_wrong"].items()})
    print("checks", out["checks"])
