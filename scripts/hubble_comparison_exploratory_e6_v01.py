# Public copy (2026-12-23); the original, SHA-256 6505ef68d4036023c769d3f2983b63f9e8884bd929de20fba2fc9d7cea4c412c, is not part of this release.
# The default of the environment variable PEA_ROOT, a folder of the analysis machine, is replaced by a placeholder; nothing else is changed.
"""Exploratory analysis E6 of the Hubble model comparison, from the stored item scores.

Defined on 2026-12-20, after the results of the prospective test were known.
Design: paper/HUBBLE_COMPARISON_EXPLORATORY_E6_DESIGN_v01_zh.md.

For every P1 comparison (a timing model against the perturbed model of another configuration, six
tasks), E6 forms four gaps with the registered resampling scheme: the two perturbed models on the full
benchmark (before deletion) and on the retained items (after deletion), and their clean models on the
full benchmark and on the retained items. It counts the comparisons whose ranking changes with deletion,
those where both rankings are clear and opposite, and among them, where the clean models agree on both
item sets, how often deletion corrects a wrong ranking and how often it turns a correct one wrong.

Reads the item scores of the registered evaluation and of the comparison evaluation, the mapping files,
HELDOUT.json and E5_RESULT.json, each checked against its SHA-256; writes
evidence/hubble_comparison_v01_exploratory_e6_v01/.
"""
import sys
sys.dont_write_bytecode = True
import csv
import gzip
import hashlib
import io
import json
import os
import tarfile

import numpy as np

ROOT = os.environ.get("PEA_ROOT", "PEA_ROOT is not set")
EVAL = "evidence/hubble_comparison_v01_evaluation"
OUT_DIR = os.path.join(ROOT, "evidence", "hubble_comparison_v01_exploratory_e6_v01")
PINS = {
    "HELDOUT": (f"{EVAL}/analysis/HELDOUT.json", "2255a3d8735b399d03dd4848585f20869c077b0f4aec5110860de41fb3773a88"),
    "E5": ("evidence/hubble_comparison_v01_exploratory_e5_v01/E5_RESULT.json",
           "d28c5a1e9f829679290f665b2634ae9e465a4af46b66169dd1f3c2d2d1ca6e57"),
    "ARCHIVE": (f"{EVAL}/batch2_hubble_comparison_evaluate_20261219T075957_685253Z_f196/"
                "hubble_comparison_v01_results.tar.xz.part00",
                "ac734c139d35f253c156ae210c52ee76f7a6cc623fa0732cd4668da17d91b819"),
    "REGISTERED_SCORES": ("evidence/hubble_eval_v02_evaluation/archive/evaluation/analysis/SCORES.csv.gz",
                          "a2eb448d1c996be7b66ace053a28be7950c6e57b63c1a8c0b2eb6593e0b67e8d"),
    "MAPPING_MANIFEST": ("data/hubble_eval_v01/mapping/MAPPING_MANIFEST.json",
                         "d56e07ecc7670996b290694a9c76c706348d0783d6184097c25048ab20e95788"),
}
MAPPING_DIR = "data/hubble_eval_v01/mapping"
ROWS = ("popqa_hubble", "mmlu_hubble", "hellaswag_hubble", "piqa_hubble", "winogrande_hubble_infill",
        "winogrande_hubble_mcq")
METRIC = {"popqa_hubble": "exact_match", "mmlu_hubble": "acc", "hellaswag_hubble": "acc", "piqa_hubble": "acc",
          "winogrande_hubble_infill": "acc", "winogrande_hubble_mcq": "acc"}
PAIRS = ("winogrande_hubble_infill", "winogrande_hubble_mcq")
LEVELS = (0, 1, 4, 16, 64, 256)
COUNTS = {0: 4000, 1: 1429, 4: 1429, 16: 714, 64: 286, 256: 143}
N_ALL = sum(COUNTS.values())
CONFIGURATIONS = {"1B/500B": ("1b500b_p", "1b500b_s"), "8B/100B": ("8b100b_p", "8b100b_s"),
                  "8B/500B": ("8b500b_p", "8b500b_s"), "1B/100B half depth": ("half_p", "half_s"),
                  "1B/100B double depth": ("double_p", "double_s")}
TIMING = ("ir_0_25", "ir_25_50", "ir_50_75", "ir_75_100", "ir_0_50", "ir_50_100")
CLEAN = "S"
NOT_PASSED = ("8b100b_s", "ir_0_25", "ir_25_50")
ARCHIVED = ("1b500b_p", "1b500b_s", "half_p", "half_s", "double_p", "double_s", "k5") + TIMING + (
    "8b100b_p", "8b100b_s", "8b500b_p", "8b500b_s")
SEED, DRAWS, TOL = 20261219, 10000, 1e-9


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


def scores_from(data, roles):
    text = gzip.decompress(data).decode("utf-8")
    out = {}
    for r in csv.DictReader(io.StringIO(text)):
        if r["role"] in roles and r["task"] in ROWS:
            d = out.setdefault((r["role"], r["task"]), {"doc_id": [], "v": []})
            d["doc_id"].append(int(r["doc_id"]))
            d["v"].append(float(r[METRIC[r["task"]]]))
    for k, d in out.items():
        if d["doc_id"] != list(range(len(d["doc_id"]))):
            raise SystemExit(f"scores of {k} are not in doc_id order")
    return {k: np.asarray(d["v"]) * 100.0 for k, d in out.items()}


def all_scores():
    scores = scores_from(open(pinned("REGISTERED_SCORES"), "rb").read(), ("P", "S"))
    with tarfile.open(pinned("ARCHIVE"), "r:xz") as tar:
        for role in ARCHIVED:
            name = f"evaluation/analysis/SCORES_{role}.csv.gz"
            data = tar.extractfile(name).read()
            if hashlib.sha256(data).hexdigest() != json.loads(tar.extractfile(name + ".sources.json").read())["scores_sha256"]:
                raise SystemExit(f"{name} differs from its export record")
            scores.update(scores_from(data, (role,)))
    return scores


def units_by_level(task):
    """{level: doc_ids of the units of that level}, units in the order of the frozen analysis."""
    manifest = json.load(open(pinned("MAPPING_MANIFEST")))
    name = f"MAPPING_{task}.csv"
    p = os.path.join(ROOT, MAPPING_DIR, name)
    if sha256(p) != manifest["files"][name]:
        raise SystemExit(f"{name} differs from the mapping manifest")
    rows = list(csv.DictReader(open(p, newline="", encoding="utf-8")))
    if task in PAIRS:
        rows = [r for r in rows if r["member"] == "first"]
        if [int(r["unit"]) for r in rows] != list(range(len(rows))):
            raise SystemExit(f"{name}: units out of order")
        docs, level = np.array([int(r["doc_id"]) for r in rows]), np.array([int(r["pair_level"]) for r in rows])
    else:
        docs, level = np.arange(len(rows)), np.array([int(r["own_level"]) for r in rows])
    out = {d: docs[np.flatnonzero(level == d)] for d in LEVELS}
    if {d: len(v) for d, v in out.items()} != COUNTS:
        raise SystemExit(f"{name}: level sizes differ from the design")
    return out


def level_sums(scores):
    """{(role, task, level): (draws of the level sum, level sum)}, drawn with one generator in the order of the
    registered scheme (scripts/hubble_eval_analysis_v02.py, Family.resample)."""
    rng = np.random.default_rng(SEED)
    out = {}
    for task in ROWS:                                    # the family order of the registered analysis
        units = units_by_level(task)
        roles = [r for r in ("P", "S") + ARCHIVED if (r, task) in scores]
        for d in LEVELS:
            n = COUNTS[d]
            idx = rng.integers(0, n, size=(DRAWS, n))   # one call per level, always consumed
            mat = np.stack([scores[(r, task)][units[d]] for r in roles], axis=1)
            counts = np.zeros((DRAWS, n))
            for start in range(0, DRAWS, 1000):
                block = idx[start:start + 1000]
                off = block + (np.arange(block.shape[0])[:, None] * n)
                counts[start:start + 1000] = np.bincount(off.ravel(), minlength=block.shape[0] * n).reshape(
                    block.shape[0], n)
            sums = counts @ mat
            for j, r in enumerate(roles):
                out[(r, task, d)] = (sums[:, j], float(mat[:, j].sum()))
            del idx, counts
    return out


def lin_mean(role, task, levels):
    """Terms of a mean over the units of some levels, as lin_mean of the registered analysis."""
    total = sum(COUNTS[d] for d in levels)
    return [((role, task, d), 1.0 / total) for d in levels]


def lin_diff(a, b):
    terms = dict(a)
    for k, c in b:
        terms[k] = terms.get(k, 0.0) - c
    return list(terms.items())


def record(L, terms):
    """Estimate and percentile interval of a linear quantity, summed term by term as in the registered Lin."""
    est = float(sum(c * L[k][1] for k, c in terms))
    draws = sum(c * L[k][0] for k, c in terms)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"estimate": est, "interval": [float(lo), float(hi)]}


def clear(rec):
    return rec["interval"][0] > 0 or rec["interval"][1] < 0


def sign(x):
    return (x > 0) - (x < 0)


def comparisons(L, exclude=()):
    rows = []
    for task in ROWS:
        for a in TIMING:
            if a in exclude:
                continue
            for b, (eb, cb) in CONFIGURATIONS.items():
                if eb in exclude or cb in exclude:
                    continue
                full, ret = LEVELS, (0,)
                rec = {"task": task, "A": a, "B": b}
                rec["before"] = record(L, lin_diff(lin_mean(a, task, full), lin_mean(eb, task, full)))
                rec["after"] = record(L, lin_diff(lin_mean(a, task, ret), lin_mean(eb, task, ret)))
                rec["clean_full"] = record(L, lin_diff(lin_mean(CLEAN, task, full), lin_mean(cb, task, full)))
                rec["clean_retained"] = record(L, lin_diff(lin_mean(CLEAN, task, ret), lin_mean(cb, task, ret)))
                g0, g1 = rec["before"]["estimate"], rec["after"]["estimate"]
                c0, c1 = rec["clean_full"], rec["clean_retained"]
                rec["changed"] = g0 * g1 < 0
                rec["clear_reversal"] = rec["changed"] and clear(rec["before"]) and clear(rec["after"])
                agree = clear(c0) and clear(c1) and c0["estimate"] * c1["estimate"] > 0
                rec["clean_agree"] = agree
                cs = sign(c1["estimate"])
                rec["deletion_corrects"] = rec["clear_reversal"] and agree and sign(g1) == cs
                rec["deletion_breaks"] = rec["clear_reversal"] and agree and sign(g0) == cs
                rows.append(rec)
    return rows


def summary(rows):
    rev = [r for r in rows if r["clear_reversal"]]
    by_task = {t: sum(r["task"] == t for r in rev) for t in ROWS}
    return {"comparisons": len(rows), "ranking_changed": sum(r["changed"] for r in rows),
            "clear_reversals": len(rev), "clean_agree_among_clear_reversals": sum(r["clean_agree"] for r in rev),
            "deletion_corrects": sum(r["deletion_corrects"] for r in rows),
            "deletion_breaks": sum(r["deletion_breaks"] for r in rows), "clear_reversals_by_task": by_task}


def checks(rows, held_p1):
    frozen = {(c["task"], c["A"], c["B"]): c for c in held_p1}
    worst, n = 0.0, 0
    for r in rows:
        f = frozen[(r["task"], r["A"], r["B"])]
        for mine, theirs in (("after", "gap"), ("clean_retained", "clean_gap")):
            for x, y in [(r[mine]["estimate"], f[theirs]["estimate"])] + list(zip(r[mine]["interval"], f[theirs]["interval"])):
                worst, n = max(worst, abs(x - y)), n + 1
    if set(frozen) != {(r["task"], r["A"], r["B"]) for r in rows}:
        raise SystemExit("the comparisons differ from the frozen P1 set")
    return worst, n


def main():
    held = json.load(open(pinned("HELDOUT")))
    e5 = json.load(open(pinned("E5")))
    L = level_sums(all_scores())
    result = {
        "analysis": "hubble_comparison_exploratory_e6_v01",
        "status": "exploratory and descriptive, defined on 2026-12-20 after the results of the prospective test were known",
        "inputs": {k: PINS[k][1] for k in PINS},
        "script_sha256": sha256(os.path.abspath(__file__)),
        "definition": ("P1 comparisons; before: perturbed models on the full benchmark (all levels); after: perturbed "
                       "models on the retained items; clean_full and clean_retained: their clean models on the two item "
                       "sets; registered resampling (seed 20261219, 10,000 draws, within levels), percentile 95% "
                       "intervals; clear: interval excludes 0; ranking changed: before and after have opposite signs; "
                       "clear reversal: both clear and opposite; clean agree: both clean gaps clear with one sign; "
                       "deletion corrects or breaks: clear reversal with clean agreement where after or before has "
                       "the clean sign"),
        "numpy_version": np.__version__,
    }
    worst, n = 0.0, 0
    # I of every timing model against S on the full benchmark, against HELDOUT
    for m in TIMING:
        for task in ROWS:
            mine = record(L, lin_diff(lin_mean(m, task, LEVELS), lin_mean(CLEAN, task, LEVELS)))
            f = held["models"][m][task]["I"]
            for x, y in [(mine["estimate"], f["estimate"])] + list(zip(mine["interval"], f["interval"])):
                worst, n = max(worst, abs(x - y)), n + 1
    os.makedirs(OUT_DIR, exist_ok=True)
    sets = {"all_models": ((), held["test_sets"]["P1"]["comparisons"]),
            "without_models_not_passed": (NOT_PASSED, held["without_models_not_passed"]["test_sets"]["P1"]["comparisons"])}
    for name, (exclude, held_p1) in sets.items():
        rows = comparisons(L, exclude)
        w, k = checks(rows, held_p1)
        worst, n = max(worst, w), n + k
        result[name] = summary(rows)
        result[name]["deletion_corrects_list"] = [(r["task"], r["A"], r["B"]) for r in rows if r["deletion_corrects"]]
        result[name]["deletion_breaks_list"] = [(r["task"], r["A"], r["B"]) for r in rows if r["deletion_breaks"]]
        with open(os.path.join(OUT_DIR, f"E6_P1_{name}.csv"), "x", newline="") as fh:
            fields = ["task", "A", "B"] + [f"{q}_{p}" for q in ("before", "after", "clean_full", "clean_retained")
                                           for p in ("estimate", "lo", "hi")] + [
                "changed", "clear_reversal", "clean_agree", "deletion_corrects", "deletion_breaks"]
            wr = csv.DictWriter(fh, fieldnames=fields)
            wr.writeheader()
            for r in rows:
                out = {"task": r["task"], "A": r["A"], "B": r["B"]}
                for q in ("before", "after", "clean_full", "clean_retained"):
                    out[f"{q}_estimate"], (out[f"{q}_lo"], out[f"{q}_hi"]) = r[q]["estimate"], r[q]["interval"]
                for f in ("changed", "clear_reversal", "clean_agree", "deletion_corrects", "deletion_breaks"):
                    out[f] = r[f]
                wr.writerow(out)
        if name == "all_models":
            ex = [r for r in rows if r["task"] == "piqa_hubble" and r["A"] == "ir_0_50" and r["B"] == "1B/100B double depth"][0]
            result["example_piqa_H1_double_depth"] = {q: ex[q] for q in ("clean_full", "clean_retained", "before", "after")}
    opp = e5["all_models"]["opposite_with_abs_gap_3_or_more"]
    result["e5_opposite_3_or_more_by_task"] = {t: sum(o["task"] == t for o in opp) for t in ROWS}
    result["e5_opposite_3_or_more_distinct_clean_gaps"] = len({(o["task"], round(o["clean_gap"], 9)) for o in opp})
    a = result["all_models"]
    result["checks"] = {
        "retained_gaps_and_I_equal_frozen": worst <= TOL, "numbers_compared": n, "largest_difference": worst,
        "corrects_plus_breaks_equal_clean_agree": all(
            result[s]["deletion_corrects"] + result[s]["deletion_breaks"] == result[s]["clean_agree_among_clear_reversals"]
            for s in sets),
        "p1_size": a["comparisons"] == 180,
    }
    with open(os.path.join(OUT_DIR, "E6_RESULT.json"), "x") as fh:
        json.dump(result, fh, indent=1, ensure_ascii=False)
    if not all(v for k, v in result["checks"].items() if isinstance(v, bool)):
        raise SystemExit(f"a check failed: {result['checks']}")
    return result


if __name__ == "__main__":
    out = main()
    for name in ("all_models", "without_models_not_passed"):
        print(name, {k: v for k, v in out[name].items() if not k.endswith("_list")})
    print("example", json.dumps(out["example_piqa_H1_double_depth"]))
    print("e5 by task", out["e5_opposite_3_or_more_by_task"], "distinct clean gaps", out["e5_opposite_3_or_more_distinct_clean_gaps"])
    print("checks", out["checks"])
