"""Recompute, from the item scores of the 19 Hubble models, the intervals of the prospective test with SpillCheck.

    python -I reproduce/hubble_intervals.py

The frozen analysis draws its resampling indices from one generator (seed 20261219, 10,000 draws),
task by task and, within a task, duplication level by duplication level. This script consumes the
generator in the same order, sums the scores of the retained items (minimal pairs for WinoGrande) over
the drawn indices with spillcheck.stats.resample_sums, forms every gap, clean gap and bias of the test
sets and C1, and takes their intervals with spillcheck.stats.percentile_interval. It compares every
estimate and interval with HELDOUT.json and the calibration spillovers with CALIBRATION.json, then
recomputes the judgements of the rules from the reproduced intervals. Writes HUBBLE_INTERVALS_CHECK.json and
HUBBLE_INTERVALS_RECOMPUTED.json (every recomputed comparison, C1, the calibration spillovers and the judgement
counts) to reproduce/out/ or SPILLCHECK_OUT, and exits with status 1 if any number differs by more than 1e-9.
"""
from __future__ import annotations

import itertools
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from spillcheck.calibration import load_calibration  # noqa: E402
from spillcheck.evaluate import judge  # noqa: E402
from spillcheck.stats import percentile_interval, resample_sums  # noqa: E402

TOL = 1e-9
ROLES = ("P", "S") + C.ARCHIVED_ROLES


def metrics_of(task):
    return (C.PRIMARY[task],) + (("acc_mutual_info",) if task in C.MUTUAL_INFO_ROWS else ())


def retained_units(task, rows):
    """Positions (in doc_id terms) of the retained units of a task, and the sizes of all duplication levels."""
    if task in ("winogrande_hubble_infill", "winogrande_hubble_mcq"):
        first = [r for r in rows if r["member"] == "first"]
        assert [r["unit"] for r in first] == list(range(len(first)))
        docs = np.array([r["doc_id"] for r in first])
        level = np.array([r["pair_level"] for r in first])
    else:
        docs = np.arange(len(rows))
        level = np.array([r["own_level"] for r in rows])
    sizes = [int((level == d).sum()) for d in C.LEVELS]
    assert dict(zip(C.LEVELS, sizes)) == C.LEVEL_COUNTS, task
    return docs[np.flatnonzero(level == 0)], sizes


def draws_and_estimates(scores, mapping):
    """{(role, task, metric): (draws of the level-0 sum, level-0 sum)} with the generator of the frozen analysis."""
    rng = np.random.default_rng(C.SEED)
    out = {}
    family_task = {C.FAMILY[t]: t for t in C.ROWS}
    for fam in C.FAMILY_ORDER:
        task = family_task[fam]
        docs0, sizes = retained_units(task, mapping[task])
        keys, columns = [], []
        for role in ROLES:
            arrays = scores.get((role, task))
            if not arrays:
                continue
            for metric in metrics_of(task):
                values = arrays[metric]
                if any(v is None for v in values):
                    continue
                keys.append((role, task, metric))
                columns.append(np.asarray(values, dtype=float)[docs0] * 100.0)
        mat = np.stack(columns, axis=1)
        for s, n_s in enumerate(sizes):
            idx = rng.integers(0, n_s, size=(C.DRAWS, n_s))     # consumed for every level, as in the analysis
            if s == 0:
                sums = resample_sums(mat, index=idx)
                for j, k in enumerate(keys):
                    out[k] = (sums[:, j], float(mat[:, j].sum()))
            del idx
    return out


class Lin:
    """A difference of retained means, formed term by term in the order of the frozen analysis."""

    def __init__(self, D, terms):
        self.terms = terms
        self.draws = sum(c * D[k][0] for k, c in terms)
        self.estimate = sum(c * D[k][1] for k, c in terms)

    def record(self):
        return {"estimate": float(self.estimate), "interval": list(percentile_interval(self.draws))}


def mean(role, task, metric):
    return [((role, task, metric), 1.0 / C.LEVEL_COUNTS[0])]


def diff(a, b):
    terms = dict(a)
    for k, c in b:
        terms[k] = terms.get(k, 0.0) - c
    return list(terms.items())


def clear(iv):
    return iv[0] > 0 or iv[1] < 0


def comparisons(D, metric_of, exclude=frozenset()):
    """The comparisons of P1 to P4, the TS sets, C1 and the calibration spillovers for one metric."""
    def has(role, task):
        m = metric_of(task)
        return m is not None and role not in exclude and (role, task, m) in D

    cfgs = {c: pair for c, pair in C.CONFIGURATIONS.items() if not (set(pair) & exclude)}
    others = [c for c in cfgs if c != "1B/100B"]
    out = {"P1": [], "P2": [], "P3": [], "P4": [], "K5_both": [], "K5_sharing": [], "K5_one": [], "K5_against_S": [],
           "C1": [], "spillovers": {}}
    for task in C.ROWS:
        m = metric_of(task)
        if m is None:
            continue
        for c, (e, s) in cfgs.items():
            if has(e, task) and has(s, task):
                out["spillovers"].setdefault(task, {})[c] = Lin(D, diff(mean(e, task, m), mean(s, task, m))).estimate

        def q(model, clean):
            return {"exposed": mean(model, task, m), "clean": mean(clean, task, m),
                    "sigma": diff(mean(model, task, m), mean(clean, task, m))}

        def add(set_name, gap, clean_gap, bias, A, B, zero=False):
            g = Lin(D, gap).record()
            rec = {"task": task, "A": A, "B": B, "gap": g, "zero_by_construction": zero, "bias": Lin(D, bias).record()}
            if zero:
                rec.update(clean_gap={"estimate": 0.0, "interval": [0.0, 0.0]}, clean_clear=False)
            else:
                cg = Lin(D, clean_gap).record()
                rec.update(clean_gap=cg, clean_clear=clear(cg["interval"]))
            out[set_name].append(rec)

        for held, names in ((C.TIMING, ("P1", "P3", "P4")), (("k5",), ("K5_both", "K5_one", "K5_against_S"))):
            for model in held:
                if not (has(model, task) and has(C.CLEAN_REFERENCE, task)):
                    continue
                qm = q(model, C.CLEAN_REFERENCE)
                for b in others:
                    eb, sb = cfgs[b]
                    if not (has(eb, task) and has(sb, task)):
                        continue
                    qb = q(eb, sb)
                    d0 = diff(qm["clean"], qb["clean"])
                    add(names[0], diff(qm["exposed"], qb["exposed"]), d0, diff(qm["sigma"], qb["sigma"]), model, b)
                    add(names[1], diff(qm["exposed"], qb["clean"]), d0, qm["sigma"], model, b)
                add(names[2], qm["sigma"], None, qm["sigma"], model, C.CLEAN_REFERENCE, zero=True)
                if held == C.TIMING:
                    out["C1"].append({"model": model, "task": task, "spillover": Lin(D, qm["sigma"]).record()})
        group = [g for g in ("P",) + C.TIMING if has(g, task)]
        for a, b in itertools.combinations(group, 2):
            gap = diff(mean(a, task, m), mean(b, task, m))
            add("P2", gap, None, gap, a, b, zero=True)
        if has("k5", task):
            for g in ("P",) + C.TIMING:
                if has(g, task):
                    gap = diff(mean("k5", task, m), mean(g, task, m))
                    add("K5_sharing", gap, None, gap, "k5", g, zero=True)
    return out


def compare_numbers(mine, frozen_sets, frozen_c1, prefix, stats):
    keyed = {}
    for name in ("P1", "P2", "P3", "P4", "K5_both", "K5_sharing", "K5_one", "K5_against_S"):
        f = {(it["task"], it["A"], it["B"]): it for it in frozen_sets[name]["comparisons"]}
        got = {(it["task"], it["A"], it["B"]): it for it in mine[name]}
        if set(f) != set(got):
            stats["problems"].append(f"{prefix}/{name}: different comparisons")
            continue
        keyed[name] = [got[(it["task"], it["A"], it["B"])] for it in frozen_sets[name]["comparisons"]]
        for k, it in got.items():
            for part in ("gap", "clean_gap", "bias"):
                a, b = it[part], f[k][part]
                for x, y in [(a["estimate"], b["estimate"])] + list(zip(a["interval"], b["interval"])):
                    d = abs(x - y)
                    stats["max_abs_difference"] = max(stats["max_abs_difference"], d)
                    stats["numbers"] += 1
                    stats["exact"] += int(x == y)
                    if d > TOL:
                        stats["problems"].append(f"{prefix}/{name}/{k}/{part}: {x} vs {y}")
            if it["clean_clear"] != f[k]["clean_clear"]:
                stats["problems"].append(f"{prefix}/{name}/{k}: clean_clear")
    fc = {(c["model"], c["task"]): c["spillover"] for c in frozen_c1["cells"]}
    for c in mine["C1"]:
        y = fc[(c["model"], c["task"])]
        for a, b in [(c["spillover"]["estimate"], y["estimate"])] + list(zip(c["spillover"]["interval"], y["interval"])):
            stats["numbers"] += 1
            stats["exact"] += int(a == b)
            stats["max_abs_difference"] = max(stats["max_abs_difference"], abs(a - b))
            if abs(a - b) > TOL:
                stats["problems"].append(f"{prefix}/C1/{c['model']}/{c['task']}")
    return keyed


def compare_judgements(keyed, frozen_sets, table, b_star, prefix, stats, collect=None):
    margins = {"B=3": lambda it: 3.0, "B=5.9625": lambda it: 5.9625, "B_star": lambda it: b_star,
               "B_unknown": lambda it: table.get(it["task"]).B_unknown, "B_t": lambda it: table.get(it["task"]).B_t}
    for name, items in keyed.items():
        for group in ("rules", "reported"):
            for rule, frozen in frozen_sets[name][group].items():
                j = judge(items, margins[rule])
                if collect is not None:
                    collect.setdefault(prefix, {}).setdefault(name, {}).setdefault(group, {})[rule] = j
                fj = frozen["judgement"] if group == "rules" else frozen
                for field in ("declared", "opposite", "same_sign", "coverage_evaluator", "coverage_of_bias", "recovered"):
                    stats["judgements"] += 1
                    if j[field] != fj[field]:
                        stats["judgement_differences"].append(f"{prefix}/{name}/{rule}/{field}: {j[field]} vs {fj[field]}")


def main():
    held, cal = C.load_json("HELDOUT"), C.load_json("CALIBRATION")
    print("reading item scores and mapping ...", flush=True)
    scores, mapping = C.all_scores(), C.mapping_rows()
    print("drawing the resampling indices of the frozen analysis ...", flush=True)
    D = draws_and_estimates(scores, mapping)
    stats = {"numbers": 0, "exact": 0, "max_abs_difference": 0.0, "problems": [], "judgements": 0,
             "judgement_differences": []}
    primary = comparisons(D, lambda t: C.PRIMARY[t])
    mi = comparisons(D, lambda t: "acc_mutual_info" if t in C.MUTUAL_INFO_ROWS else None)
    not_passed = frozenset(held["models_not_passed"])
    without = comparisons(D, lambda t: C.PRIMARY[t], exclude=not_passed)
    recomputed, judgements = {}, {}
    for name, mine, frozen in (("main", primary, held), ("acc_mutual_info", mi, held["acc_mutual_info"]),
                               ("without", without, held["without_models_not_passed"])):
        keyed = compare_numbers(mine, frozen["test_sets"], frozen["c1"], name, stats)
        recomputed[name] = mine
        table = {"main": load_calibration("hubble-v1"), "without": load_calibration("hubble-v1-env-passed")}.get(name)
        if table is not None:
            b_star = (cal["primary"] if name == "main" else cal["without_models_not_passed"]["primary"])["b_star"]["value"]
            compare_judgements(keyed, frozen["test_sets"], table, b_star, name, stats, judgements)
    for task, spill in primary["spillovers"].items():
        for config, value in spill.items():
            f = cal["primary"]["margins"][task]["spillovers"][config]
            stats["numbers"] += 1
            stats["exact"] += int(value == f)
            stats["max_abs_difference"] = max(stats["max_abs_difference"], abs(value - f))
            if abs(value - f) > TOL:
                stats["problems"].append(f"calibration/{task}/{config}: {value} vs {f}")
    stats["all_match"] = not stats["problems"] and not stats["judgement_differences"]
    stats["inputs"] = {k: C.FILES[k][1] for k in ("HELDOUT", "CALIBRATION", "ARCHIVE", "REGISTERED_SCORES",
                                                  "MAPPING_MANIFEST")}
    C.write_json("HUBBLE_INTERVALS_RECOMPUTED.json", {
        "note": ("Comparisons, C1 and calibration spillovers recomputed from the item scores (seed 20261219, 10,000 "
                 "draws, the order of the frozen analysis), for the main metric, acc_mutual_info and the set without "
                 "the models that fell short of the environment check, with the judgement counts of the rules."),
        "inputs": stats["inputs"], "comparisons": recomputed, "judgements": judgements})
    p = C.write_json("HUBBLE_INTERVALS_CHECK.json", stats)
    print(f"{stats['numbers']} numbers compared, {stats['exact']} identical, largest difference "
          f"{stats['max_abs_difference']:.3g}; {stats['judgements']} judgement counts compared, "
          f"{len(stats['judgement_differences'])} differ; problems: {len(stats['problems'])}  ->  {p}")
    return 0 if stats["all_match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
