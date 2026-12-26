# Public copy (2026-12-23); the original, SHA-256 932a85289c8f8062c1ccd7615757de4deb5246671cfaa3bec1dc2cd1496ec5d3, is not part of this release.
# The default of the environment variable PEA_ROOT, a folder of the analysis machine, is replaced by a placeholder; nothing else is changed.
"""Exploratory analysis E11: Proposition 5 on the calibration panels, by enumeration and in simulation.

A panel is a set of m calibrated spillovers. A pair {i, j} fails when |s_i - s_j| exceeds the margin B_unknown of the
range of the other m - 2 values, that is max(0, max) - min(0, min), or, in the variant without zero, max - min.
Proposition 5(a): at most m - 1 pairs of a panel fail, and all of them contain one index. Proposition 5(b): for
exchangeable spillovers and a range from n configurations, a new pair fails with probability at most 2/(n + 2).

Defined on 2026-12-21, after the results of the prospective test and of E1 to E9 were known; this script, written on
2026-12-22, computes and archives the counts from the frozen records.
Design: paper/HUBBLE_COMPARISON_EXPLORATORY_E11_DESIGN_v01_zh.md.

Parts: (1) the six Hubble tasks, m = 6, with the declarations of the registered leave-two-out analysis; (2) the four
forecasting families, m = 4, in 22 designs of three domains; (3) every multiset of integers from -4 to 4 for m = 4 to
8 and from -3 to 3 for m = 9 and 10; (4) panels with one nonzero value; (5) random panels, 2,000 for each of five
sizes and five distributions; (6) the probability of part (b) for independent spillovers, from 200,000 panels for
each n and distribution. Parts 5 and 6 each start from seed 20261221 and draw in the order of their loops.

Reads CALIBRATION.json, STATION_MODELS.csv and WIKI_MODELS.csv, each checked against its SHA-256; writes
evidence/hubble_comparison_v01_exploratory_e11_v01/.
"""
import sys
sys.dont_write_bytecode = True
import csv
import hashlib
import json
import os
from itertools import combinations, combinations_with_replacement

import numpy as np

ROOT = os.environ.get("PEA_ROOT", "PEA_ROOT is not set")
OUT_DIR = os.path.join(ROOT, "evidence", "hubble_comparison_v01_exploratory_e11_v01")
PINS = {
    "CALIBRATION": ("evidence/hubble_comparison_v01_evaluation/analysis/CALIBRATION.json",
                    "eccd63b69973cd02a6e2ce07acc5d4d46d659a7f7d8d7caf392da450a2bfa987"),
    "STATION_MODELS": ("evidence/model_comparison_v03/STATION_MODELS.csv",
                       "0baa18c4ce78de3e49a5d15e36714a093c4c4e01ff6c03f1973e041b65339b58"),
    "WIKI_MODELS": ("evidence/wiki_model_comparison_v01/WIKI_MODELS.csv",
                    "e0c3225245e5a172f754b8b43443d5f5300d258e734538eed9b346fb59c967eb"),
}
TASKS = {"popqa_hubble": "PopQA", "mmlu_hubble": "MMLU", "hellaswag_hubble": "HellaSwag", "piqa_hubble": "PIQA",
         "winogrande_hubble_infill": "WinoGrande fill-in", "winogrande_hubble_mcq": "WinoGrande MC"}
FAMILIES = {"chronos2": "Chronos-2", "moirai2": "Moirai-2", "timesfm25": "TimesFM 2.5", "tirex": "TiRex"}
DOMAINS = {"ghcn": "temperature stations", "usgs": "stream gauges", "wiki": "page views"}
MAIN = [("Z+Zc", "C"), ("R", "C"), ("Q", "C"), ("L", "C"), ("S", "C"), ("T", "C")]
DESIGNS = {"ghcn": MAIN + [("Z_sd", "C_sd"), ("Q_sd", "C_sd")], "usgs": MAIN + [("Z_sd", "C_sd"), ("Q_sd", "C_sd")],
           "wiki": MAIN}
METRIC = "scaled_mae"
TIE = 1e-9
SEED = 20261221
DISTRIBUTIONS = ("normal", "normal_mean2", "t3", "cauchy", "contaminated")
ENUMERATION = [(4, 4), (5, 4), (6, 4), (7, 4), (8, 4), (9, 3), (10, 3)]   # (m, largest absolute value)
RANDOM_SIZES, RANDOM_PANELS = (4, 6, 10, 20, 40), 2000
SIMULATED_N, SIMULATED_PANELS, CHUNK = (2, 4, 6, 18, 38), 200000, 4000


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


def width(values, zero):
    return max(values + [0.0]) - min(values + [0.0]) if zero else max(values) - min(values)


def failing_pairs(spill, zero=True):
    """Pairs of a panel {name: spillover} beyond the margin of the other values (ties within TIE do not count)."""
    return [(i, j) for i, j in combinations(spill, 2)
            if abs(spill[i] - spill[j]) - width([v for k, v in spill.items() if k not in (i, j)], zero) > TIE]


def shared(pairs):
    """Names contained in every failing pair."""
    return sorted(set.intersection(*(set(p) for p in pairs))) if pairs else []


def panel_record(spill):
    with_zero, without = failing_pairs(spill), failing_pairs(spill, zero=False)
    m = len(spill)
    return with_zero, {"m": m, "pairs": m * (m - 1) // 2, "beyond": len(with_zero), "at_most": m - 1,
                       "beyond_without_zero": len(without), "shared": shared(with_zero),
                       "shared_spillover": [spill[k] for k in shared(with_zero)],
                       "one_index_in_all_failing_pairs": not with_zero or bool(shared(with_zero)),
                       "beyond_pairs": [list(p) for p in with_zero]}


def hubble(cal):
    rows, deviation, declared, against = [], 0.0, 0, 0
    pairs = cal["primary"]["both_exposed"]
    for task, label in TASKS.items():
        spill = {k: float(v) for k, v in cal["primary"]["margins"][task]["spillovers"].items()}
        failing, rec = panel_record(spill)
        found = {frozenset(p) for p in failing}
        n_declared = n_against = 0
        for c in (c for c in pairs if c["task"] == task):
            deviation = max(deviation, abs(c["bias"]["estimate"] - (spill[c["A"]] - spill[c["B"]])))
            if frozenset((c["A"], c["B"])) in found:
                b = width([v for k, v in spill.items() if k not in (c["A"], c["B"])], True)
                lo, hi = c["gap"]["interval"]
                d = lo - b > 0 or hi + b < 0
                n_declared += d
                n_against += d and c["gap"]["estimate"] * c["clean_gap"]["estimate"] < 0
        declared, against = declared + n_declared, against + n_against
        rows.append(dict(panel=label, **rec, all_positive=min(spill.values()) > 0, all_negative=max(spill.values()) < 0,
                         beyond_and_declared=n_declared, declared_against_the_clean_gap=n_against))
    return rows, {"pairs": len(pairs), "beyond": sum(r["beyond"] for r in rows), "beyond_and_declared": declared,
                  "declared_against_the_clean_gap": against, "largest_deviation_of_bias_from_spillover_difference": deviation}


def forecasting(tables):
    rows = []
    for domain, designs in DESIGNS.items():
        for policy, control in designs:
            spill = {FAMILIES[r["family"]]: float(r["spillover"]) for r in tables[domain]
                     if (r["domain"], r["policy"], r["control"], r["metric"]) == (domain, policy, control, METRIC)}
            if len(spill) != 4:
                raise SystemExit(f"{domain} {policy} {control}: {len(spill)} families")
            rows.append(dict(domain=domain, policy=policy, control=control, **panel_record(spill)[1]))
    total = {}
    for domain, label in DOMAINS.items():
        sel = [r for r in rows if r["domain"] == domain]
        total[label] = {k: sum(r[k] for r in sel) for k in ("pairs", "beyond", "at_most", "beyond_without_zero")}
        total[label]["designs"] = len(sel)
        total[label]["designs_with_failing_pairs"] = {f"{r['policy']} against {r['control']}": [r["beyond"], r["shared"]]
                                                      for r in sel if r["beyond"]}
    return rows, total


def fail_matrix(V, zero=True):
    """For panels in rows: whether each pair exceeds the range of the other values."""
    V = np.asarray(V, float)
    m = V.shape[1]
    I, J = np.triu_indices(m, 1)
    order = np.argsort(V, axis=1)
    top, low = order[:, ::-1][:, :3], order[:, :3]     # the three largest and smallest reach beyond any pair

    def first_other(idx):
        free = (idx[:, :, None] != I[None, None, :]) & (idx[:, :, None] != J[None, None, :])
        return np.take_along_axis(np.take_along_axis(V, idx, 1), free.argmax(axis=1), 1)

    hi, lo = first_other(top), first_other(low)
    if zero:
        hi, lo = np.maximum(hi, 0.0), np.minimum(lo, 0.0)
    return np.abs(V[:, I] - V[:, J]) > hi - lo, I, J


def bound_report(V, zero):
    F, I, J = fail_matrix(V, zero)
    m, n = V.shape[1], F.sum(1)
    star = np.zeros(len(V), bool)
    for c in range(m):
        star |= (F & ~((I == c) | (J == c))[None, :]).sum(1) == 0
    return {"panels": len(V), "most_failing": int(n.max()), "panels_beyond_the_bound": int((n > m - 1).sum()),
            "panels_at_the_bound": int((n == m - 1).sum()), "panels_without_a_shared_index": int((~star).sum())}


def draw(rng, name, panels, m):
    if name == "normal":
        return rng.standard_normal((panels, m))
    if name == "normal_mean2":
        return 2 + rng.standard_normal((panels, m))
    if name == "t3":
        return rng.standard_t(3, (panels, m))
    if name == "cauchy":
        return rng.standard_cauchy((panels, m))
    if name == "contaminated":
        return rng.standard_normal((panels, m)) * np.where(rng.random((panels, m)) < 0.05, 10, 1)
    raise ValueError(name)


def simulate():
    rng, out = np.random.default_rng(SEED), []
    for n in SIMULATED_N:
        for name in DISTRIBUTIONS:
            shares = np.concatenate([fail_matrix(draw(rng, name, CHUNK, n + 2))[0].mean(1)
                                     for _ in range(SIMULATED_PANELS // CHUNK)])
            out.append({"n": n, "distribution": name, "panels": len(shares), "probability": float(shares.mean()),
                        "standard_error": float(shares.std(ddof=1) / len(shares) ** 0.5), "bound": 2 / (n + 2)})
    return out


def main():
    cal = json.load(open(pinned("CALIBRATION"), encoding="utf-8"))
    stations = list(csv.DictReader(open(pinned("STATION_MODELS"), encoding="utf-8", newline="")))
    pages = list(csv.DictReader(open(pinned("WIKI_MODELS"), encoding="utf-8", newline="")))
    if os.path.exists(OUT_DIR):
        raise SystemExit(f"{OUT_DIR} exists")
    tasks, total = hubble(cal)
    designs, domains = forecasting({"ghcn": stations, "usgs": stations, "wiki": pages})
    enumeration = []
    for m, k in ENUMERATION:
        V = np.array(list(combinations_with_replacement(range(-k, k + 1), m)), float)
        enumeration += [dict(m=m, values=f"-{k} to {k}", zero_in_range=z, **bound_report(V, z)) for z in (True, False)]
    extreme = {m: int(fail_matrix(np.array([[0.0] * (m - 1) + [1.0]]))[0].sum()) for m in range(4, 11)}
    rng, random_panels = np.random.default_rng(SEED), []
    for name in DISTRIBUTIONS:
        for m in RANDOM_SIZES:
            V = draw(rng, name, RANDOM_PANELS, m)
            random_panels += [dict(distribution=name, m=m, zero_in_range=z, **bound_report(V, z)) for z in (True, False)]
    simulation = simulate()
    result = {
        "analysis": "hubble_comparison_exploratory_e11_v01",
        "script_sha256": sha256(os.path.abspath(__file__)),
        "numpy": np.__version__,
        "inputs": {k: {"path": v[0], "sha256": v[1]} for k, v in PINS.items()},
        "definition": ("a pair of a panel fails when the difference of its spillovers exceeds the width of the range of "
                       "the other values, with zero in the range as in B_unknown or without it; shared: the "
                       "configurations contained in all failing pairs of a panel; Hubble spillovers in accuracy points, "
                       "forecasting spillovers in scaled mean absolute error"),
        "hubble": {"tasks": tasks, "total": total},
        "forecasting": {"designs": designs, "domains": domains},
        "enumeration": enumeration,
        "one_nonzero_value": extreme,
        "random_panels": {"seed": SEED, "rows": random_panels},
        "simulation": {"seed": SEED, "rows": simulation},
        "checks": {
            "bias_equals_spillover_difference": total["largest_deviation_of_bias_from_spillover_difference"] < 1e-12,
            "calibration_panels_within_the_bound": all(r["beyond"] <= r["at_most"] and r["one_index_in_all_failing_pairs"]
                                                       for r in tasks + designs),
            "enumeration_and_random_panels_within_the_bound": all(
                r["panels_beyond_the_bound"] == 0 and r["panels_without_a_shared_index"] == 0
                for r in enumeration + random_panels),
            "one_nonzero_value_reaches_the_bound": all(v == m - 1 for m, v in extreme.items()),
            "simulated_probability_within_the_bound": all(r["probability"] <= r["bound"] for r in simulation),
        },
    }
    os.makedirs(OUT_DIR)
    with open(os.path.join(OUT_DIR, "E11_RESULT.json"), "x") as fh:
        json.dump(result, fh, indent=1, ensure_ascii=False)
    for name, rows in (("E11_PANELS.csv", [dict(domain="Hubble", policy="", control="", **r) for r in tasks]
                        + [dict(panel="", **r) for r in designs]), ("E11_SIMULATION.csv", simulation)):
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(os.path.join(OUT_DIR, name), "x", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=keys)
            wr.writeheader()
            wr.writerows(rows)
    if not all(result["checks"].values()):
        raise SystemExit(f"a check failed: {result['checks']}")
    return result


if __name__ == "__main__":
    out = main()
    for r in out["hubble"]["tasks"]:
        print(r["panel"], {k: r[k] for k in ("m", "pairs", "beyond", "at_most", "beyond_without_zero", "shared",
                                             "shared_spillover", "beyond_and_declared")})
    print("Hubble", out["hubble"]["total"])
    for k, v in out["forecasting"]["domains"].items():
        print(k, v)
    for r in out["simulation"]["rows"]:
        print(r["n"], r["distribution"], round(r["probability"], 5), "+/-", round(r["standard_error"], 6), "bound", round(r["bound"], 3))
    print("checks", out["checks"])
