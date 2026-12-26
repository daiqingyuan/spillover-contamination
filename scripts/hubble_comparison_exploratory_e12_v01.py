# Public copy (2026-12-23); the original, SHA-256 f52a0ad477edef7e4889595ba43cb382d05961b584cb5685a3180fc9553341fc, is not part of this release.
# The default of the environment variable PEA_ROOT, a folder of the analysis machine, is replaced by a placeholder; nothing else is changed.
"""Exploratory analysis E12: range margins calibrated without the models compared, in the three forecasting domains of
the controlled experiments, and on Hubble without the configuration that the timing models share.

Defined on 2026-12-21, after the results of the prospective test and of E1 to E9 were known; this script, written on
2026-12-22, computes and archives the counts from the frozen records.
Design: paper/HUBBLE_COMPARISON_EXPLORATORY_E12_DESIGN_v01_zh.md.

Forecasting: in each domain, design, sham control and metric, a comparison of two of the four families uses the range
of the spillovers of the other two, with zero in the range: B_unknown = max(0, max) - min(0, min) when both models are
exposed and B_t = max |spillover| when one is. The main setting is scaled mean absolute error with t intervals over
worlds; bootstrap intervals and unscaled mean absolute error are given as well.
Hubble: each P1 comparison is judged with B_unknown from the calibration configurations other than the one compared
(as in E4) and other than that one and 1B/100B; P3 with B_t from the same ranges.

Reads STATION_MODELS.csv, STATION_PAIRS.csv, WIKI_MODELS.csv, WIKI_PAIRS.csv, HELDOUT.json, CALIBRATION.json and
E4_RESULT.json, each checked against its SHA-256; standard library only; writes
evidence/hubble_comparison_v01_exploratory_e12_v01/.
"""
import sys
sys.dont_write_bytecode = True
import csv
import hashlib
import json
import os

ROOT = os.environ.get("PEA_ROOT", "PEA_ROOT is not set")
OUT_DIR = os.path.join(ROOT, "evidence", "hubble_comparison_v01_exploratory_e12_v01")
STATIONS, PAGES = "evidence/model_comparison_v03", "evidence/wiki_model_comparison_v01"
EVAL = "evidence/hubble_comparison_v01_evaluation/analysis"
PINS = {
    "STATION_MODELS": (f"{STATIONS}/STATION_MODELS.csv", "0baa18c4ce78de3e49a5d15e36714a093c4c4e01ff6c03f1973e041b65339b58"),
    "STATION_PAIRS": (f"{STATIONS}/STATION_PAIRS.csv", "7b04148137ec63a8b66ae36c863bf3ea48d22fb425a90f8c2b261f8ba7c76d21"),
    "WIKI_MODELS": (f"{PAGES}/WIKI_MODELS.csv", "e0c3225245e5a172f754b8b43443d5f5300d258e734538eed9b346fb59c967eb"),
    "WIKI_PAIRS": (f"{PAGES}/WIKI_PAIRS.csv", "006b8bacd0158e16d28e58b7c0dd25a1afb29540c46ac253b679d3b7ce8c584c"),
    "HELDOUT": (f"{EVAL}/HELDOUT.json", "2255a3d8735b399d03dd4848585f20869c077b0f4aec5110860de41fb3773a88"),
    "CALIBRATION": (f"{EVAL}/CALIBRATION.json", "eccd63b69973cd02a6e2ce07acc5d4d46d659a7f7d8d7caf392da450a2bfa987"),
    "E4": ("evidence/hubble_comparison_v01_exploratory_e4_v01/E4_RESULT.json", "2164547ef35949f3c6b787047ecb6bf1965c42d60550dc25e2afea51796558e2"),
}
TASKS = {"popqa_hubble": "PopQA", "mmlu_hubble": "MMLU", "hellaswag_hubble": "HellaSwag", "piqa_hubble": "PIQA",
         "winogrande_hubble_infill": "WinoGrande fill-in", "winogrande_hubble_mcq": "WinoGrande MC"}
TIMING = {"ir_0_25": "Q1", "ir_25_50": "Q2", "ir_50_75": "Q3", "ir_75_100": "Q4", "ir_0_50": "H1", "ir_50_100": "H2"}
TIMING_CONFIGURATION = "1B/100B"
DOMAINS = {"ghcn": "temperature stations", "usgs": "stream gauges", "wiki": "page views"}
MAIN = [("Z+Zc", "C"), ("R", "C"), ("Q", "C"), ("L", "C"), ("S", "C"), ("T", "C")]
DESIGNS = {"ghcn": MAIN + [("Z_sd", "C_sd"), ("Q_sd", "C_sd")], "usgs": MAIN + [("Z_sd", "C_sd"), ("Q_sd", "C_sd")],
           "wiki": MAIN}
SETTINGS = {"main": ("scaled_mae", "_t_interval"), "bootstrap_intervals": ("scaled_mae", "_interval"),
            "unscaled_error": ("mae", "_t_interval")}
TIE = 1e-12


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


def table(key):
    with open(pinned(key), encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def b_unknown(values):
    return max(0.0, max(values)) - min(0.0, min(values))


def b_t(values):
    return max(abs(v) for v in values)


def judged(lo, hi, gap, clean, margin):
    declared = lo - margin > 0 or hi + margin < 0
    return {"declared": bool(declared), "opposite": bool(declared and gap * clean < 0),
            "covered": bool(lo - margin <= clean <= hi + margin)}


def forecasting(models, pairs, metric, interval):
    """One row for each comparison: both models exposed, and each of the two exposed alone."""
    rows = []
    for domain, designs in DESIGNS.items():
        for policy, control in designs:
            key = (domain, policy, control, metric)
            pick = lambda table: [r for r in table[domain] if (r["domain"], r["policy"], r["control"], r["metric"]) == key]
            spill = {r["family"]: float(r["spillover"]) for r in pick(models)}
            found = pick(pairs)
            if len(spill) != 4 or len(found) != 6:
                raise SystemExit(f"{key}: {len(spill)} families, {len(found)} pairs")
            for p in found:
                a, b, clean = p["A"], p["B"], float(p["clean_gap"])
                rest = [v for f, v in spill.items() if f not in (a, b)]
                cases = (("both", a + "+" + b, "gap_after_deletion", spill[a] - spill[b], b_unknown(rest)),
                         ("one", a, "A_exposed_B_clean", spill[a], b_t(rest)),
                         ("one", b, "A_clean_B_exposed", -spill[b], b_t(rest)))
                for kind, exposed, column, difference, margin in cases:
                    gap, (lo, hi) = float(p[column]), json.loads(p[column + interval])
                    usual, ranged = judged(lo, hi, gap, clean, 0.0), judged(lo, hi, gap, clean, margin)
                    rows.append({"domain": domain, "policy": policy, "control": control, "A": a, "B": b, "exposed": kind,
                                 "exposed_models": exposed, "clean_gap": clean, "gap": gap, "lo": lo, "hi": hi,
                                 "spillover_difference": difference, "margin": margin,
                                 "identity_error": abs(gap - clean - difference),
                                 "usual_declared": usual["declared"], "usual_opposite": usual["opposite"],
                                 "range_declared": ranged["declared"], "range_opposite": ranged["opposite"],
                                 "covered": ranged["covered"], "within": abs(difference) <= margin + TIE})
    return rows


def counts(rows):
    beyond = [r for r in rows if r["range_declared"] and not r["within"]]
    return {"n": len(rows), "usual_declared": sum(r["usual_declared"] for r in rows),
            "usual_opposite": sum(r["usual_opposite"] for r in rows),
            "range_declared": sum(r["range_declared"] for r in rows),
            "range_opposite": sum(r["range_opposite"] for r in rows), "covered": sum(r["covered"] for r in rows),
            "within": sum(r["within"] for r in rows), "declared_beyond_the_margin": len(beyond),
            "declared_beyond_the_margin_opposite": sum(r["range_opposite"] for r in beyond)}


def forecasting_summary(rows):
    out = {"all": counts(rows), "domains": {}}
    for domain, label in DOMAINS.items():
        sel = [r for r in rows if r["domain"] == domain]
        out["domains"][label] = {"all": counts(sel), "both_exposed": counts([r for r in sel if r["exposed"] == "both"]),
                                 "one_exposed": counts([r for r in sel if r["exposed"] == "one"]),
                                 "by_control": {c: counts([r for r in sel if r["control"] == c])
                                                for c in sorted({r["control"] for r in sel})}}
    out["same_date_control"] = counts([r for r in rows if r["control"] == "C_sd"])
    out["registered_control"] = counts([r for r in rows if r["control"] == "C"])
    return out


def hubble(comparisons, margins, rule):
    rows = []
    for c in comparisons:
        spill = {k: float(v) for k, v in margins[c["task"]]["spillovers"].items()}
        lo, hi = c["gap"]["interval"]
        gap, clean = c["gap"]["estimate"], c["clean_gap"]["estimate"]
        row = {"task": TASKS[c["task"]], "A": TIMING[c["A"]], "B": c["B"], "gap": gap, "lo": lo, "hi": hi,
               "clean_gap": clean, "clean_clear": bool(c["clean_clear"])}
        for name, drop in (("one_left_out", {c["B"]}), ("two_left_out", {c["B"], TIMING_CONFIGURATION})):
            m = rule([v for k, v in spill.items() if k not in drop])
            j = judged(lo, hi, gap, clean, m)
            row.update({f"{name}_margin": m, **{f"{name}_{k}": v for k, v in j.items()}})
        rows.append(row)
    n = len(rows)
    out = {"n": n, "margins_changed_by_the_second": sum(abs(r["one_left_out_margin"] - r["two_left_out_margin"]) > TIE
                                                       for r in rows)}
    for name in ("one_left_out", "two_left_out"):
        opposite = [r for r in rows if r[f"{name}_opposite"]]
        out[name] = {"declared": sum(r[f"{name}_declared"] for r in rows), "opposite": len(opposite),
                     "clear_reversals": sum(r["clean_clear"] for r in opposite),
                     "covered": sum(r[f"{name}_covered"] for r in rows),
                     "coverage": sum(r[f"{name}_covered"] for r in rows) / n,
                     "opposite_list": [[r["task"], r["A"], r["B"], r["clean_clear"]] for r in opposite]}
    return rows, out


def main():
    stations, station_pairs = table("STATION_MODELS"), table("STATION_PAIRS")
    pages, page_pairs = table("WIKI_MODELS"), table("WIKI_PAIRS")
    held, cal, e4 = (json.load(open(pinned(k), encoding="utf-8")) for k in ("HELDOUT", "CALIBRATION", "E4"))
    if os.path.exists(OUT_DIR):
        raise SystemExit(f"{OUT_DIR} exists")
    models = {"ghcn": stations, "usgs": stations, "wiki": pages}
    pairs = {"ghcn": station_pairs, "usgs": station_pairs, "wiki": page_pairs}
    fc, fc_rows = {}, []
    for name, (metric, interval) in SETTINGS.items():
        rows = forecasting(models, pairs, metric, interval)
        fc[name] = forecasting_summary(rows)
        fc_rows += [dict(setting=name, **r) for r in rows]
    three = cal["without_models_not_passed"]["primary"]["margins"]
    sets = {"P1": (held["test_sets"]["P1"], cal["primary"]["margins"], b_unknown),
            "P3": (held["test_sets"]["P3"], cal["primary"]["margins"], b_t),
            "P1 without three models": (held["without_models_not_passed"]["test_sets"]["P1"], three, b_unknown),
            "P1, acc_mutual_info": (held["acc_mutual_info"]["test_sets"]["P1"], cal["acc_mutual_info"]["margins"], b_unknown)}
    hub, hub_rows = {}, []
    for name, (entry, margins, rule) in sets.items():
        rows, hub[name] = hubble(entry["comparisons"], margins, rule)
        hub[name]["rule"] = rule.__name__
        hub_rows += [dict(set=name, **r) for r in rows]
    same = lambda mine, theirs: all(mine[k] == theirs[k] for k in ("declared", "opposite", "clear_reversals", "covered"))
    largest = max(r["identity_error"] for r in fc_rows if r["setting"] == "main")
    result = {
        "analysis": "hubble_comparison_exploratory_e12_v01",
        "script_sha256": sha256(os.path.abspath(__file__)),
        "inputs": {k: {"path": v[0], "sha256": v[1]} for k, v in PINS.items()},
        "definition": ("a winner is declared when the interval of the gap after deletion clears the margin; opposite: "
                       "the gap after deletion and the clean gap have different signs; covered: the clean estimate lies "
                       "in the widened interval; within: the spillover difference does not exceed the margin; settings: "
                       "main (scaled mean absolute error, t intervals over worlds), bootstrap_intervals (the same error, "
                       "bootstrap intervals over worlds), unscaled_error (mean absolute error, t intervals)"),
        "forecasting": fc,
        "hubble": hub,
        "largest_identity_error": largest,
        "checks": {"gap_equals_clean_gap_plus_spillover_difference": largest < 1e-12,
                   "P1_equals_the_archived_variants_of_E4": all(
                       same(hub[s][mine], e4[name][theirs]) for s, name in (("P1", "all_models"),
                                                                            ("P1 without three models", "without_models_not_passed"))
                       for mine, theirs in (("one_left_out", "five"), ("two_left_out", "four")))},
    }
    os.makedirs(OUT_DIR)
    for name, rows in (("E12_FORECASTING.csv", fc_rows), ("E12_HUBBLE.csv", hub_rows)):
        with open(os.path.join(OUT_DIR, name), "x", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
    with open(os.path.join(OUT_DIR, "E12_RESULT.json"), "x") as fh:
        json.dump(result, fh, indent=1, ensure_ascii=False)
    if not all(result["checks"].values()):
        raise SystemExit(f"a check failed: {result['checks']}")
    return result


if __name__ == "__main__":
    out = main()
    for name, v in out["forecasting"].items():
        print(name, "all", v["all"])
        for label, d in v["domains"].items():
            print("  ", label, "both", d["both_exposed"], "| one", d["one_exposed"])
        print("   same-date control", v["same_date_control"])
    for name, v in out["hubble"].items():
        print(name, v["rule"], v["n"], "margins changed", v["margins_changed_by_the_second"],
              {k: {a: b for a, b in v[k].items()} for k in ("one_left_out", "two_left_out")})
    print("largest identity error", out["largest_identity_error"], "checks", out["checks"])
