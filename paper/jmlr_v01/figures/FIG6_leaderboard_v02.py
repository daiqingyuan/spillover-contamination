"""Figure 6 of the JMLR manuscript, version 02 (2026-12-20; source data of 2026-12-21 count ties and strict reversals apart).

Public leaderboards of 47 models: (a) share of leads whose paired 95% interval still clears a differential bias
of b points, for neighbouring models and for all pairs, pooled over four benchmarks; (b) share of the neighbouring leads that
reverse on the paraphrased items, by the tolerance of the lead on the original items (exploratory count L1);
(c) other models whose gap to the top model cannot be told apart from zero at bias b. Values from
evidence/leaderboard_tolerance_v01/LEADERBOARD_RESULT.json and
evidence/leaderboard_tolerance_v01_exploratory_l1_v01/L1_RESULT.json; style: topfig.qingyuan at the JMLR text width.
"""
import json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

BENCH = {"arc": "ARC", "gsm8k": "GSM8K", "hellaswag": "HellaSwag", "mmlu": "MMLU"}


def load(project):
    r = json.loads((Path(project) / "evidence/leaderboard_tolerance_v01/LEADERBOARD_RESULT.json").read_text())
    biases = [float(b) for b in r["biases"]]
    key = lambda b: f"{b:g}"
    surv = pd.DataFrame([dict(bias=b, set=s, survive=r["pooled"][f"{s}_survival"][key(b)]["survive"],
                              n=r["pooled"]["adjacent" if s == "adjacent" else "all_pairs"],
                              share=r["pooled"][f"{s}_survival"][key(b)]["share"])
                         for s in ("adjacent", "all_pairs") for b in biases])
    l1 = json.loads((Path(project) / "evidence/leaderboard_tolerance_v01_exploratory_l1_v01/L1_RESULT.json").read_text())
    swap = pd.DataFrame([dict(benchmark=BENCH[k], adjacent_pairs=len(v["scores"]) - 1,
                              ties=l1["benchmarks"][k]["ties"], strict_leads=l1["benchmarks"][k]["strict_leads"],
                              strict_reversals=l1["benchmarks"][k]["strict_reversals"],
                              ties_broken=l1["benchmarks"][k]["ties_broken"],
                              spearman=v["spearman_normal_rephrase"], kendall=v["kendall_tau_b_normal_rephrase"])
                         for k, v in r["benchmarks"].items()])
    assert all(int(row.strict_reversals + row.ties_broken) == r["benchmarks"][k]["adjacent_reversed_on_rephrase"]
               for (k, _), row in zip(r["benchmarks"].items(), swap.itertuples()))
    top = pd.DataFrame([dict(benchmark=BENCH[k], bias=b, models_not_separable=v["models_not_separable_from_top"][key(b)])
                        for k, v in r["benchmarks"].items() for b in biases])
    groups = pd.DataFrame([dict(group=g, leads=d["leads"], reversed=d["reversed"], share=d["share_reversed"])
                           for g, d in l1["pooled"]["groups"].items()])
    assert r["models"] == 47 and len(swap) == 4 and r["pooled"]["adjacent"] == 184
    assert l1["pooled"]["strict_leads"] == 165 and int(groups.leads.sum()) == 165 and all(l1["checks"].values())
    return surv, swap, top, groups


def style(lib):
    sys.dont_write_bytecode = True
    if str(lib) not in sys.path:
        sys.path.insert(0, str(lib))
    import matplotlib.pyplot as plt
    import topfig, topfig.qingyuan as qy
    topfig.JOURNALS["jmlr"] = dict(widths={"single": 76.2, "onehalf": 114.3, "double": 152.4}, max_height=228.6,
                                   font_min=6.0, font_max=9.0, base=8.0, panel_size=10.0, panel_case="lower",
                                   line_min=0.5, line_max=1.5, note="JMLR, 6.0 in text width")
    qy.FAMILY["jmlr"] = "elsevier"
    qy.use("jmlr")
    plt.rcParams["savefig.bbox"] = "standard"
    return qy


def figure(surv, swap, top, groups, qy):
    INK = qy.INK
    G_MID = qy.GREY["墨灰"]
    COLS = {"ARC": qy.PIGMENT["黛蓝"], "GSM8K": qy.PIGMENT["赭石"], "HellaSwag": qy.PIGMENT["石青"], "MMLU": qy.PIGMENT["花青"]}
    fs_s, fs_b = qy.T("small"), qy.T("label")
    TITLES = {"a": "Neighbouring leads vanish,\nmost other leads hold",
              "b": "Leads without tolerance\noften reverse",
              "c": "Every top model has\na rival within reach"}
    fig, axd = qy.canvas(152.4, 62, [["a"] * 5 + ["b"] * 5 + ["c"] * 5])
    for k, ax in axd.items():
        ax.set_title(TITLES[k], loc="left", fontsize=qy.T("title"), fontweight="normal", color=INK,
                     pad=max(3.0, 0.5 * fs_s + 0.2 * qy.T("title")))
    xt = [0, 1, 2, 3, 4, 5]
    # (a) share of leads that still clear the bias bound, pooled over the four benchmarks
    ax = axd["a"]
    n_adj, n_all = int(surv[surv.set == "adjacent"].n.iloc[0]), int(surv[surv.set == "all_pairs"].n.iloc[0])
    ends = []
    for s, c, lab, lw, z in (("all_pairs", G_MID, f"All pairs ({n_all:,})", qy.LW("second"), 2),
                             ("adjacent", INK, f"Neighbours ({n_adj})", qy.LW("key"), 3)):
        d = surv[surv.set == s]
        ax.plot(d.bias, d.share, "-o", color=c, lw=lw, ms=2.8, mfc=c, mec=c, zorder=z)
        ends.append((lab, 5.0, float(d[d.bias == 5].share.iloc[0]), c))
    ax.set_xlim(-0.25, 5.25); ax.set_xticks(xt); qy.tick_format(ax, "x", xt)
    ax.set_ylim(0, 1.0); ax.set_yticks([0, 0.5, 1.0]); qy.tick_format(ax, "y", [0, 0.5, 1.0])
    ax.set_xlabel("Bias bound b (points)")
    ax.set_ylabel("Share of leads that hold")
    qy.end_labels(ax, ends)
    # (b) share of the neighbouring leads that reverse on the paraphrased items, by tolerance on the original items
    ax = axd["b"]
    x = np.arange(len(groups))
    shades = [INK, G_MID, qy.GREY["淡墨"]]
    ax.bar(x, 100 * groups.share, width=0.62, color=shades, zorder=2)
    for i, q in groups.iterrows():
        ax.text(i, 100 * q.share + 1.2, f"{q.reversed} of {q.leads}", ha="center", va="bottom", fontsize=fs_s, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(["0", "(0, 1]", "> 1"]); ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylim(0, 40); ax.set_yticks([0, 20, 40]); qy.tick_format(ax, "y", [0, 20, 40])
    ax.set_xlabel("Tolerance of the lead (points)")
    ax.set_ylabel("Leads reversed (%)")
    # (c) other models whose gap to the top model is within the bias bound
    ax = axd["c"]
    items = []
    for b, c in COLS.items():
        d = top[top.benchmark == b]
        ax.plot(d.bias, d.models_not_separable, "-o", color=c, lw=qy.LW("key"), ms=2.8, mfc=c, mec=c, zorder=3)
        items.append((b, 5.0, float(d[d.bias == 5].models_not_separable.iloc[0]), c))
    ax.set_xlim(-0.25, 5.25); ax.set_xticks(xt); qy.tick_format(ax, "x", xt)
    ax.set_ylim(0, 30); ax.set_yticks([0, 10, 20, 30]); qy.tick_format(ax, "y", [0, 10, 20, 30])
    ax.set_xlabel("Bias bound b (points)")
    ax.set_ylabel("Rivals of the top model")
    qy.end_labels(ax, items)
    qy.headings(fig, axd, TITLES)
    return fig


def main(project, lib, outdir, stem="FIG6_leaderboard_v02"):
    surv, swap, top, groups = load(project)
    qy = style(lib)
    fig = figure(surv, swap, top, groups, qy)
    issues = qy.save(fig, Path(outdir) / stem, source={"a_survival": surv, "b_reversals_by_tolerance": groups,
                                                         "c_top": top, "rank_agreement": swap})
    return fig, issues, (surv, swap, top, groups)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    project = here.parents[2]
    lib = Path(os.environ.get("QINGYUAN_LIB", project.parent / "picture" / "04_风格库"))
    main(project, lib, Path(sys.argv[1]) if len(sys.argv) > 1 else here)
