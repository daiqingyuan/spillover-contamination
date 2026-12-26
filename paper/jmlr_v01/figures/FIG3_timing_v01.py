"""Figure 3 of the JMLR manuscript, version 01 (2026-12-19).

Total effect tau on the inserted items and spillover sigma_X on the retained items of the six timing models
(insertion in one quarter Q1 to Q4 or one half H1, H2 of pretraining), by task, with paired 95% intervals,
from the held-out record of the prospective test; panel titles follow the registered H2 - H1 contrasts.
Style: topfig.qingyuan at the JMLR text width.
"""
import json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

TASKS = ["popqa_hubble", "mmlu_hubble", "hellaswag_hubble", "piqa_hubble", "winogrande_hubble_infill", "winogrande_hubble_mcq"]
TNAME = {"popqa_hubble": "PopQA", "mmlu_hubble": "MMLU", "hellaswag_hubble": "HellaSwag", "piqa_hubble": "PIQA",
         "winogrande_hubble_infill": "WinoGrande fill-in", "winogrande_hubble_mcq": "WinoGrande MC"}
MODELS = {"ir_0_25": "Q1", "ir_25_50": "Q2", "ir_50_75": "Q3", "ir_75_100": "Q4", "ir_0_50": "H1", "ir_50_100": "H2"}
XPOS = {"Q1": 0, "Q2": 1, "Q3": 2, "Q4": 3, "H1": 4.3, "H2": 5.3}


def load(project):
    H = json.loads((Path(project) / "evidence/hubble_comparison_v01_evaluation/analysis/HELDOUT.json").read_text())
    rows = []
    for m, name in MODELS.items():
        for t in TASKS:
            e = H["models"][m][t]
            rows.append(dict(model=name, task=TNAME[t], tau=e["tau"]["estimate"], tau_l=e["tau"]["interval"][0],
                             tau_u=e["tau"]["interval"][1], sigma=e["sigma_X"]["estimate"],
                             sigma_l=e["sigma_X"]["interval"][0], sigma_u=e["sigma_X"]["interval"][1]))
    con = []
    for t in TASKS:
        r = H["timing"]["second_minus_first_half"]["rows"][t]
        lo, hi = r["sigma_X"]["interval"]
        con.append(dict(task=TNAME[t], d_tau=r["tau"]["estimate"], d_tau_l=r["tau"]["interval"][0], d_tau_u=r["tau"]["interval"][1],
                        d_sigma=r["sigma_X"]["estimate"], d_sigma_l=lo, d_sigma_u=hi,
                        sigma_change="rises" if lo > 0 else "falls" if hi < 0 else "no clear change"))
    return pd.DataFrame(rows), pd.DataFrame(con)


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


def figure(d, con, qy):
    INK, BLUE, RED = qy.INK, qy.PIGMENT["黛蓝"], qy.PIGMENT["赭石"]
    G_MID = qy.GREY["墨灰"]
    fs_s, fs_b = qy.T("small"), qy.T("label")
    keys = list("abcdef")
    WORDS = {"rises": "spillover:\nrises", "falls": "spillover:\nfalls", "no clear change": "spillover:\nno clear change"}
    TITLES = dict(zip(keys, TNAME.values()))
    fig, axd = qy.canvas(152.4, 80, [keys[:3], keys[3:]])
    for k, ax in axd.items():
        ax.set_title(TITLES[k], loc="left", fontsize=qy.T("title"), fontweight="normal", color=INK,
                     pad=max(3.0, 0.5 * fs_s + 0.2 * qy.T("title")))
    for k, t in zip(keys, TNAME.values()):
        ax = axd[k]
        s = d[d.task == t].set_index("model")
        ax.axhline(0, color=G_MID, lw=qy.LW("ref"), ls=(0, (3, 2)), zorder=0)
        for q, col, m in (("tau", BLUE, "o"), ("sigma", RED, "s")):
            for group in (["Q1", "Q2", "Q3", "Q4"], ["H1", "H2"]):
                xs = [XPOS[g] for g in group]
                ax.plot(xs, s.loc[group, q], color=col, lw=qy.LW("second"), zorder=2)
                for g in group:
                    ax.plot([XPOS[g]] * 2, [s.loc[g, q + "_l"], s.loc[g, q + "_u"]], color=col, lw=qy.LW("interval"), zorder=2)
                    ax.plot(XPOS[g], s.loc[g, q], m, ms=3.2, mfc=col, mec=col, zorder=3)
        ax.text(-0.35, 33, WORDS[con.set_index("task").loc[t, "sigma_change"]], ha="left", va="top", fontsize=fs_s)
        ax.set_xlim(-0.5, 5.8)
        ax.set_xticks(list(XPOS.values()))
        ax.set_xticklabels([g + ("\u2020" if g in ("Q1", "Q2") else "") for g in XPOS] if k in "def" else [])
        ax.set_ylim(-8, 34); ax.set_yticks([0, 10, 20, 30])
        if k in "ad":
            qy.tick_format(ax, "y", [0, 10, 20, 30]); ax.set_ylabel("Points")
        else:
            ax.set_yticklabels([])
    from matplotlib.lines import Line2D
    axd["d"].legend(handles=[Line2D([], [], color=BLUE, lw=qy.LW("second"), marker="o", ms=3.2),
                             Line2D([], [], color=RED, lw=qy.LW("second"), marker="s", ms=3.2)],
                    labels=["Effect on inserted items", "Spillover on retained items"], loc="center left",
                    bbox_to_anchor=(0.0, 0.62), frameon=False, fontsize=fs_b, handlelength=1.6, handletextpad=0.4,
                    labelspacing=0.3, borderaxespad=0.2)
    qy.headings(fig, axd, TITLES)
    return fig


def main(project, lib, outdir, stem="FIG3_timing_v01"):
    d, con = load(project)
    qy = style(lib)
    fig = figure(d, con, qy)
    issues = qy.save(fig, Path(outdir) / stem, source={"effects_by_window": d, "second_minus_first_half": con})
    return fig, issues, d, con


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    project = here.parents[2]
    lib = Path(os.environ.get("QINGYUAN_LIB", project.parent / "picture" / "04_风格库"))
    main(project, lib, Path(sys.argv[1]) if len(sys.argv) > 1 else here)
