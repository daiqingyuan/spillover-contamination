"""Figure 2 of the JMLR manuscript, version 01 (2026-12-19).

(a) Bias of the 1B/100B score against its clean twin, over all items and after deletion, by task
    (registered evaluation of 1B/100B against its twin).
(b) Share of the total effect that an audit recovers, 1 - lambda, in the six calibration configurations,
    on PopQA and WinoGrande fill-in (calibration record of the prospective test).
Every number is read from the frozen records. Style: topfig.qingyuan at the JMLR text width.
"""
import json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

TASKS = ["popqa_hubble", "mmlu_hubble", "hellaswag_hubble", "piqa_hubble", "winogrande_hubble_infill", "winogrande_hubble_mcq"]
TNAME = {"popqa_hubble": "PopQA", "mmlu_hubble": "MMLU", "hellaswag_hubble": "HellaSwag", "piqa_hubble": "PIQA",
         "winogrande_hubble_infill": "WinoGrande fill-in", "winogrande_hubble_mcq": "WinoGrande MC"}
CONFIGS = ["1B/100B", "1B/500B", "8B/100B", "8B/500B", "1B/100B half depth", "1B/100B double depth"]
CNAME = {"1B/100B half depth": "Half depth", "1B/100B double depth": "Double depth"}


def load(project):
    ev = Path(project) / "evidence"
    res = json.loads((ev / "hubble_eval_v02_evaluation/archive/evaluation/analysis/RESULT.json").read_text())
    cal = json.loads((ev / "hubble_comparison_v01_evaluation/analysis/CALIBRATION.json").read_text())
    a = []
    for t in TASKS:                                   # first ordinary P-S row of each task: its primary metric
        r = next(r for r in res["rows"] if r["task"] == t and r["contrast"] == "P-S" and r["row"] == "ordinary")
        row = dict(task=TNAME[t], metric=r["metric"])
        for k in ("I", "sigma_X", "tau"):
            row[k] = r[k]["estimate"]; row[k + "_l"], row[k + "_u"] = r[k]["percentile_interval"]
        row["D"] = r["D"]["estimate"]; row["D_l"], row["D_u"] = r["D"]["rectangle_interval"]
        row["deletion"] = ("further" if row["D_l"] > 0 else "closer" if row["D_u"] < 0 else "unclear")
        a.append(row)
    a = pd.DataFrame(a)
    b = []
    for c in CONFIGS:
        for t in ("popqa_hubble", "winogrande_hubble_infill"):
            lam = cal["primary"]["configurations"][c][t]["lambda"]
            iv = lam.get("interval")
            b.append(dict(configuration=c, task=TNAME[t], lambda_=lam["estimate"],
                          share=1 - lam["estimate"], share_l=(1 - iv[1]) if iv else np.nan, share_u=(1 - iv[0]) if iv else np.nan,
                          tau_interval_contains_0=lam.get("tau_interval_contains_0"), defined=iv is not None))
    return a, pd.DataFrame(b)


def style(lib):
    sys.dont_write_bytecode = True
    if str(lib) not in sys.path:
        sys.path.insert(0, str(lib))
    import matplotlib as mpl, matplotlib.pyplot as plt
    import topfig, topfig.qingyuan as qy
    topfig.JOURNALS["jmlr"] = dict(widths={"single": 76.2, "onehalf": 114.3, "double": 152.4}, max_height=228.6,
                                   font_min=6.0, font_max=9.0, base=8.0, panel_size=10.0, panel_case="lower",
                                   line_min=0.5, line_max=1.5, note="JMLR, 6.0 in text width")
    qy.FAMILY["jmlr"] = "elsevier"
    qy.use("jmlr")
    plt.rcParams["savefig.bbox"] = "standard"
    return qy


def figure(a, b, qy):
    INK, BLUE, RED = qy.INK, qy.PIGMENT["黛蓝"], qy.PIGMENT["赭石"]
    G_MID, G_LIGHT = qy.GREY["墨灰"], qy.GREY["淡墨"]
    fs_s, fs_b = qy.T("small"), qy.T("label")
    TITLES = {"a": "Deletion brings the score closer to the clean twin\non most tasks and farther on WinoGrande fill-in",
              "b": "Audits understate the effect on PopQA\nand overstate it on WinoGrande fill-in"}
    fig, axd = qy.canvas(152.4, 60, [["a", "b"]], width_ratios=[1.12, 1.0])
    for key, ax in axd.items():
        ax.set_title(TITLES[key], loc="left", fontsize=qy.T("title"), fontweight="normal", color=INK,
                     pad=max(3.0, 0.5 * fs_s + 0.2 * qy.T("title")))

    ax = axd["a"]
    ys = np.arange(len(a))[::-1]
    COL = {"closer": (BLUE, BLUE), "unclear": (BLUE, "white"), "further": (RED, RED)}
    for y, (_, r) in zip(ys, a.iterrows()):
        ax.plot([r.I, r.sigma_X], [y, y], color=G_LIGHT, lw=qy.LW("second"), zorder=1, solid_capstyle="butt")
        ax.plot([r.I_l, r.I_u], [y, y], color=G_MID, lw=qy.LW("interval"), zorder=2)
        ax.plot(r.I, y, "o", ms=4.2, mfc=G_MID, mec=G_MID, zorder=3)
        edge, face = COL[r.deletion]
        ax.plot([r.sigma_X_l, r.sigma_X_u], [y, y], color=edge, lw=qy.LW("interval"), zorder=2)
        ax.plot(r.sigma_X, y, "o", ms=4.2, mfc=face, mec=edge, mew=0.9, zorder=4)
    ax.axvline(0, color=G_MID, lw=qy.LW("ref"), ls=(0, (3, 2)), zorder=0)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], ls="none", marker="o", ms=4.2, mfc=G_MID, mec=G_MID),
                       Line2D([], [], ls="none", marker="o", ms=4.2, mfc=BLUE, mec=BLUE)],
              labels=["All items", "After deletion"], loc="lower right", frameon=False, fontsize=fs_b,
              handletextpad=0.3, borderaxespad=0.2, labelspacing=0.3)
    ax.set_yticks(ys); ax.set_yticklabels(a.task, fontsize=fs_b); ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.6, len(a) - 0.1)
    ax.set_xlim(-8, 17); ax.set_xticks([-5, 0, 5, 10, 15]); qy.tick_format(ax, "x", [-5, 0, 5, 10, 15])
    ax.set_xlabel("Perturbed model \u2212 clean twin (points)")

    ax = axd["b"]
    yb = np.arange(len(CONFIGS))[::-1]
    off = {"PopQA": 0.17, "WinoGrande fill-in": -0.17}
    mk = {"PopQA": ("o", BLUE), "WinoGrande fill-in": ("s", RED)}
    for y, c in zip(yb, CONFIGS):
        for t in ("PopQA", "WinoGrande fill-in"):
            r = b[(b.configuration == c) & (b.task == t)].iloc[0]
            m, col = mk[t]
            if not r.defined:
                ax.text(1.3, y + off[t], "total effect near 0", ha="left", va="center", fontsize=fs_s, color=INK)
                continue
            ax.plot([r.share_l, r.share_u], [y + off[t]] * 2, color=col, lw=qy.LW("interval"), zorder=2)
            ax.plot(r.share, y + off[t], m, ms=4.0, mfc=col, mec=col, zorder=3)
    ax.axvline(1, color=G_MID, lw=qy.LW("ref"), ls=(0, (3, 2)), zorder=0)
    ax.text(0.6, yb[0] + 0.72, "PopQA", ha="center", va="center", fontsize=fs_b)
    ax.text(2.0, yb[0] + 0.72, "WinoGrande fill-in", ha="center", va="center", fontsize=fs_b)
    ax.set_yticks(yb); ax.set_yticklabels([CNAME.get(c, c) for c in CONFIGS], fontsize=fs_b); ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.6, len(CONFIGS) + 0.25)
    ax.set_xlim(0, 3.1); ax.set_xticks([0, 1, 2, 3]); qy.tick_format(ax, "x", [0, 1, 2, 3])
    ax.set_xlabel("Audit estimate / total effect")
    qy.headings(fig, axd, TITLES)
    return fig


def main(project, lib, outdir, stem="FIG2_deletion_v01"):
    a, b = load(project)
    qy = style(lib)
    fig = figure(a, b, qy)
    issues = qy.save(fig, Path(outdir) / stem, source={"a_bias_1B100B": a, "b_recovered_share": b})
    return fig, issues, a, b


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    project = here.parents[2]
    lib = Path(os.environ.get("QINGYUAN_LIB", project.parent / "picture" / "04_风格库"))
    main(project, lib, Path(sys.argv[1]) if len(sys.argv) > 1 else here)
