"""Figure 4 of the JMLR manuscript, version 02 (2026-12-19).

Gap after deletion against the clean gap for the 180 comparisons of P1 (both models exposed), coloured by the
declaration of the usual interval (a) and of the range margin B_unknown (b), from the held-out record and the
registered margins of the prospective test. Style: topfig.qingyuan at the JMLR text width.
"""
import json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

TNAME = {"popqa_hubble": "PopQA", "mmlu_hubble": "MMLU", "hellaswag_hubble": "HellaSwag", "piqa_hubble": "PIQA",
         "winogrande_hubble_infill": "WinoGrande fill-in", "winogrande_hubble_mcq": "WinoGrande MC"}
MODELS = {"ir_0_25": "Q1", "ir_25_50": "Q2", "ir_50_75": "Q3", "ir_75_100": "Q4", "ir_0_50": "H1", "ir_50_100": "H2"}


def outcome(l, u, b, clean, clear):
    d = 1 if l - b > 0 else (-1 if u + b < 0 else 0)
    if d == 0:
        return "no declaration"
    if np.sign(clean) == d:
        return "clean direction"
    return "clear reversal" if clear else "opposite, clean gap unclear"


def load(project):
    ev = Path(project) / "evidence/hubble_comparison_v01_evaluation/analysis"
    H = json.loads((ev / "HELDOUT.json").read_text())
    R = json.loads((ev / "REPORT.json").read_text())
    rows = []
    for c in H["test_sets"]["P1"]["comparisons"]:
        l, u = c["gap"]["interval"]
        cg = c["clean_gap"]["estimate"]
        b = R["margins"][c["task"]]["unknown"]
        rows.append(dict(task=TNAME[c["task"]], model=MODELS[c["A"]], versus=c["B"], clean_gap=cg,
                         clean_l=c["clean_gap"]["interval"][0], clean_u=c["clean_gap"]["interval"][1], gap=c["gap"]["estimate"],
                         l=l, u=u, B_unknown=b, usual=outcome(l, u, 0.0, cg, c["clean_clear"]),
                         range_margin=outcome(l, u, b, cg, c["clean_clear"])))
    d = pd.DataFrame(rows)
    j = H["test_sets"]["P1"]["rules"]["B_unknown"]["judgement"]
    assert (d.range_margin != "no declaration").sum() == j["declared"] and j["opposite"] == 0
    assert (d.usual != "no declaration").sum() == H["test_sets"]["P1"]["curve"][0]["declared"]
    return d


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


def figure(d, qy):
    from matplotlib.lines import Line2D
    INK, BLUE, RED = qy.INK, qy.PIGMENT["黛蓝"], qy.PIGMENT["赭石"]
    G_MID, G_LIGHT, G_PAPER = qy.GREY["墨灰"], qy.GREY["淡墨"], qy.GREY["宣纸"]
    fs_s, fs_b = qy.T("small"), qy.T("label")
    n_unk = int((d.range_margin != "no declaration").sum())
    TITLES = {"a": "The usual interval declares opposite winners\nwhere the clean gap is small",
              "b": f"The range margin declares {n_unk} winners,\nall in the clean direction"}
    LOOK = {"usual": {"clean direction": dict(marker="o", mfc=G_MID, mec=G_MID), "clear reversal": dict(marker="o", mfc=RED, mec=RED),
                      "opposite, clean gap unclear": dict(marker="D", ms=2.8, mfc="white", mec=RED), "no declaration": dict(marker="o", mfc="white", mec=G_LIGHT)},
            "range_margin": {"clean direction": dict(marker="o", mfc=G_MID, mec=G_MID), "no declaration": dict(marker="o", mfc="white", mec=G_LIGHT)}}
    fig, axd = qy.canvas(152.4, 66, [["a", "b"]])
    for k, ax in axd.items():
        ax.set_title(TITLES[k], loc="left", fontsize=qy.T("title"), fontweight="normal", color=INK,
                     pad=max(3.0, 0.5 * fs_s + 0.2 * qy.T("title")))
    lim_x, lim_y = (-27, 8), (-22, 12)
    for k, col in (("a", "usual"), ("b", "range_margin")):
        ax = axd[k]
        ax.fill_between([0, lim_x[1]], lim_y[0], 0, color=G_PAPER, lw=0, zorder=0)
        ax.fill_between([lim_x[0], 0], 0, lim_y[1], color=G_PAPER, lw=0, zorder=0)
        ax.plot([lim_y[0], lim_x[1]], [lim_y[0], lim_x[1]], color=G_MID, lw=qy.LW("ref"), ls=(0, (3, 2)), zorder=1)
        ax.axhline(0, color=G_LIGHT, lw=qy.LW("context"), zorder=0.5); ax.axvline(0, color=G_LIGHT, lw=qy.LW("context"), zorder=0.5)
        order = ["no declaration", "clean direction", "opposite, clean gap unclear", "clear reversal"]
        for o in order:
            s = d[d[col] == o]
            if len(s):
                kw = dict(ms=3.0); kw.update(LOOK[col][o])
                ax.plot(s.clean_gap, s.gap, mew=0.7, zorder=2 + order.index(o), ls="none", **kw)
        ax.set_xlim(*lim_x); ax.set_ylim(*lim_y)
        ax.set_xticks([-20, -10, 0]); qy.tick_format(ax, "x", [-20, -10, 0])
        ax.set_yticks([-20, -10, 0, 10])
        ax.set_xlabel("Clean gap (points)")
        if k == "a":
            ax.set_ylabel("Gap after deletion (points)"); qy.tick_format(ax, "y", [-20, -10, 0, 10])
        else:
            ax.set_yticklabels([])
    ax = axd["a"]
    ax.text(7.5, -21.3, "opposite sign", ha="right", va="bottom", fontsize=fs_s)
    def hd(**kw):
        k = dict(marker="o", ms=3.0); k.update(kw)
        return Line2D([], [], ls="none", mew=0.7, **k)
    ax.legend(handles=[hd(**LOOK["usual"]["clear reversal"]), hd(**LOOK["usual"]["opposite, clean gap unclear"]),
                       hd(**LOOK["usual"]["clean direction"]), hd(**LOOK["usual"]["no declaration"])],
              labels=["Clear reversal", "Opposite, clean gap unclear", "Clean direction", "No declaration"],
              loc="upper left", frameon=False, fontsize=fs_b, handletextpad=0.2, borderaxespad=0.2, labelspacing=0.25)
    axd["b"].legend(handles=[hd(**LOOK["range_margin"]["clean direction"]), hd(**LOOK["range_margin"]["no declaration"])],
                    labels=["Clean direction", "No declaration"], loc="upper left", frameon=False, fontsize=fs_b,
                    handletextpad=0.2, borderaxespad=0.2, labelspacing=0.25)
    qy.headings(fig, axd, TITLES)
    return fig


def main(project, lib, outdir, stem="FIG4_gaps_v02"):
    d = load(project)
    qy = style(lib)
    fig = figure(d, qy)
    issues = qy.save(fig, Path(outdir) / stem, source={"P1_comparisons": d})
    return fig, issues, d


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    project = here.parents[2]
    lib = Path(os.environ.get("QINGYUAN_LIB", project.parent / "picture" / "04_风格库"))
    main(project, lib, Path(sys.argv[1]) if len(sys.argv) > 1 else here)
