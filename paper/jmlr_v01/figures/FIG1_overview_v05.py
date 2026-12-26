"""Figure 1 of the JMLR manuscript, version 05 (2026-12-23).

Spillover in a schematic, declarations after deletion in the prospective test (P1, P2), and the PopQA example.
Inputs are the frozen records of the prospective test; every number is recomputed from the per-comparison intervals.
Style: the house style library topfig.qingyuan, at the JMLR text width of 6.0 in.
Version 05 names the timing models under panel c; the data and all other marks are those of version 04.
Run:  python3 -I -B FIG1_overview_v05.py [output folder]
"""
import json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent if "__file__" in globals() else None
NAMES = {"ir_0_25": "Q1", "ir_25_50": "Q2", "ir_50_75": "Q3", "ir_75_100": "Q4", "ir_0_50": "H1", "ir_50_100": "H2"}
RULES = ("B=0", "B=3", "B_unknown")


def load(project):
    ev = Path(project) / "evidence"
    H = json.loads((ev / "hubble_comparison_v01_evaluation/analysis/HELDOUT.json").read_text())
    R = json.loads((ev / "hubble_comparison_v01_evaluation/analysis/REPORT.json").read_text())
    X = json.loads((ev / "hubble_comparison_v01_exploratory_v01/EXPLORATORY_RESULT.json").read_text())
    margins = {t: v["unknown"] for t, v in R["margins"].items()}

    def margin(rule, task):
        return 0.0 if rule == "B=0" else 3.0 if rule == "B=3" else margins[task]

    counts, per = {}, []
    for ts in ("P1", "P2"):
        comps = H["test_sets"][ts]["comparisons"]
        for rule in RULES:
            k = dict(n=len(comps), called=0, opposite=0, clear_reversal=0, same=0)
            for c in comps:
                l, u = c["gap"]["interval"]
                B = margin(rule, c["task"])
                if max(0.0, l, -u) <= B:                      # spillover tolerance within the margin: no call
                    continue
                k["called"] += 1
                if c["zero_by_construction"]:                  # no clean winner: every call is wrong
                    continue
                if np.sign(c["clean_gap"]["estimate"]) != (1 if l - B > 0 else -1):
                    k["opposite"] += 1
                    k["clear_reversal"] += bool(c["clean_clear"])
                else:
                    k["same"] += 1
            k["wrong"] = k["called"] if ts == "P2" else k["opposite"]
            counts[(ts, rule)] = k
        for c in comps:
            l, u = c["gap"]["interval"]
            row = dict(test_set=ts, task=c["task"], model=NAMES.get(c["A"], c["A"]), versus=NAMES.get(c["B"], c["B"]),
                       gap=c["gap"]["estimate"], l=l, u=u, B_crit=max(0.0, l, -u),
                       clean_gap=c["clean_gap"]["estimate"], clean_l=c["clean_gap"]["interval"][0],
                       clean_u=c["clean_gap"]["interval"][1], clean_clear=c["clean_clear"],
                       zero_by_construction=c["zero_by_construction"])
            for rule in RULES:
                row["margin_" + rule], row["called_" + rule] = margin(rule, c["task"]), row["B_crit"] > margin(rule, c["task"])
            per.append(row)
    for ts in ("P1", "P2"):                                       # agreement with the frozen totals
        assert H["test_sets"][ts]["curve"][0]["margin"] == 0.0
        fz = {"B=0": H["test_sets"][ts]["curve"][0]}
        fz.update({r: H["test_sets"][ts]["rules"][r]["judgement"] for r in ("B=3", "B_unknown")})
        for r, j in fz.items():
            assert counts[(ts, r)]["called"] == j["declared"], (ts, r)
            if ts == "P1":
                assert counts[(ts, r)]["opposite"] == j["opposite"] and counts[(ts, r)]["same"] == j["same_sign"], (ts, r)
    e1 = pd.DataFrame(X["E1_popqa_half_depth"])
    e1["l"] = e1.gap_interval.map(lambda v: v[0]); e1["u"] = e1.gap_interval.map(lambda v: v[1])
    e1["clean_l"] = e1.clean_gap_interval.map(lambda v: v[0]); e1["clean_u"] = e1.clean_gap_interval.map(lambda v: v[1])
    e1["B_crit"] = np.maximum.reduce([np.zeros(len(e1)), e1.l, -e1.u])
    e1["model"] = e1.A.map(NAMES)
    sign0 = np.where(e1.l > 0, 1, np.where(e1.u < 0, -1, 0))   # call of the usual interval (B = 0)
    clear = (e1.clean_l > 0) | (e1.clean_u < 0)
    e1["outcome_B0"] = np.where(sign0 == 0, "no declaration",
                                np.where(sign0 != np.sign(e1.clean_gap),
                                         np.where(clear, "clear reversal", "opposite"), "clean direction"))
    return counts, e1, margins, pd.DataFrame(per)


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
    mpl.rcParams["hatch.linewidth"] = 0.6
    return qy


def figure(counts, e1, margins, qy):
    from matplotlib.patches import Rectangle
    from matplotlib.transforms import ScaledTranslation
    INK, BLUE, RED, YEL = qy.INK, qy.PIGMENT["黛蓝"], qy.PIGMENT["赭石"], qy.PIGMENT["藤黄"]
    RED_DARK = qy.SEQ_WARM[6]                                     # declarations where no winner exists (P2)
    G_MID, G_LIGHT, G_PAPER = qy.GREY["墨灰"], qy.GREY["淡墨"], qy.GREY["宣纸"]
    fs_s, fs_b = qy.T("small"), qy.T("label")
    LAB = {"B=0": "Usual interval", "B=3": "3-point margin", "B_unknown": "Range margin"}
    n1, n2 = counts[("P1", "B=0")]["n"], counts[("P2", "B=0")]["n"]
    rng_ = counts[("P1", "B_unknown")]
    assert rng_["opposite"] == 0 and counts[("P1", "B=0")]["opposite"] > 0 and counts[("P1", "B=3")]["opposite"] > 0
    cg = float(e1.clean_gap.iloc[0]); assert (e1.clean_gap == cg).all()
    TITLES = {
        "a": "Training on a test item also moves related items, which biases audits and stays in scores after deletion",
        "b": "The usual interval and a 3-point margin declare wrong winners;\n"
             f"the range margin declares {rng_['called']}, all in the clean direction",
        "c": f"After deletion, a clean lead of {cg:.2f}\n"
             f"points ends between {qy.num(e1.gap_after_deletion.min(), '{:.1f}')} and +{e1.gap_after_deletion.max():.1f}",
    }

    def panel_b(ax):
        rows = [("P1", "B=0", 0.0), ("P1", "B=3", 1.35), ("P1", "B_unknown", 2.7),
                ("P2", "B=0", 5.0), ("P2", "B=3", 6.0), ("P2", "B_unknown", 7.0)]
        h = 0.6
        for ts, rule, y in rows:
            r = counts[(ts, rule)]
            ax.barh(y, r["n"], height=h, color=G_PAPER, lw=0, zorder=1)
            if ts == "P1":
                segs = [(r["clear_reversal"], dict(color=RED, lw=0)),
                        (r["opposite"] - r["clear_reversal"], dict(facecolor="white", edgecolor=RED, hatch="//////", lw=0.6)),
                        (r["same"], dict(color=G_MID, lw=0))]
                txt = f"{r['called']} declared, {r['opposite']} opposite"
                if r["clear_reversal"]:
                    txt += f"\n{r['clear_reversal']} of them clear reversals"
            else:
                segs = [(r["called"], dict(color=RED_DARK, lw=0))]
                txt = f"{r['called']} declared"
            left = 0
            for w, kw in segs:
                if w > 0:                                       # zero-width segments are left out
                    ax.barh(y, w, left=left, height=h, zorder=2, **kw)
                left += w
            ax.text(r["called"] + 3, y, txt, ha="left", va="center", fontsize=fs_b, linespacing=1.05)
        ax.text(0, -1.05, f"Different clean twins (P1, {n1} comparisons)", ha="left", va="center", fontsize=fs_b)
        ax.text(0, 3.95, f"One shared clean twin: every declaration is wrong (P2, {n2})", ha="left", va="center", fontsize=fs_b)
        ax.set_yticks([y for _, _, y in rows]); ax.set_yticklabels([LAB[r] for _, r, _ in rows], fontsize=fs_b)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(7.5, -1.6)
        ax.set_xlim(0, 245); ax.set_xticks([0, 60, 120, 180]); ax.spines["bottom"].set_bounds(0, 180)
        ax.set_xlabel("Comparisons", x=90 / 245)
        ax.spines["left"].set_visible(False)
        ax.legend(handles=[Rectangle((0, 0), 1, 1, color=RED, lw=0),
                           Rectangle((0, 0), 1, 1, color=G_MID, lw=0),
                           Rectangle((0, 0), 1, 1, color=RED_DARK, lw=0),
                           Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=RED, hatch="//////", lw=0.6),
                           Rectangle((0, 0), 1, 1, facecolor=G_PAPER, edgecolor=G_LIGHT, lw=0.5)],
                  labels=["Clear reversal", "Clean direction", "Declared, no true winner",
                          "Opposite, clean gap unclear", "No declaration"],
                  loc="upper left", bbox_to_anchor=(-0.27, 0.0),
                  bbox_transform=ax.transAxes + ScaledTranslation(0, -27 / 72, ax.figure.dpi_scale_trans),
                  ncol=2, frameon=False, fontsize=fs_b, handlelength=1.4, handleheight=0.9, borderaxespad=0.0,
                  labelspacing=0.3, columnspacing=1.5)

    XPOS = {"Q1": 0, "Q2": 1, "Q3": 2, "Q4": 3, "H1": 4.4, "H2": 5.4}

    def panel_c(ax):
        cl, cu = float(e1.clean_l.iloc[0]), float(e1.clean_u.iloc[0])
        BU = margins["popqa_hubble"]
        ax.axhspan(cl, cu, color=G_PAPER, lw=0, zorder=0)
        ax.axhline(cg, color=INK, lw=qy.LW("second"), zorder=1)
        ax.axhline(0, color=G_MID, lw=qy.LW("ref"), zorder=0.6)
        ax.axhline(-3, color=G_MID, lw=qy.LW("ref"), ls=(0, (3, 2)), zorder=0.6)
        ax.axhline(-BU, color=BLUE, lw=qy.LW("second"), zorder=0.6)
        LOOK = {"clear reversal": (RED, RED), "opposite": (RED, "white"), "clean direction": (G_MID, G_MID),
                "no declaration": (INK, "white")}                      # colours as in panel b, for the usual interval
        for _, r in e1.iterrows():
            x = XPOS[r.model]
            edge, face = LOOK[r.outcome_B0]
            ax.plot([x, x], [r.l, r.u], color=edge, lw=qy.LW("second"), solid_capstyle="butt", zorder=3)
            ax.plot(x, r.gap_after_deletion, "o", ms=4.4, mfc=face, mec=edge, mew=0.9, zorder=4)
        h1 = e1.set_index("model").loc["H1"]
        xb = XPOS["H1"] + 0.3
        ax.plot([xb, xb], [h1.u, 0], color=INK, lw=qy.LW("ref"), solid_capstyle="butt", zorder=3)
        for yy in (h1.u, 0):
            ax.plot([xb - 0.08, xb + 0.08], [yy, yy], color=INK, lw=qy.LW("ref"), zorder=3)
        ax.text(xb + 0.14, -4.6, "tolerance " + qy.num(h1.B_crit, "{:.2f}"), ha="left", va="center", fontsize=fs_b)
        xr = 7.4
        ax.text(xr, cu + 0.25, "Clean gap +" + qy.num(cg, "{:.2f}"), ha="right", va="bottom", fontsize=fs_b)
        ax.text(-0.45, 0.25, "Usual interval", ha="left", va="bottom", fontsize=fs_b)
        ax.text(-0.45, -3 + 0.25, "3-point margin (\u22123)", ha="left", va="bottom", fontsize=fs_b)
        ax.text(xr, -BU + 0.25, "Range margin (" + qy.num(-BU, "{:.3f}") + ")", ha="right", va="bottom",
                fontsize=fs_b)
        ax.text(-0.45, 3.85, "PopQA", ha="left", va="top", fontsize=fs_s)
        ax.set_xticks(list(XPOS.values())); ax.set_xticklabels([k + ("\u2020" if k in ("Q1", "Q2") else "") for k in XPOS])
        ax.set_xlim(-0.55, xr); ax.spines["bottom"].set_bounds(0, XPOS["H2"])
        ax.set_xlabel("Timing model: test items\ninserted in one quarter (Q)\nor half (H) of pretraining")
        ax.set_ylabel("Timing model \u2212 half depth (points)")
        ax.set_ylim(-12, 4); ax.set_yticks([-12, -8, -4, 0, 4]); qy.tick_format(ax, "y", [-12, -8, -4, 0, 4])

    def schematic(ax):
        fig = ax.figure
        bb = ax.get_window_extent()
        W, H = bb.width / fig.dpi * 25.4, bb.height / fig.dpi * 25.4      # draw in millimetres
        ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_axis_off()
        s, gi, gg, y0 = 5.2, 1.1, 3.0, 8.2

        def tiles(x0, kinds):
            xs, x = [], x0
            for i, k in enumerate(kinds):
                kw = {"seen": dict(facecolor=YEL, edgecolor="none"),
                      "gone": dict(facecolor="none", edgecolor=G_MID, lw=0.6, ls=(0, (2, 1.5))),
                      "unseen": dict(facecolor="white", edgecolor=INK, lw=0.6)}[k]
                ax.add_patch(Rectangle((x, y0), s, s, zorder=2, **kw)); xs.append(x + s / 2)
                x += s + (gg if i % 2 == 1 else gi)
            return xs, x - gg

        def up(x, length, color):
            ax.annotate("", xy=(x, y0 + s + 0.8 + length), xytext=(x, y0 + s + 0.8),
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=5))

        def arrow(x1, x2):
            ax.annotate("", xy=(x2, y0 + s / 2), xytext=(x1, y0 + s / 2),
                        arrowprops=dict(arrowstyle="-|>", color=G_MID, lw=0.7, shrinkA=0, shrinkB=0, mutation_scale=6))

        top = H - 0.3
        xA, xB, xC = 0.5, round(0.34 * W, 1), round(0.70 * W, 1)
        # A: training moves the seen items by tau and their unseen relatives by sigma
        ax.text(xA, top, "Training on test items", ha="left", va="top", fontsize=fs_b)
        cA, endA = tiles(xA + 0.5, ["seen", "seen", "unseen", "unseen"])
        for x in cA[:2]: up(x, 5.0, INK)
        for x in cA[2:]: up(x, 2.2, BLUE)
        ax.text(np.mean(cA[:2]), y0 + s + 6.2, "$\\tau$", ha="center", va="bottom", fontsize=fs_b)
        ax.text(np.mean(cA[2:]), y0 + s + 3.4, "spillover $\\sigma$", ha="left", va="bottom", fontsize=fs_b)
        ax.text(np.mean(cA[:2]), y0 - 0.8, "seen", ha="center", va="top", fontsize=fs_b)
        ax.text(np.mean(cA[2:]), y0 - 0.8, "unseen", ha="center", va="top", fontsize=fs_b)
        ax.text(xA + 0.5, 0.3, "Audit: seen \u2212 unseen = $\\tau-\\sigma$", ha="left", va="bottom", fontsize=fs_b)
        # B: deletion keeps sigma in the retained items
        ax.text(xB, top, "Deletion of the seen items", ha="left", va="top", fontsize=fs_b)
        cB, endB = tiles(xB + 0.5, ["gone", "gone", "unseen", "unseen"])
        for x in cB[2:]: up(x, 2.2, BLUE)
        ax.text(np.mean(cB[2:]), y0 + s + 3.4, "$\\sigma$", ha="center", va="bottom", fontsize=fs_b)
        ax.text(np.mean(cB[:2]), y0 - 0.8, "deleted", ha="center", va="top", fontsize=fs_b)
        ax.text(np.mean(cB[2:]), y0 - 0.8, "retained", ha="center", va="top", fontsize=fs_b)
        ax.text(xB + 0.5, 0.3, "After deletion: score = clean score + $\\sigma$", ha="left", va="bottom", fontsize=fs_b)
        # C: two models with different sigma swap places
        ax.text(xC, top, "Comparing two models", ha="left", va="top", fontsize=fs_b)
        base, bw, gin = 8.2, 5.5, 1.0
        y_pair = top - 6.0
        k = (y_pair - 0.8 - base) / 12.8
        ca, sa, cb, sb = 10.5 * k, 0.6 * k, 8.0 * k, 4.8 * k  # illustrative heights, not data
        x1, x2 = xC + 1.0, xC + 1.0 + 2 * bw + gin + 6.0
        for x0, lab, with_s in ((x1, "clean", False), (x2, "after deletion", True)):
            for j, (name, clean, sig) in enumerate((("a", ca, sa), ("b", cb, sb))):
                x = x0 + j * (bw + gin)
                ax.add_patch(Rectangle((x, base), bw, clean, facecolor=G_LIGHT, edgecolor="none", zorder=2))
                if with_s:
                    ax.add_patch(Rectangle((x, base + clean), bw, sig, facecolor=BLUE, edgecolor="none", zorder=2))
                ax.text(x + bw / 2, base - 0.8, "$" + name + "$", ha="center", va="top", fontsize=fs_b)
            ax.text(x0 + bw + gin / 2, y_pair, lab, ha="center", va="bottom", fontsize=fs_b)
        ax.text(x2 + 2 * bw + gin + 0.8, base + cb + sb / 2, "spillover", ha="left", va="center", fontsize=fs_b)
        ax.text(xC + 0.5, 0.3, "Spillover can flip the order", ha="left", va="bottom", fontsize=fs_b)
        arrow(endA + 3.0, xB - 3.0)
        arrow(endB + 3.0, x1 - 2.0)

    fig, axd = qy.canvas(152.4, 106, [["a", "a"], ["b", "c"]], height_ratios=[0.6, 1], width_ratios=[1.18, 1.0])
    for key, a in axd.items():
        a.set_title(TITLES[key], loc="left", fontsize=qy.T("title"), fontweight="normal", color=INK,
                    pad=max(3.0, 0.5 * fs_s + 0.2 * qy.T("title")))
    qy.blank(axd["a"])
    panel_b(axd["b"]); panel_c(axd["c"])
    fig.canvas.draw(); fig.set_layout_engine("none")              # freeze the layout, then let the schematic span the width
    pa = axd["a"].get_position(); pad = 1.5 / 152.4
    axd["a"].set_position([pad, pa.y0, 1 - 2 * pad, pa.height])
    schematic(axd["a"])
    qy.headings(fig, axd, TITLES)
    return fig


def source_tables(counts, e1, margins, per):
    b = pd.DataFrame([dict(test_set=ts, rule=r, **v) for (ts, r), v in counts.items()])
    c = e1.rename(columns={"B": "versus"})[["model", "versus", "clean_gap", "clean_l", "clean_u", "gap_after_deletion",
                                            "l", "u", "B_crit", "outcome_B0", "category"]].copy()
    c["B_unknown_popqa"] = margins["popqa_hubble"]
    a = pd.DataFrame([dict(note="Schematic. Tile and bar heights are illustrative, not data.")])
    return {"a_schematic": a, "b_calls": b, "b_comparisons": per, "c_popqa": c}


def main(project, lib, outdir, stem="FIG1_overview_v05"):
    counts, e1, margins, per = load(project)
    qy = style(lib)
    fig = figure(counts, e1, margins, qy)
    issues = qy.save(fig, Path(outdir) / stem, source=source_tables(counts, e1, margins, per))
    return fig, issues


if __name__ == "__main__":
    project = HERE.parents[2]
    lib = Path(os.environ.get("QINGYUAN_LIB", project.parent / "picture" / "04_风格库"))
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    main(project, lib, out)
