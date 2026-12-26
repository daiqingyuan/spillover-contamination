"""Figure OA1 of the online appendix of the JMLR manuscript, version 01 (2026-12-22).

Spillover ratio to relatives predicted by the frozen-gradient emulation before training against its measured value, for
the language models (a) and the two station domains (b). Panels (b) and (c) of FIG5_controlled_v02, drawn on their own.
Values from the frozen records, read as in that version; style: topfig.qingyuan at the JMLR text width.
"""
import json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

LM = {"qwen3_17b": "Qwen3-1.7B", "eurollm_17b": "EuroLLM-1.7B", "granite4_1b": "Granite-4.0-1B"}
TS = {"chronos2": "Chronos-2", "timesfm25": "TimesFM 2.5", "moirai2": "Moirai 2", "tirex": "TiRex"}
ROWS = ["Language versions", "Page views", "Arithmetic, results", "Stream gauges", "Arithmetic, solutions",
        "Temperature stations"]


def load(project):
    p = Path(project)
    sv = json.loads((p / "paper/STATION_VALUES_v01.json").read_text())
    arith = json.loads((p / "evidence/llm_variants_v01/confirmatory/analysis/RESULT.json").read_text())
    cmp_lm = json.loads((p / "evidence/llm_module_v01/formal/predictions/COMPARISON.json").read_text())
    rows = []
    for f, v in sv["context"]["language"].items():
        r = v["recovery_G"]
        rows.append(dict(row="Language versions", kind="Language models", model=LM[f], share=r["point"], lo=r["lo"], hi=r["hi"]))
    for f in TS:
        w = json.loads((p / f"evidence/tpami_main_wiki_v01/{f}/RESULT.json").read_text())
        q = w["pooled"]["scaled_mae"]["half_pooled"]["overall"]["batch2"]["quantities"]["recovery_G"]
        rows.append(dict(row="Page views", kind="Forecasting models", model=TS[f], share=q["point"], lo=q["interval"][0], hi=q["interval"][1]))
    for f, fv in arith["families"].items():
        for metric, lab in (("results", "Arithmetic, results"), ("primary", "Arithmetic, solutions")):
            m = fv["cells"]["a"]["r0"][metric]
            rows.append(dict(row=lab, kind="Language models", model=LM[f], share=m["pooled"]["G_over_tau"],
                             lo=m["intervals"]["G_over_tau"][0], hi=m["intervals"]["G_over_tau"][1]))
    for d, lab in (("usgs", "Stream gauges"), ("ghcn", "Temperature stations")):
        for f in TS:
            r = sv["domains"][d]["families"][f]["half"]["recovery_G"]
            rows.append(dict(row=lab, kind="Forecasting models", model=TS[f], share=r["point"], lo=r["lo"], hi=r["hi"]))
    share = pd.DataFrame(rows)
    lm = pd.DataFrame([dict(domain="Language models", model=LM[c["family"]], quarter=c["stratum"] + 1, measured=c["measured"],
                            lo=c["interval"][0], hi=c["interval"][1], predicted=c["predicted"]) for c in cmp_lm["statement"]["used"]])
    st = pd.concat([pd.DataFrame(sv["domains"][d]["comparison"]["cells_table"]).assign(domain=lab)
                    for d, lab in (("usgs", "Stream gauges"), ("ghcn", "Temperature stations"))])
    st = st.rename(columns={"stratum": "quarter"}).assign(quarter=lambda x: x.quarter + 1, model=lambda x: x.family.map(TS))
    cells = pd.concat([lm, st[["domain", "model", "quarter", "measured", "lo", "hi", "predicted"]]], ignore_index=True)
    stats = {"Language models": cmp_lm["statement"]["rho"], "Stream gauges": sv["domains"]["usgs"]["comparison"]["rho"],
             "Temperature stations": sv["domains"]["ghcn"]["comparison"]["rho"]}
    assert len(lm) == 12 and len(st) == 32 and len(share) == 21
    return share, cells, stats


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


def figure(cells, qy):
    from matplotlib.lines import Line2D
    COL = {"Language models": qy.PIGMENT["黛蓝"], "Forecasting models": qy.PIGMENT["石青"]}
    G_MID = qy.GREY["墨灰"]
    fs_b = qy.T("label")
    TITLES = {"a": "Predictions match\nthe language models", "b": "Streamflow close,\ntemperature approximate"}
    fig, axd = qy.canvas("onehalf", 68, [["a", "b"]])
    for k, doms, lim, ticks in (("a", ["Language models"], (-0.02, 0.24), [0, 0.1, 0.2]),
                                ("b", ["Stream gauges", "Temperature stations"], (-0.05, 1.05), [0, 0.5, 1.0])):
        ax = axd[k]
        ax.plot(lim, lim, color=G_MID, lw=qy.LW("ref"), ls=(0, (3, 2)), zorder=1)
        for dname in doms:
            s = cells[cells.domain == dname]
            c = COL["Language models"] if dname == "Language models" else COL["Forecasting models"]
            mk, fill = {"Language models": ("o", c), "Stream gauges": ("s", c), "Temperature stations": ("s", "white")}[dname]
            for _, q in s.iterrows():
                ax.plot([q.lo, q.hi], [q.predicted, q.predicted], color=c, lw=qy.LW("interval"), alpha=0.6, solid_capstyle="butt", zorder=2)
            ax.plot(s.measured, s.predicted, mk, ms=3.0, mew=0.7, mfc=fill, mec=c, ls="none", zorder=3)
        ax.set_xlim(*lim); ax.set_ylim(*lim)
        ax.set_xticks(ticks); ax.set_yticks(ticks); qy.tick_format(ax, "x", ticks); qy.tick_format(ax, "y", ticks)
        ax.set_xlabel("Measured spillover ratio")
        ax.set_aspect("equal", adjustable="box")
    axd["a"].set_ylabel("Predicted spillover ratio")
    cf = COL["Forecasting models"]
    axd["b"].legend(handles=[Line2D([], [], ls="none", marker="s", ms=3.0, mew=0.7, mfc=cf, mec=cf),
                             Line2D([], [], ls="none", marker="s", ms=3.0, mew=0.7, mfc="white", mec=cf)],
                    labels=["Stream gauges", "Temperature"], loc="upper left", frameon=False, fontsize=fs_b,
                    handletextpad=0.2, borderaxespad=0.1, labelspacing=0.25)
    qy.headings(fig, axd, TITLES)
    return fig


def main(project, lib, outdir, stem="FIGOA1_emulation_v01"):
    _, cells, _ = load(project)
    qy = style(lib)
    fig = figure(cells, qy)
    issues = qy.save(fig, Path(outdir) / stem, source={"prediction_cells": cells})
    return fig, issues, cells


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    project = here.parents[2]
    lib = Path(os.environ.get("QINGYUAN_LIB", project.parent / "picture" / "04_风格库"))
    main(project, lib, Path(sys.argv[1]) if len(sys.argv) > 1 else here)
