"""Figure 5 of the JMLR manuscript, version 03 (2026-12-22).

Controlled experiments: share of the total effect that the group comparison (the audit) recovers at half saturation, by
domain and model. Panel (a) of version 02, drawn alone; panels (b) and (c) are now FIGOA1_emulation_v01 in the online
appendix. Values from the frozen records, read as in version 02; style: topfig.qingyuan at the JMLR text width.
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


def figure(share, qy):
    from matplotlib.lines import Line2D
    INK = qy.INK
    COL = {"Language models": qy.PIGMENT["黛蓝"], "Forecasting models": qy.PIGMENT["石青"]}
    MK = {"Language models": "o", "Forecasting models": "s"}
    G_MID, G_LIGHT = qy.GREY["墨灰"], qy.GREY["淡墨"]
    fs_b = qy.T("label")
    lo_pct, hi_pct = int(round(100 * share.share.min())), int(round(100 * share.share.max()))
    fig, axd = qy.canvas("onehalf", 54, [["a"]])
    ax = axd["a"]
    ax.set_title(f"Audits recover {lo_pct}% to {hi_pct}% of the total effect", loc="left", fontsize=qy.T("title"), fontweight="normal", color=INK, pad=3.0)
    for i, r in enumerate(ROWS):
        s = share[share.row == r].reset_index(drop=True)
        offs = np.linspace(-0.26, 0.26, len(s)) if len(s) > 1 else [0.0]
        for j, q in s.iterrows():
            y = i + offs[j]
            ax.plot([q.lo, q.hi], [y, y], color=COL[q.kind], lw=qy.LW("interval"), solid_capstyle="butt", zorder=2)
            ax.plot(q.share, y, MK[q.kind], ms=3.2 if MK[q.kind] == "o" else 2.9, color=COL[q.kind], mec=COL[q.kind], zorder=3)
    ax.axvline(1, color=G_MID, lw=qy.LW("ref"), ls=(0, (3, 2)), zorder=1)
    ax.axvline(0, color=G_LIGHT, lw=qy.LW("context"), zorder=0.5)
    ax.set_yticks(range(len(ROWS))); ax.set_yticklabels(ROWS); ax.tick_params(axis="y", length=0)
    ax.set_xlim(-0.05, 1.32); ax.set_xticks([0, 0.5, 1.0]); qy.tick_format(ax, "x", [0, 0.5, 1.0])
    ax.set_xlabel("Share of the total effect")
    ax.set_ylim(len(ROWS) - 0.45, -0.55)
    hd = lambda c, m: Line2D([], [], ls="-", lw=qy.LW("interval"), marker=m, ms=3.2 if m == "o" else 2.9, color=c)
    ax.legend(handles=[hd(COL["Language models"], "o"), hd(COL["Forecasting models"], "s")], labels=["Language models", "Forecasting models"],
              loc="lower left", bbox_to_anchor=(0.36, 0.0), frameon=False, fontsize=fs_b, handletextpad=0.3, borderaxespad=0.2, labelspacing=0.25)
    qy.finalize(fig)
    return fig


def main(project, lib, outdir, stem="FIG5_controlled_v03"):
    share, _, _ = load(project)
    qy = style(lib)
    fig = figure(share, qy)
    issues = qy.save(fig, Path(outdir) / stem, source={"audit_share": share})
    return fig, issues, share


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    project = here.parents[2]
    lib = Path(os.environ.get("QINGYUAN_LIB", project.parent / "picture" / "04_风格库"))
    main(project, lib, Path(sys.argv[1]) if len(sys.argv) > 1 else here)
