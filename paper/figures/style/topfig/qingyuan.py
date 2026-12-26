# Public copy (2026-12-23); the original, SHA-256 27385665e3bd968c8000e06cf8f3eefea3cee43f0078b4c2521b2c1a7f1a9377, is not part of this release.
# The first line of the description is shortened; nothing else is changed.
"""清源风格（Qingyuan style）：论文图风格，建在 topfig 的期刊规格之上。

“清”：一图一结论；先灰后色；字在图边（直接标注）；两三档字号；少即是多。
“源”：每张图都和它的数据一起导出（<图名>_source_data.xlsx），图上每个数都能追溯。

期刊规格（栏宽、字号上下限、面板标号大小写）随期刊变，风格本身不变：
    nature / natcomms / nmi / science / sciadv / cell / cellpress_1col / elsevier（jes、renewable_energy）/ ieee（tkde）

最短用法:
    import topfig.qingyuan as qy
    qy.use("nature")
    fig, ax = qy.template("hero")                      # 主图 a + 辅图 b、c，双栏 183 mm
    qy.lines(ax["a"], lead, {"Ours": s1, "Persistence": s2, "Climatology": s3}, focus=["Ours"],
             bands={"Ours": (lo, hi)})
    qy.headings(fig, ax, {"a": "Skill stays positive to day 30", "b": "...", "c": "..."})
    qy.save(fig, "Fig2", source={"a": df_a, "b": df_b})   # PDF + PNG + source data + 体检
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.offsetbox import DrawingArea, TextArea, HPacker, AnnotationBbox
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import blended_transform_factory

from . import (JOURNALS, MM, use as _tf_use, width_in, label_panels, save as _tf_save, check,  # noqa: F401
               unit, n_label, thousands)
from .palettes import delta_e, cvd_report  # noqa: F401

# ---------------------------------------------------------------------------
# 1. 颜色 —— 名字取自国画颜料。已用 Machado 2009 色盲模拟逐对验证（OKLab ΔE×100）：
#    六色两两之间：正常视觉 ≥ 15.4，红/绿色盲 ≥ 9.6，蓝黄色盲 ≥ 9.6；每色与墨灰在色盲下 ≥ 9.6。
#    藤黄、花青对白底对比度 < 3:1，所以藤黄只做填充，花青的线一定配直接标注。
# ---------------------------------------------------------------------------
INK = "#1A1A1A"                      # 文字、坐标轴、观测值/真值
PIGMENT = {
    "黛蓝": "#0E5587",               # 主色：我们的方法 / 本文关键结果
    "赭石": "#C25A2B",               # 对照色：关键对比的另一方、缺口、风险
    "石青": "#14886F",               # 第三类
    "藤黄": "#E3A82B",               # 第四类（只做填充：柱、面积、带）
    "花青": "#3C9BD7",               # 第五类 / 黛蓝的浅色伙伴
    "青莲": "#7B62C2",               # 第六类
}
GREY = {"墨": "#3C3C3C", "墨灰": "#9A9A9A", "淡墨": "#C8C8C8", "宣纸": "#EFEFEF"}
ORDER = [PIGMENT[k] for k in ("黛蓝", "赭石", "石青", "藤黄", "花青", "青莲")]   # 固定顺序，不循环；超过 6 类就拆小图

# 同义同色：同一个意思在所有图、所有论文里用同一种颜色
ROLE = {
    "ours": PIGMENT["黛蓝"], "focus": PIGMENT["黛蓝"], "contrast": PIGMENT["赭石"],
    "observed": INK, "truth": INK, "baseline": GREY["墨灰"], "baseline2": GREY["淡墨"],
    "reference": GREY["墨灰"], "context": GREY["淡墨"], "region": GREY["宣纸"], "note": GREY["墨"],
}
ENERGY = {  # 能源论文的固定语义色
    "solar": PIGMENT["藤黄"], "wind": PIGMENT["花青"], "hydro": PIGMENT["石青"], "storage": PIGMENT["青莲"],
    "deficit": PIGMENT["赭石"], "demand": INK, "fossil": GREY["墨灰"], "other": GREY["淡墨"],
}
# 顺序色（量值，单色相由浅到深，OKLCH 明度等距）：黛蓝系 / 赭石系；发散：赭石—浅灰—黛蓝
SEQ = ["#EDF4FB", "#CCE1F4", "#A5C9E9", "#7BADDA", "#5490C4", "#2D72A9", "#0E5587", "#033B61"]
SEQ_WARM = ["#FBF1ED", "#F3D7CC", "#E9B7A3", "#DD9374", "#D0724A", "#C25A2B", "#974520", "#6C3219"]
DIV = ["#974520", "#D0724A", "#E9B7A3", "#F2F2F2", "#A5C9E9", "#5490C4", "#0E5587"]


def _register_cmaps():
    for name, cols in (("qy_seq", SEQ), ("qy_warm", SEQ_WARM), ("qy_div", DIV)):
        if name not in mpl.colormaps:
            mpl.colormaps.register(LinearSegmentedColormap.from_list(name, cols))
            mpl.colormaps.register(LinearSegmentedColormap.from_list(name + "_r", cols[::-1]))


def ordinal(n, warm=False):
    """有序类别（48/96/168 h、预见期、情景强度）的 n 个颜色：同一色相由浅到深，最浅一级在白底上也看得清。"""
    ramp = SEQ_WARM if warm else SEQ
    if n <= 5:
        return [ramp[int(round(i))] for i in np.linspace(3, 7, n)]
    cmap = LinearSegmentedColormap.from_list("o", ramp[3:])
    return [mpl.colors.to_hex(cmap(v)).upper() for v in np.linspace(0, 1, n)]


# ---------------------------------------------------------------------------
# 2. 字号与线宽（印刷尺寸，pt）—— 每张图只用三档字号：标题 / 正文 / 小字；面板标号另算
#    （实测 Nature 已发表图：每图字号档数中位数为 2）
# ---------------------------------------------------------------------------
FAMILY = {"nature": "nature", "natcomms": "nature", "nmi": "nature", "science": "science", "sciadv": "science",
          "cell": "cell", "cellpress_1col": "cell", "elsevier": "elsevier", "jes": "elsevier",
          "renewable_energy": "elsevier", "ieee": "ieee", "tkde": "ieee"}
TYPE = {
    "nature":   dict(title=7.0, label=6.0, small=5.0, panel=8.0),
    "science":  dict(title=8.0, label=7.0, small=6.0, panel=9.0),
    "cell":     dict(title=8.0, label=7.0, small=6.0, panel=9.0),
    "elsevier": dict(title=9.0, label=8.0, small=7.0, panel=10.0),
    "ieee":     dict(title=10.0, label=9.0, small=8.0, panel=10.0),
}
LINE = {
    "nature": dict(axis=0.5, key=1.0, second=0.75, context=0.6, ref=0.5, interval=0.6),
    "other":  dict(axis=0.6, key=1.2, second=0.9, context=0.7, ref=0.6, interval=0.7),
}
_S = {"journal": "nature", "family": "nature"}


def use(journal: str = "nature"):
    """切换到清源风格；journal 决定栏宽、字号档和面板标号大小写。"""
    journal = journal if journal in JOURNALS else "nature"
    fam = FAMILY.get(journal, "nature")
    _tf_use(journal)
    _S.update(journal=journal, family=fam)
    t, L = TYPE[fam], LW()
    _register_cmaps()
    mpl.rcParams.update({
        "font.size": t["label"], "axes.titlesize": t["title"], "axes.titleweight": "normal",
        "axes.labelsize": t["label"], "xtick.labelsize": t["small"], "ytick.labelsize": t["small"],
        "legend.fontsize": t["label"], "legend.title_fontsize": t["label"],
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.linewidth": L["axis"], "xtick.major.width": L["axis"], "ytick.major.width": L["axis"],
        "xtick.minor.width": L["axis"] * 0.8, "ytick.minor.width": L["axis"] * 0.8,
        "axes.prop_cycle": mpl.cycler(color=ORDER), "lines.linewidth": L["key"], "lines.markersize": 3.0,
        "lines.solid_joinstyle": "round", "lines.solid_capstyle": "round",
        "axes.titlelocation": "left", "axes.titlepad": 3.0, "axes.labelpad": 2.0,
        "image.cmap": "qy_seq", "patch.linewidth": 0.0, "errorbar.capsize": 0.0,
        "legend.handlelength": 1.0, "legend.handletextpad": 0.4, "legend.columnspacing": 1.0,
        "boxplot.medianprops.color": INK,
    })
    return t


def T(key):
    """当前期刊的字号：T('title') / T('label') / T('small') / T('panel')。"""
    return TYPE[_S["family"]][key]


def LW(key=None):
    """当前期刊的线宽：axis / key（主数据）/ second / context（灰色背景线）/ ref（参考虚线）/ interval（区间线）。"""
    d = LINE["nature" if _S["family"] == "nature" else "other"]
    return d if key is None else d[key]


# ---------------------------------------------------------------------------
# 3. 构图模板（宽度用期刊栏宽，高度 mm）
# ---------------------------------------------------------------------------
TEMPLATES = {
    "single":   dict(width="single", h=62, mosaic=[["a"]], note="单栏单图"),
    "single2":  dict(width="single", h=100, mosaic=[["a"], ["b"]], note="单栏上下两图"),
    "row2":     dict(width="double", h=60, mosaic=[["a", "b"]], note="双栏一行两图"),
    "row3":     dict(width="double", h=56, mosaic=[["a", "b", "c"]], note="双栏一行三图"),
    "hero":     dict(width="double", h=92, mosaic=[["a", "a", "b"], ["a", "a", "c"]],
                     note="主结果图：左侧大图讲结论，右侧两个小图讲“为什么/在哪里”"),
    "overview": dict(width="double", h=110, mosaic=[["a", "a", "a"], ["b", "c", "d"]], hr=[0.85, 1.0],
                     note="Figure 1：上方框架或数据示意，下方三个关键事实"),
    "grid2x3":  dict(width="double", h=100, mosaic=[["a", "b", "c"], ["d", "e", "f"]], note="双栏 2×3"),
    "map":      dict(width="double", h=88, mosaic=[["a", "a", "b"], ["a", "a", "c"]], wr=[1, 1, 0.85],
                     note="大地图 + 两个汇总"),
}


# 字号更大的期刊，同样的模板要更高一点（宽度由栏宽定死，只能加高度）
HSCALE = {"nature": 1.0, "science": 1.1, "cell": 1.1, "elsevier": 1.15, "ieee": 1.25}


def template(name="hero", journal=None, height_mm=None, **kw):
    """按模板建图，返回 (fig, axd)，axd 以面板字母为键。height_mm 不给时按期刊字号自动加高。"""
    if journal:
        use(journal)
    t = TEMPLATES[name]
    h = height_mm or t["h"] * HSCALE[_S["family"]]
    fig = plt.figure(figsize=(width_in(t["width"]), h * MM), layout="constrained")
    fig.get_layout_engine().set(w_pad=1.5 * MM, h_pad=1.5 * MM, wspace=0.03, hspace=0.04)
    axd = fig.subplot_mosaic(t["mosaic"], width_ratios=t.get("wr"), height_ratios=t.get("hr"), **kw)
    return fig, axd


def canvas(width="double", height_mm=70, mosaic=None, **kw):
    """自定义构图：canvas('double', 80, [['a','b','b'],['a','c','d']])。"""
    fig = plt.figure(figsize=(width_in(width), height_mm * MM), layout="constrained")
    fig.get_layout_engine().set(w_pad=1.5 * MM, h_pad=1.5 * MM, wspace=0.03, hspace=0.04)
    if mosaic is None:
        return fig
    return fig, fig.subplot_mosaic(mosaic, **kw)


def small_multiples(n, ncols=4, width="double", panel_h_mm=30, sharex=True, sharey=True):
    """小倍数网格。返回 (fig, axs, spare)：axs 是前 n 个子图，spare 是多出来的空格（可放图例/说明），没有则为 None。"""
    nrows = math.ceil(n / ncols)
    panel_h_mm = panel_h_mm * HSCALE[_S["family"]]
    fig, axs = plt.subplots(nrows, ncols, figsize=(width_in(width), (panel_h_mm * nrows + 8) * MM),
                            layout="constrained", sharex=sharex, sharey=sharey)
    fig.get_layout_engine().set(w_pad=1.2 * MM, h_pad=1.2 * MM, wspace=0.02, hspace=0.03)
    axs = list(np.atleast_1d(axs).ravel())
    for a in axs[n:]:
        a.axis("off")
    return fig, axs[:n], (axs[n] if len(axs) > n else None)


def blank(ax):
    """把一个面板变成空白画布（放框架示意图、流程图）。"""
    ax.set_axis_off()
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    return ax


# ---------------------------------------------------------------------------
# 标注任务：自动标注先按当时的版面放一次（让 constrained layout 给它们留位置），
# 等版面定下来（finalize：headings 或 save 时）再按最终版面重新算一次位置，避免后加的面板把标注挤到一起。
# ---------------------------------------------------------------------------
def _job(ax, func, args, kwargs, artists):
    if not hasattr(ax, "_qy_jobs"):
        ax._qy_jobs = []
    ax._qy_jobs.append(dict(func=func, args=args, kwargs=kwargs, artists=list(artists)))


def finalize(fig):
    """冻结版面并按最终版面重排所有自动标注。headings() 和 save() 会自动调用。"""
    fig.canvas.draw()
    if fig.get_layout_engine() is not None:
        fig.set_layout_engine("none")
    for ax in fig.axes:
        for job in getattr(ax, "_qy_jobs", []):
            for a in job["artists"]:
                try:
                    a.remove()
                except Exception:
                    pass
            job["artists"] = list(job["func"](*job["args"], _register=False, **job["kwargs"]))
    fig.canvas.draw()


# ---------------------------------------------------------------------------
# 4. 坐标轴
# ---------------------------------------------------------------------------
def num(v, fmt="{:g}"):
    """数字转文字：负号用真正的减号 “−”（U+2212），不用连字符。"""
    return fmt.format(v).replace("-", "\u2212")


def tick_format(ax, axis="y", ticks=None):
    """刻度文字用能区分所有刻度的最少小数位：0, 0.5, 1.0 → “0  0.5  1.0”；整数不带小数点；负号为 “−”。"""
    from matplotlib.ticker import FixedFormatter
    ticks = np.asarray(ticks if ticks is not None else (ax.get_yticks() if axis == "y" else ax.get_xticks()), float)
    dec = 0
    while dec < 6 and not np.allclose(np.round(ticks, dec), ticks, atol=1e-9):
        dec += 1
    labs = ["0" if abs(t) < 1e-12 else num(t, f"{{:.{dec}f}}") for t in ticks]
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(FixedFormatter(labs))


def nice_axis(ax, axis="y", lo=None, hi=None, n=4, include_zero=False, steps=(1, 2, 5, 10)):
    """坐标范围落在“整”刻度上，只留 3–5 个刻度（Nature 美编的做法）。lo/hi 不给就用当前范围。"""
    get = ax.get_ylim if axis == "y" else ax.get_xlim
    if lo is None or hi is None:
        l0, h0 = get()
        lo = l0 if lo is None else lo
        hi = h0 if hi is None else hi
    if include_zero:
        lo, hi = min(lo, 0.0), max(hi, 0.0)
    if hi <= lo:
        hi = lo + 1.0
    ticks = MaxNLocator(nbins=n, steps=list(steps)).tick_values(lo, hi)
    step = ticks[1] - ticks[0]
    t0 = math.floor(lo / step + 1e-9) * step
    t1 = math.ceil(hi / step - 1e-9) * step
    ticks = np.round(np.arange(t0, t1 + step / 2, step), 10)
    if axis == "y":
        ax.set_ylim(ticks[0], ticks[-1]); ax.set_yticks(ticks)
    else:
        ax.set_xlim(ticks[0], ticks[-1]); ax.set_xticks(ticks)
    tick_format(ax, axis, ticks)
    return ticks


def log_axis(ax, axis="x", ticks=(1, 2, 5, 10, 20, 50), lim=None):
    """对数轴只标常用整数（1 2 5 10 …），不用 10^n 记号。"""
    setter = ax.set_xscale if axis == "x" else ax.set_yscale
    setter("log")
    if axis == "x":
        ax.set_xticks(ticks); ax.set_xticklabels([f"{t:g}" for t in ticks])
        if lim: ax.set_xlim(*lim)
    else:
        ax.set_yticks(ticks); ax.set_yticklabels([f"{t:g}" for t in ticks])
        if lim: ax.set_ylim(*lim)
    ax.minorticks_off()


# ---------------------------------------------------------------------------
# 5. 画法：先灰后色、直接标注、点估计 + 区间
# ---------------------------------------------------------------------------
def lines(ax, x, series: dict, focus=None, bands: dict | None = None, colors: dict | None = None, labels="end",
          markers=False, ylim=None, yticks=4, include_zero=False):
    """多条线。focus 里的系列按 黛蓝→赭石→… 上色、加粗；其余用墨灰/淡墨细线垫底。
    labels='end' 在线尾直接写名字（黑字，自动错开）；'legend' 用图例；None 不标。
    返回 {名字: 颜色}，方便其他面板沿用同一套颜色。"""
    x = np.asarray(x, float)
    names = list(series)
    used, ends, allv, k_ctx = {}, [], [], 0
    for i, n in enumerate(names):
        isf = focus is None or n in focus
        if colors and n in colors:
            c = colors[n]
        elif focus is None:
            c = ORDER[i % len(ORDER)]
        elif isf:
            c = ORDER[list(focus).index(n) % len(ORDER)]
        else:
            c = (GREY["墨灰"], GREY["淡墨"])[k_ctx % 2]; k_ctx += 1
        y = np.asarray(series[n], float)
        if bands and n in bands:
            lo, hi = (np.asarray(v, float) for v in bands[n])
            ax.fill_between(x, lo, hi, color=c, alpha=0.18 if isf else 0.10, linewidth=0, zorder=1.5 if isf else 1)
            allv += [lo, hi]
        ax.plot(x, y, color=c, lw=LW("key") if isf else LW("context"), zorder=3 if isf else 2,
                marker="o" if markers else None, ms=2.6 if isf else 2.0, clip_on=not markers, label=n)
        allv.append(y)
        used[n] = c
        ok = np.isfinite(y)
        if ok.any():
            j = np.where(ok)[0][-1]
            ends.append((n, x[j], y[j], c))
    if ylim is not None:
        ax.set_ylim(*ylim)
    elif yticks:
        v = np.concatenate([np.ravel(a) for a in allv]); v = v[np.isfinite(v)]
        nice_axis(ax, "y", float(v.min()), float(v.max()), n=yticks, include_zero=include_zero)
    if labels == "end":
        end_labels(ax, ends)
    elif labels == "legend":
        legend_row(ax, used)
    return used


def end_labels(ax, items, dx_pt=3.0, size=None, leader=True, _register=True):
    """线尾直接标注。items = [(文字, x, y, 颜色), ...]；标签按 pt 间距自动错开，挪动较多时画一条细引线。"""
    items = list(items)
    fig = ax.figure
    fig.canvas.draw()                                   # 先排版，坐标换算才准确
    size = size or T("label")
    gap = size * 1.3
    pts = sorted([(t, x, y, ax.transData.transform((x, y))[1] * 72 / fig.dpi) for t, x, y, _ in items],
                  key=lambda p: p[3])
    if not pts:
        return []
    ys = [p[3] for p in pts]
    adj = ys[:]
    for _ in range(50):                                 # 简单松弛：相邻标签至少隔 gap，整体尽量不偏离原位
        moved = False
        for k in range(1, len(adj)):
            d = adj[k] - adj[k - 1]
            if d < gap - 1e-6:
                push = (gap - d) / 2
                adj[k - 1] -= push; adj[k] += push; moved = True
        if not moved:
            break
    bb = ax.get_window_extent()
    lo_pt, hi_pt = bb.y0 * 72 / fig.dpi + 0.55 * size, bb.y1 * 72 / fig.dpi + 0.2 * size   # 不压到横轴刻度字
    if adj[0] < lo_pt:
        sh = lo_pt - adj[0]; adj = [v + sh for v in adj]
    if adj[-1] > hi_pt:
        sh = adj[-1] - hi_pt; adj = [v - sh for v in adj]
    out = []
    for (t, x, y, Y), A in zip(pts, adj):
        dy = A - Y
        arrow = (dict(arrowstyle="-", lw=LW("ref") * 0.8, color=GREY["墨灰"], shrinkA=0.8, shrinkB=0.8, relpos=(0, 0.5))
                 if leader and abs(dy) > 0.5 * size else None)
        out.append(ax.annotate(t, xy=(x, y), xytext=(dx_pt, dy), textcoords="offset points", ha="left", va="center",
                               fontsize=size, color=INK, annotation_clip=False, arrowprops=arrow))
    if _register:
        _job(ax, end_labels, (ax, items), dict(dx_pt=dx_pt, size=size, leader=leader), out)
    return out


def keylabel(ax, x, y, text, color, kind="line", coords="axes fraction", size=None, ha="left"):
    """“色块/短线 + 黑字”的标注，替代彩色文字和图例框。kind = 'line' / 'patch' / 'dot' / 'band'。"""
    s = size or T("label")
    w, h = s * 1.3, s * 0.8
    da = DrawingArea(w, h, 0, 0)
    if kind == "patch":
        da.add_artist(Rectangle((0, h * 0.1), w * 0.8, h * 0.8, facecolor=color, edgecolor="none"))
    elif kind == "band":
        da.add_artist(Rectangle((0, h * 0.15), w, h * 0.7, facecolor=color, alpha=0.18, edgecolor="none"))
        da.add_artist(Line2D([0, w], [h / 2, h / 2], color=color, lw=LW("key"), solid_capstyle="butt"))
    elif kind == "dot":
        da.add_artist(Line2D([w / 2], [h / 2], marker="o", ms=3.2, color=color, lw=0))
    else:
        da.add_artist(Line2D([0, w], [h / 2, h / 2], color=color, lw=LW("key") * 1.2, solid_capstyle="butt"))
    ta = TextArea(text, textprops=dict(fontsize=s, color=INK))
    box = HPacker(children=[da, ta], align="center", pad=0, sep=2.5)
    ab = AnnotationBbox(box, (x, y), xycoords=coords, box_alignment=(0.0 if ha == "left" else 1.0, 0.5),
                        frameon=False, pad=0, annotation_clip=False)
    ax.add_artist(ab)
    return ab


def legend_row(target, items: dict, kind="line", loc=None, ncol=None, title=None, size=None):
    """无边框图例。target 是 ax（默认放在子图内左上角，记得留出空间）或 fig（放在整张图上方）。items = {名称: 颜色}。
    能直接标注（end_labels / keylabel / stack 自带标注）时优先直接标注，图例是第二选择。"""
    hs = []
    for c in items.values():
        if kind == "patch":
            hs.append(Patch(facecolor=c, edgecolor="none"))
        elif kind == "dot":
            hs.append(Line2D([], [], color=c, marker="o", lw=0, ms=3.2))
        else:
            hs.append(Line2D([], [], color=c, lw=LW("key") * 1.2))
    kw = dict(ncol=ncol or len(items), frameon=False, title=title, handlelength=1.1, columnspacing=1.2,
              borderaxespad=0.2)
    if size:
        kw["prop"] = {"size": size}
    if isinstance(target, mpl.figure.Figure):
        return target.legend(hs, list(items), loc=loc or "outside upper center", **kw)
    return target.legend(hs, list(items), loc=loc or "upper left", **kw)


def dot_whisker(ax, labels, est, lo, hi, focus=None, ref=None, value_fmt=None, values="all", color=None):
    """点 + 区间（横向），用于方法对比、系数、效应量。focus 内的行用主色，其余墨灰；ref 画参考虚线。
    value_fmt 给出时在区间右侧写数值；values='focus' 只写重点行。"""
    y = np.arange(len(labels))[::-1]
    if ref is not None:
        ax.axvline(ref, color=GREY["墨灰"], lw=LW("ref"), ls=(0, (2, 2)), zorder=0)
    for yi, l, e, a, b in zip(y, labels, est, lo, hi):
        isf = (focus is None) or (l in focus)
        c = (color or ROLE["ours"]) if (focus and isf) else (INK if focus is None else GREY["墨灰"])
        ax.plot([a, b], [yi, yi], color=c, lw=LW("interval") * (1.4 if focus and isf else 1.0), solid_capstyle="butt")
        ax.plot([e], [yi], "o", color=c, ms=3.6 if (focus and isf) else 3.0, zorder=3)
        if value_fmt and (values == "all" or (focus and isf)):
            ax.annotate(num(e, value_fmt), xy=(b, yi), xytext=(3, 0), textcoords="offset points", va="center",
                        fontsize=T("small"), color=INK, annotation_clip=False)
    ax.set_yticks(y); ax.set_yticklabels(labels)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    return ax


def bar_points(ax, groups, data, focus=None, colors=None, width=0.6, jitter=0.12, seed=0):
    """柱 = 均值，点 = 每个样本/随机种子。focus 组用主色，其余淡墨；点一律墨色。"""
    rng = np.random.default_rng(seed)
    for i, (g, d) in enumerate(zip(groups, data)):
        d = np.asarray(d, float)
        if colors and g in colors:
            c = colors[g]
        elif focus is not None:
            c = ROLE["ours"] if g in focus else GREY["淡墨"]
        else:
            c = ORDER[i % len(ORDER)]
        ax.bar(i, np.nanmean(d), width=width, color=c, linewidth=0, zorder=1)
        ax.scatter(i + rng.uniform(-jitter, jitter, d.size), d, s=4, color=INK, linewidths=0, zorder=3)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels(groups); ax.tick_params(axis="x", length=0)
    return ax


def box_points(ax, groups, data, colors=None, width=0.5, seed=0, s=3.0):
    """箱线（白底墨线，不画离群点）+ 全部原始数据点（上色、半透明）。"""
    rng = np.random.default_rng(seed)
    lw = LW("interval")
    ax.boxplot(data, positions=range(len(groups)), widths=width, showfliers=False, patch_artist=True,
               medianprops=dict(color=INK, lw=lw * 1.6), whiskerprops=dict(lw=lw, color=INK),
               capprops=dict(lw=0), boxprops=dict(lw=lw, edgecolor=INK, facecolor="white"))
    for i, d in enumerate(data):
        c = (colors or {}).get(groups[i]) or ORDER[i % len(ORDER)]
        ax.scatter(i + rng.uniform(-width * 0.32, width * 0.32, len(d)), d, s=s, color=c, alpha=0.7,
                   linewidths=0, zorder=3)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels(groups); ax.tick_params(axis="x", length=0)
    return ax


def heatmap(ax, M, xlabels, ylabels, cmap="qy_seq", vmin=None, vmax=None, fmt="{:.2f}", annotate=True,
            cbar_label=None, gap=True):
    """热图：单色相顺序色（有正负就用 qy_div 并让 0 居中），格子之间留白线，数值字自动黑/白。"""
    M = np.asarray(M, float)
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(xlabels))); ax.set_xticklabels(xlabels)
    ax.set_yticks(range(len(ylabels))); ax.set_yticklabels(ylabels)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    if gap:
        ax.set_xticks(np.arange(-0.5, M.shape[1]), minor=True); ax.set_yticks(np.arange(-0.5, M.shape[0]), minor=True)
        ax.grid(which="minor", color="white", lw=1.0); ax.tick_params(which="minor", length=0)
        ax.grid(which="major", visible=False)
    if annotate:
        norm = im.norm
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isfinite(M[i, j]):
                    r, g, b, _ = mpl.colormaps[cmap](norm(M[i, j])) if isinstance(cmap, str) else cmap(norm(M[i, j]))
                    dark = (0.2126 * r + 0.7152 * g + 0.0722 * b) < 0.45
                    ax.text(j, i, num(M[i, j], fmt), ha="center", va="center", fontsize=T("small"),
                            color="white" if dark else INK)
    cb = None
    if cbar_label is not None:
        cb = ax.figure.colorbar(im, ax=ax, fraction=0.045, pad=0.02, aspect=22)
        cb.outline.set_linewidth(0); cb.ax.tick_params(width=LW("axis"), length=2, labelsize=T("small"))
        cb.set_label(cbar_label, fontsize=T("label"))
        lo_, hi_ = im.norm.vmin, im.norm.vmax
        tk = MaxNLocator(nbins=4, steps=[1, 2, 5, 10]).tick_values(lo_, hi_)
        tk = tk[(tk >= lo_ - 1e-9) & (tk <= hi_ + 1e-9)]
        cb.set_ticks(tk); tick_format(cb.ax, "y" if cb.orientation == "vertical" else "x", tk)
    return im, cb


def stack(ax, x, layers: dict, colors: dict, label=True, callouts=True, ylim=None, yticks=4, size=None, edge=0.08):
    """堆叠面积（能源构成、成本拆分）。label=True 时把名字直接写在每层里（整段文字都落在这一层内才写，
    并避开已写的文字）；写不下的层在堆叠上方写名字、用细引线指过去（callouts=True）；
    还放不下的，自动在堆叠较低的一侧加一个无边框图例。版面定下来后（headings/save）会按最终尺寸重排一次。"""
    x = np.asarray(x, float)
    names = list(layers)
    Y = [np.asarray(layers[k], float) for k in names]
    ax.stackplot(x, *Y, colors=[colors[k] for k in names], linewidth=0, zorder=1)
    top = np.sum(Y, axis=0)
    if ylim is not None:
        ax.set_ylim(*ylim)
    elif yticks:
        nice_axis(ax, "y", 0.0, float(np.nanmax(top)), n=yticks)
    if not label:
        return names
    arts = _stack_labels(ax, x, names, Y, colors, callouts=callouts, size=size, edge=edge)
    return list(getattr(ax, "_qy_stack_left", []))


def _stack_labels(ax, x, names, Y, colors, callouts=True, size=None, edge=0.08, _register=True):
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    s_ = size or T("small")
    (y0, y1), (x0, x1) = ax.get_ylim(), ax.get_xlim()
    bb = ax.get_window_extent()
    py = (y1 - y0) / (bb.height * 72 / fig.dpi)            # 1 pt 对应的 y 数据量
    px = (x1 - x0) / (bb.width * 72 / fig.dpi)             # 1 pt 对应的 x 数据量
    h = s_ * 1.15 * py
    mid = (x[0] + x[-1]) / 2
    base, missed, placed, arts = np.zeros_like(x), [], [], []
    inv = ax.transData.inverted()
    mine = {id(a) for job in getattr(ax, "_qy_jobs", []) if job["func"] is _stack_labels for a in job["artists"]}
    for t_ in ax.texts:                                  # 已有的文字（如 region 标签）也要避开
        if id(t_) in mine:
            continue
        e = mpl.text.Text.get_window_extent(t_, renderer=r)
        (xa_, ya_), (xb_, yb_) = inv.transform([(e.x0, e.y0), (e.x1, e.y1)])
        placed.append((min(xa_, xb_), max(xa_, xb_), min(ya_, yb_), max(ya_, yb_)))
    for k, v in zip(names, Y):
        tt = ax.text(0, 0, k, fontsize=s_); w = tt.get_window_extent(r).width * 72 / fig.dpi * 1.15 * px; tt.remove()
        lo_b, hi_b = base, base + np.nan_to_num(v)
        best = None
        for i in range(len(x)):
            xa, xb = x[i] - w / 2, x[i] + w / 2
            if xa < x[0] + edge * (x[-1] - x[0]) * 0.3 or xb > x[-1] - edge * (x[-1] - x[0]) * 0.3:
                continue
            m = (x >= xa) & (x <= xb)
            if not m.any():
                continue
            bot, topv = lo_b[m].max(), hi_b[m].min()       # 文字下方/上方在整段宽度内都要落在这一层里
            slack = (topv - bot) - h
            if slack < 0:
                continue
            yc = (bot + topv) / 2
            box = (xa, xb, yc - h / 2, yc + h / 2)
            if any(not (box[1] < p[0] or box[0] > p[1] or box[3] < p[2] or box[2] > p[3]) for p in placed):
                continue
            score = slack / (y1 - y0) - 0.15 * abs(x[i] - mid) / (x[-1] - x[0])
            if best is None or score > best[0]:
                best = (score, x[i], yc, box)
        if best is None:
            missed.append((k, v, lo_b, hi_b, w))
        else:
            rr, gg, bb_ = mpl.colors.to_rgb(colors[k])
            dark = (0.2126 * rr + 0.7152 * gg + 0.0722 * bb_) < 0.35
            arts.append(ax.text(best[1], best[2], k, ha="center", va="center", fontsize=s_,
                                color="white" if dark else INK, zorder=4))
            placed.append(best[3])
        base = hi_b
    # 面积太窄写不下的层：在堆叠顶上方写名字，用细引线指到这一层最厚处
    left = []
    n_e = max(1, int(len(x) * edge))
    for k, v, lo_b, hi_b, w in missed:
        if not callouts:
            left.append(k); continue
        th = np.nan_to_num(v)
        above = base - hi_b                              # 这一层上面还压着多少别的层
        ok_i = [i for i in range(n_e, len(x) - n_e) if th[i] > 0 and above[i] < 2 * h]
        if not ok_i:                                     # 引线要穿过别的层才能出来 → 不用引线，改用图例
            left.append(k); continue
        sc = [th[i] / (th.max() + 1e-12) - 0.6 * (base[i] - base.min()) / (np.ptp(base) + 1e-12) for i in ok_i]
        i = ok_i[int(np.argmax(sc))]
        xc, yc = x[i], lo_b[i] + th[i] / 2
        span = (x >= xc - w / 2) & (x <= xc + w / 2)
        hb = h * 1.35                                   # 文字框实际高度（含上下留白）
        yt, ok = base[span].max() + 2.5 * h, False
        for _ in range(12):
            box = (xc - w / 2, xc + w / 2, yt - hb / 2, yt + hb / 2)
            if not any(not (box[1] < p[0] or box[0] > p[1] or box[3] < p[2] or box[2] > p[3]) for p in placed):
                ok = True
                break
            yt += 1.1 * hb
        if not ok or yt + hb / 2 > y1:
            left.append(k); continue
        arts.append(ax.annotate(k, xy=(xc, yc), xytext=(xc, yt), textcoords="data", ha="center", va="center",
                                fontsize=s_, color=INK, zorder=5, annotation_clip=False,
                                arrowprops=dict(arrowstyle="-", lw=LW("ref") * 0.8, color=INK, shrinkA=1.5, shrinkB=0)))
        placed.append((xc - w / 2, xc + w / 2, yt - hb / 2, yt + hb / 2))
    ax._qy_stack_left = left
    if left:                                             # 实在标不下的层：放一个无边框图例，选压住数据和文字最少的位置
        others = [mpl.text.Text.get_window_extent(t_, renderer=r) for t_ in ax.texts]
        top_disp = ax.transData.transform(np.column_stack([x, base]))
        best_leg = None
        for loc in ("upper left", "upper right", "upper center", "center left", "center right"):
            leg = legend_row(ax, {k: colors[k] for k in left}, kind="patch", loc=loc, ncol=1, size=s_)
            fig.canvas.draw()
            e = leg.get_window_extent(r)
            cover = 20 * sum(max(0.0, min(e.x1, o.x1) - max(e.x0, o.x0)) * max(0.0, min(e.y1, o.y1) - max(e.y0, o.y0))
                             for o in others)           # 压住文字比压住数据更糟
            inx = (top_disp[:, 0] >= e.x0) & (top_disp[:, 0] <= e.x1)
            cover += float(np.clip(top_disp[inx, 1] - e.y0, 0, e.height).sum()) * (e.width / max(inx.sum(), 1))
            leg.remove()
            if best_leg is None or cover < best_leg[0]:
                best_leg = (cover, loc)
        arts.append(legend_row(ax, {k: colors[k] for k in left}, kind="patch", loc=best_leg[1], ncol=1, size=s_))
    if _register:
        _job(ax, _stack_labels, (ax, x, names, Y, colors), dict(callouts=callouts, size=size, edge=edge), arts)
    return arts


def callout(ax, x, y0, y1, text, side="right", color=INK):
    """竖向括号 + 数字，标出关键差值（如 “−23%”）。"""
    ax.plot([x, x], [y0, y1], color=color, lw=LW("ref"), solid_capstyle="butt", zorder=4)
    ax.plot([x, x], [y0, y1], lw=0, marker="_", ms=3, mew=LW("ref"), color=color, zorder=4)
    ax.annotate(text, xy=(x, (y0 + y1) / 2), xytext=(3 if side == "right" else -3, 0), textcoords="offset points",
                ha="left" if side == "right" else "right", va="center", fontsize=T("label"), color=INK,
                fontweight="bold", annotation_clip=False)


def region(ax, x0, x1, label=None):
    """宣纸灰标出一个时段或区间（干旱事件、测试期），不用彩色底。"""
    ax.axvspan(x0, x1, color=GREY["宣纸"], lw=0, zorder=0)
    if label:
        ax.text((x0 + x1) / 2, 0.98, label, transform=blended_transform_factory(ax.transData, ax.transAxes),
                ha="center", va="top", fontsize=T("small"), color=GREY["墨"])


def refline(ax, y=None, x=None, label=None, label_pos=0.98):
    """参考线（0、1:1、气候态等）：墨灰细虚线。"""
    if y is not None:
        ax.axhline(y, color=GREY["墨灰"], lw=LW("ref"), ls=(0, (2, 2)), zorder=0.5)
        if label:
            ax.text(label_pos, y, label, transform=blended_transform_factory(ax.transAxes, ax.transData),
                    ha="right", va="bottom", fontsize=T("small"), color=GREY["墨"])
    if x is not None:
        ax.axvline(x, color=GREY["墨灰"], lw=LW("ref"), ls=(0, (2, 2)), zorder=0.5)
        if label:
            ax.text(x, label_pos, " " + label, transform=blended_transform_factory(ax.transData, ax.transAxes),
                    ha="left", va="top", fontsize=T("small"), color=GREY["墨"])


def note(ax, text, loc="lower right"):
    """小字说明（样本量、数据期、“区间为 95% CI”等），墨色小字，放在子图角落。"""
    pos = {"lower right": (0.99, 0.02, "right", "bottom"), "lower left": (0.01, 0.02, "left", "bottom"),
           "upper right": (0.99, 0.98, "right", "top"), "upper left": (0.01, 0.98, "left", "top")}[loc]
    return ax.text(pos[0], pos[1], text, transform=ax.transAxes, ha=pos[2], va=pos[3], fontsize=T("small"),
                   color=GREY["墨"])


def headings(fig, axd, titles: dict | None = None, labels=None):
    """面板标号（粗体）+ 短标题（常规体），排成“a  标题”。axd 可以是 template() 返回的 dict 或 axes 列表。
    标题写这个面板的结论（一句话、句首大写、不加句号），不要只重复坐标轴名称。
    放在最后一步（save 之前）调用：它会冻结版面，之后再加的元素不会自动排版。"""
    if isinstance(axd, dict):
        keys = sorted(axd)
        axes = [axd[k] for k in keys]
    else:
        axes = list(np.atleast_1d(axd).ravel())
        keys = list("abcdefghijklmnopqrstuvwxyz"[: len(axes)])
    for k, a in zip(keys, axes):
        t = (titles or {}).get(k)
        if t:
            a.set_title(t, loc="left", fontsize=T("title"), fontweight="normal", color=INK,
                        pad=max(3.0, 0.5 * T("small") + 0.2 * T("title")))   # 标题左移后不压到最上面的刻度字
    # 先让 constrained layout 排最后一次，冻结版面，并按最终版面重排自动标注；之后放字母、挪标题都不会再引起重排
    finalize(fig)
    marks = label_panels(fig, axes, labels=labels or keys, size=T("panel"))
    # 标题紧跟在面板字母后面（“a  标题”），不管 y 轴刻度字有多长
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    gap = T("panel") * 0.55 / 72 * fig.dpi
    for m, a in zip(marks, [a for a, l in zip(axes, labels or keys) if l]):
        lt = a._left_title
        if lt.get_text():
            shift = (m.get_window_extent(r).x1 + gap) - lt.get_window_extent(r).x0
            if abs(shift) > 0.5:
                lt.set_transform(lt.get_transform() + mpl.transforms.ScaledTranslation(shift / fig.dpi, 0,
                                                                                      fig.dpi_scale_trans))
    return marks


# ---------------------------------------------------------------------------
# 6. 导出：PDF + PNG + source data（“源”）+ 体检
# ---------------------------------------------------------------------------
def save(fig, path, source=None, formats=("pdf", "png"), dpi=600):
    """导出并体检。source 可以是 DataFrame，或 {工作表名: DataFrame/dict}；写成 <图名>_source_data.xlsx
    （没装 openpyxl 时改写成同名前缀的多个 CSV）。"""
    path = Path(path)
    if fig.get_layout_engine() is not None or any(getattr(a, "_qy_jobs", None) for a in fig.axes):
        if fig.get_layout_engine() is not None:
            finalize(fig)
    issues = _tf_save(fig, path, formats=formats, dpi=dpi)
    if source is not None:
        import pandas as pd
        sheets = source if isinstance(source, dict) else {"data": source}
        sheets = {str(k)[:31]: (v if isinstance(v, pd.DataFrame) else pd.DataFrame(v)) for k, v in sheets.items()}
        try:
            import openpyxl  # noqa: F401
            out = path.with_name(path.stem + "_source_data.xlsx")
            with pd.ExcelWriter(out) as w:
                for k, v in sheets.items():
                    v.to_excel(w, sheet_name=k, index=False)
            print(f"[清源] source data → {out.name}")
        except ImportError:
            for k, v in sheets.items():
                v.to_csv(path.with_name(f"{path.stem}_source_data_{k}.csv"), index=False)
            print(f"[清源] source data → {path.stem}_source_data_*.csv（未装 openpyxl，改存 CSV）")
    return issues


def palette_table():
    """打印色板（名称、色值、用途）。"""
    use_for = {"黛蓝": "我们的方法 / 关键结果", "赭石": "关键对比的另一方、缺口、风险", "石青": "第三类",
               "藤黄": "第四类（只做填充）", "花青": "第五类 / 黛蓝的浅色伙伴", "青莲": "第六类"}
    for k, v in PIGMENT.items():
        print(f"{k}  {v}  {use_for[k]}")
    for k, v in GREY.items():
        print(f"{k}  {v}")
