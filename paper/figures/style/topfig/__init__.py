"""topfig —— 按 Nature / Science / Cell 正式出版规格出图的 matplotlib 小工具。

设计原则（来自三家官方作图规范 + 对已发表图的实测，详见 ../作图规范.md）:
  1. 直接按最终印刷尺寸出图（毫米），出图后不再缩放，字号就是印刷字号。
  2. 字体 Arial/Helvetica；Nature 正文 5–7 pt，面板标号 8 pt 粗体小写 a b c；
     Science 面板标号大写粗体；Cell 大写粗体，正文 6–8 pt。
  3. 线宽 0.25–1 pt；无背景网格；只保留左、下坐标轴；刻度朝外。
  4. 色盲友好配色；文字一律黑/深灰，不用彩色字（用色块或线段做图例）。
  5. 导出矢量 PDF（字体 TrueType 42 嵌入、可编辑），同时导出 600 dpi PNG 预览。

最常用的写法:
    import topfig as tf
    tf.use("nature")
    fig, axs = tf.subplots(2, 3, width="double", height_mm=95)
    ...画图...
    tf.label_panels(fig, axs)          # a b c ...
    tf.save(fig, "Fig1")               # Fig1.pdf + Fig1.png，并打印规范体检结果
"""
from __future__ import annotations

import math
import re
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib.transforms import ScaledTranslation

from .palettes import OKABE_ITO, OKABE_ITO_ORDERED, NATURE_RB, GREYS, SEQUENTIAL, DIVERGING, cvd_report  # noqa: F401

MM = 1 / 25.4  # 毫米 → 英寸

# ---------------------------------------------------------------------------
# 期刊规格（数值来源：Nature research figure guide；Science 作者须知与 figure prep guide；
# Cell Press figure guidelines。抓取日期 2026-11-18）
# ---------------------------------------------------------------------------
JOURNALS = {
    "nature": dict(
        widths={"single": 89, "onehalf": 120, "double": 183}, max_height=170,
        font_min=5.0, font_max=7.0, base=6.0, panel_size=8.0, panel_case="lower",
        line_min=0.25, line_max=1.0, note="Nature 及 Nature 子刊（Nat Commun、NMI、NCC 等）",
    ),
    "science": dict(
        widths={"single": 57, "onehalf": 121, "double": 184}, max_height=230,
        font_min=6.0, font_max=9.0, base=7.0, panel_size=9.0, panel_case="upper",
        line_min=0.5, line_max=1.5, note="Science / Science Advances（Sci Adv 指南：轴标签 8 pt，面板标号 9 pt 粗体）",
    ),
    "cell": dict(
        widths={"single": 85, "onehalf": 114, "double": 174}, max_height=225,
        font_min=6.0, font_max=8.0, base=7.0, panel_size=9.0, panel_case="upper",
        line_min=0.5, line_max=1.5, note="Cell 及双栏 Cell Press 期刊（Cell Reports、One Earth 等）",
    ),
    "cellpress_1col": dict(
        widths={"single": 112, "onehalf": 112, "double": 172}, max_height=225,
        font_min=6.0, font_max=8.0, base=7.0, panel_size=9.0, panel_case="upper",
        line_min=0.5, line_max=1.5, note="单栏版式 Cell Press 期刊（Joule、Chem、Matter、Cell Rep Phys Sci、Med）",
    ),
}
JOURNALS["elsevier"] = dict(
    # Elsevier artwork sizing：单栏 90 mm、1.5 栏 140 mm、双栏 190 mm；图中正文 7 pt，下标不小于 6 pt
    widths={"single": 90, "onehalf": 140, "double": 190}, max_height=240,
    font_min=6.0, font_max=9.0, base=8.0, panel_size=10.0, panel_case="lower",
    line_min=0.5, line_max=1.5, note="Elsevier 期刊（Journal of Energy Storage、Renewable Energy、Applied Energy 等）",
)
JOURNALS["ieee"] = dict(
    # IEEE Transactions：单栏 3.5 in（88.9 mm）、双栏 7.16 in（181.9 mm）；图中文字约 8–10 pt
    widths={"single": 88.9, "onehalf": 120, "double": 181.9}, max_height=230,
    font_min=8.0, font_max=10.0, base=9.0, panel_size=10.0, panel_case="lower",
    line_min=0.5, line_max=1.5, note="IEEE Transactions / Journals（TKDE、TPAMI、TPWRS 等）",
)
JOURNALS["natcomms"] = JOURNALS["nature"]
JOURNALS["nmi"] = JOURNALS["nature"]
JOURNALS["sciadv"] = JOURNALS["science"]
JOURNALS["jes"] = JOURNALS["elsevier"]
JOURNALS["renewable_energy"] = JOURNALS["elsevier"]
JOURNALS["tkde"] = JOURNALS["ieee"]

_STATE = {"journal": "nature"}

SANS = ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "TeX Gyre Heros", "DejaVu Sans"]


def _first_font(names):
    """返回本机第一个装了的字体名（Mac 上是 Arial；Linux 上通常是 Liberation Sans）。"""
    from matplotlib import font_manager as fm
    have = {f.name for f in fm.fontManager.ttflist}
    for n in names:
        if n in have:
            return n
    return "DejaVu Sans"


def use(journal: str = "nature", base: float | None = None):
    """把 matplotlib 设成指定期刊的出版规格。base 为主字号（pt），默认取期刊推荐值。"""
    j = JOURNALS[journal]
    _STATE["journal"] = journal
    b = base or j["base"]
    sans = _first_font(SANS)
    small = max(j["font_min"], b - 1)
    lw = 0.5 if journal in ("nature", "natcomms", "nmi") else 0.6
    mpl.rcParams.update({
        # 字体
        "font.family": "sans-serif",
        "font.sans-serif": SANS,
        "font.size": b,
        "axes.titlesize": b,
        "axes.titleweight": "normal",
        "axes.labelsize": b,
        "xtick.labelsize": small,
        "ytick.labelsize": small,
        "legend.fontsize": small,
        "legend.title_fontsize": small,
        "figure.titlesize": b + 1,
        "mathtext.fontset": "custom",
        "mathtext.rm": sans,
        "mathtext.it": sans + ":italic",
        "mathtext.bf": sans + ":bold",
        "mathtext.sf": sans,
        "mathtext.cal": sans,
        "mathtext.default": "regular",
        "axes.unicode_minus": True,
        # 线与坐标轴
        "axes.linewidth": lw,
        "axes.edgecolor": "#000000",
        "axes.labelcolor": "#000000",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "axes.axisbelow": True,
        "axes.labelpad": 2.0,
        "axes.titlepad": 3.0,
        "axes.xmargin": 0.02,
        "axes.ymargin": 0.04,
        "axes.prop_cycle": mpl.cycler(color=OKABE_ITO_ORDERED),
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "xtick.major.width": lw,
        "ytick.major.width": lw,
        "xtick.minor.width": lw * 0.8,
        "ytick.minor.width": lw * 0.8,
        "xtick.major.pad": 1.5,
        "ytick.major.pad": 1.5,
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "lines.linewidth": 0.9,
        "lines.markersize": 3.0,
        "lines.markeredgewidth": 0.0,
        "patch.linewidth": lw,
        "hatch.linewidth": lw,
        "errorbar.capsize": 0.0,
        "boxplot.flierprops.markersize": 2.0,
        "boxplot.boxprops.linewidth": lw,
        "boxplot.whiskerprops.linewidth": lw,
        "boxplot.capprops.linewidth": lw,
        "boxplot.medianprops.linewidth": lw * 1.6,
        "boxplot.medianprops.color": "#000000",
        "scatter.edgecolors": "none",
        # 图例
        "legend.frameon": False,
        "legend.handlelength": 1.2,
        "legend.handleheight": 0.7,
        "legend.handletextpad": 0.4,
        "legend.columnspacing": 1.0,
        "legend.labelspacing": 0.3,
        "legend.borderaxespad": 0.2,
        "legend.borderpad": 0.2,
        # 导出
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "savefig.bbox": None,
        "savefig.pad_inches": 0.0,
        "savefig.transparent": False,
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "image.cmap": "viridis",
        "figure.constrained_layout.use": False,
    })
    return j


def width_in(width="double", journal: str | None = None) -> float:
    """'single' / 'onehalf' / 'double' 或毫米数 → 英寸。"""
    j = JOURNALS[journal or _STATE["journal"]]
    mm = j["widths"][width] if isinstance(width, str) else float(width)
    return mm * MM


def subplots(nrows=1, ncols=1, width="double", height_mm=None, aspect=None, journal=None,
             constrained=True, w_pad_mm=1.5, h_pad_mm=1.5, **kw):
    """按毫米尺寸建图。height_mm 不给时用 aspect（高/宽）或 0.62×宽。"""
    j = JOURNALS[journal or _STATE["journal"]]
    w = width_in(width, journal)
    h = height_mm * MM if height_mm else w * (aspect if aspect else 0.62 * nrows / max(ncols, 1) * min(ncols, 2))
    if h / MM > j["max_height"] + 0.5:
        warnings.warn(f"图高 {h / MM:.0f} mm 超过该期刊上限 {j['max_height']} mm")
    fig, axs = plt.subplots(nrows, ncols, figsize=(w, h), layout="constrained" if constrained else None, **kw)
    if constrained:
        fig.get_layout_engine().set(w_pad=w_pad_mm * MM, h_pad=h_pad_mm * MM, wspace=0.02, hspace=0.02)
    return fig, axs


def figure(width="double", height_mm=60, journal=None, constrained=True, **kw):
    """建空白图，配合 fig.add_gridspec / subplot_mosaic 自由排版。"""
    w = width_in(width, journal)
    fig = plt.figure(figsize=(w, height_mm * MM), layout="constrained" if constrained else None, **kw)
    if constrained:
        fig.get_layout_engine().set(w_pad=1.5 * MM, h_pad=1.5 * MM, wspace=0.02, hspace=0.02)
    return fig


# ---------------------------------------------------------------------------
# 面板标号
# ---------------------------------------------------------------------------
def label_panels(fig, axes, labels=None, journal=None, dx_pt=0.0, dy_pt=0.0, align="tight", size=None, title_gap_pt=4.0):
    """在每个子图左上角写粗体面板标号（Nature: a b c；Science/Cell: A B C）。
    标号的顶端与子图（含标题）顶端对齐；align='tight' 时与该子图含 y 轴标签的最左侧对齐。
    如果子图有左对齐标题（ax.set_title(..., loc='left')），标题会自动右移，排成“a  标题”的样式。"""
    j = JOURNALS[journal or _STATE["journal"]]
    axes = list(axes.flat) if hasattr(axes, "flat") else list(axes)
    if labels is None:
        labels = "abcdefghijklmnopqrstuvwxyz"[: len(axes)]
    if j["panel_case"] == "upper":
        labels = [l.upper() if l else l for l in labels]
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    fw, fh = fig.bbox.width, fig.bbox.height
    out = []
    for ax, lab in zip(axes, labels):
        if not lab:
            continue
        tb = ax.get_tightbbox(r)
        pos = ax.get_window_extent(r)
        x = (tb.x0 if align == "tight" else pos.x0) / fw
        top = max(pos.y1, ax.title.get_window_extent(r).y1 if ax.title.get_text() else 0,
                  ax._left_title.get_window_extent(r).y1 if ax._left_title.get_text() else 0)
        y = min(top, fh - 1) / fh
        t = fig.text(x, y, lab, fontsize=size or j["panel_size"], fontweight="bold", ha="left", va="top",
                     transform=fig.transFigure + ScaledTranslation(dx_pt / 72, dy_pt / 72, fig.dpi_scale_trans))
        out.append(t)
        lt = ax._left_title
        if lt.get_text():
            fig.canvas.draw()
            lw = t.get_window_extent(r)
            tl = lt.get_window_extent(r)
            shift = max(0.0, lw.x1 + title_gap_pt / 72 * fig.dpi - tl.x0)
            if shift > 0:
                lt.set_transform(lt.get_transform() + ScaledTranslation(shift / fig.dpi, 0, fig.dpi_scale_trans))
    return out


# ---------------------------------------------------------------------------
# 常用小工具
# ---------------------------------------------------------------------------
def despine(ax, left=True, bottom=True, offset_pt=0):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_visible(left)
    ax.spines["bottom"].set_visible(bottom)
    if offset_pt:
        for s in ("left", "bottom"):
            ax.spines[s].set_position(("outward", offset_pt))
    if not left:
        ax.tick_params(axis="y", left=False)
    if not bottom:
        ax.tick_params(axis="x", bottom=False)


def thousands(n) -> str:
    """3649 → '3,649'（Nature 用逗号千分位）。"""
    return f"{int(round(n)):,}"


def n_label(n, symbol="N") -> str:
    """样本量文字：斜体 N/n + 千分位，例如 'N = 3,649'。"""
    return rf"$\it{{{symbol}}}$ = {thousands(n)}"


def unit(expr: str) -> str:
    """把 'm^2 s^-2' 这样的单位写成上标形式 'm$^{2}$ s$^{−2}$'。"""
    def rep(m):
        e = m.group(2).replace("-", "−")
        return f"{m.group(1)}$^{{{e}}}$"
    return re.sub(r"([A-Za-z°%]+)\^(-?\d+)", rep, expr)


def keyline_legend(ax, handles, labels, loc="upper center", ncol=None, bbox=(0.5, 1.02), **kw):
    """图外上方的横向图例（Nature 常见放法）。"""
    return ax.legend(handles, labels, loc="lower center" if loc == "upper center" else loc, bbox_to_anchor=bbox,
                     ncol=ncol or len(labels), frameon=False, **kw)


def end_label(ax, x, y, text, color="#000000", dx_pt=3, va="center", key=True, keycolor=None, size=None):
    """在曲线末端写黑色标签（可在前面放一小段同色线作为“keyline”）。"""
    tr = ax.transData + ScaledTranslation(dx_pt / 72, 0, ax.figure.dpi_scale_trans)
    ax.text(x, y, text, color=color, va=va, ha="left", transform=tr, fontsize=size or mpl.rcParams["legend.fontsize"],
            clip_on=False)


def band(ax, x, lo, hi, color, alpha=0.18, **kw):
    """不确定性带（无描边）。"""
    return ax.fill_between(x, lo, hi, color=color, alpha=alpha, linewidth=0, **kw)


def thin_colorbar(fig, mappable, ax, label=None, orientation="vertical", size="3%", pad=0.02, ticks=None):
    cb = fig.colorbar(mappable, ax=ax, orientation=orientation, fraction=0.035 if orientation == "vertical" else 0.05,
                      pad=pad, aspect=30, ticks=ticks)
    cb.outline.set_linewidth(mpl.rcParams["axes.linewidth"])
    cb.ax.tick_params(width=mpl.rcParams["axes.linewidth"], length=2)
    if label:
        cb.set_label(label)
    return cb



def tidy_ticks(ax, axis="y", n=3, include_zero=False, pad_frac=0.0):
    """像 Nature 美编那样：只留 3 个左右“整”刻度，并把坐标范围扩到刻度上（坐标轴两端落在整数刻度上）。"""
    import numpy as np
    from matplotlib.ticker import MaxNLocator
    lo, hi = (ax.get_ylim() if axis == "y" else ax.get_xlim())
    data = []
    for ln in ax.get_lines():
        d = ln.get_ydata() if axis == "y" else ln.get_xdata()
        try:
            d = np.asarray(d, dtype=float)
            data.append(d[np.isfinite(d)])
        except Exception:
            pass
    if data and sum(len(d) for d in data):
        allv = np.concatenate(data); lo, hi = float(allv.min()), float(allv.max())
    if include_zero:
        lo = min(lo, 0.0)
    loc = MaxNLocator(nbins=n, steps=[1, 2, 2.5, 5, 10], min_n_ticks=2)
    ticks = loc.tick_values(lo, hi)
    step = ticks[1] - ticks[0]
    t0 = math.floor(lo / step + 1e-9) * step
    t1 = math.ceil(hi / step - 1e-9) * step
    ticks = np.arange(t0, t1 + step / 2, step)
    if len(ticks) > n + 1:
        step *= 2
        t0 = math.floor(lo / step + 1e-9) * step; t1 = math.ceil(hi / step - 1e-9) * step
        ticks = np.arange(t0, t1 + step / 2, step)
    rng = (ticks[0] - pad_frac * step, ticks[-1] + pad_frac * step)
    if axis == "y":
        ax.set_ylim(*rng); ax.set_yticks(ticks)
    else:
        ax.set_xlim(*rng); ax.set_xticks(ticks)
    return ticks


# ---------------------------------------------------------------------------
# 导出 + 体检
# ---------------------------------------------------------------------------
def save(fig, path, formats=("pdf", "png"), dpi=600, check_journal=True, quiet=False):
    """导出矢量 PDF（字体可编辑）+ PNG 预览，并打印规范体检结果。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for f in formats:
        fig.savefig(path.with_suffix("." + f), dpi=dpi)
    issues = check(fig) if check_journal else []
    if not quiet:
        print(f"[topfig] 已保存 {path.name}.{{{','.join(formats)}}}；" + ("体检通过" if not issues else f"体检发现 {len(issues)} 处问题:"))
        for i in issues:
            print("   -", i)
    return issues


def _is_black_like(c) -> bool:
    r, g, b, a = mcolors.to_rgba(c)
    return max(r, g, b) < 0.35 and (max(r, g, b) - min(r, g, b)) < 0.08


def check(fig, journal=None, verbose=False):
    """按期刊规格检查一张图：尺寸、字号、字体、彩色文字、线宽、网格线、配色色盲区分度。返回问题列表（中文）。"""
    j = JOURNALS[journal or _STATE["journal"]]
    issues = []
    wmm, hmm = fig.get_figwidth() / MM, fig.get_figheight() / MM
    if not any(abs(wmm - w) < 1.5 for w in j["widths"].values()) and wmm > max(j["widths"].values()) * 0.5:
        issues.append(f"图宽 {wmm:.0f} mm，不是期刊标准栏宽 {sorted(set(j['widths'].values()))} mm 之一")
    if hmm > j["max_height"] + 0.5:
        issues.append(f"图高 {hmm:.0f} mm 超过上限 {j['max_height']} mm")
    fig.canvas.draw()
    small, big, fams, colored = [], [], set(), []
    for t in fig.findobj(mpl.text.Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        s = t.get_fontsize()
        is_panel = t.get_fontweight() in ("bold", 700) and len(t.get_text().strip()) <= 2
        if s < j["font_min"] - 0.05:
            small.append((t.get_text()[:20], s))
        elif s > j["font_max"] + 0.05 and not (is_panel and s <= j["panel_size"] + 0.6):
            big.append((t.get_text()[:20], s))
        fams.add(mpl.font_manager.FontProperties(family=t.get_fontfamily()).get_name() if False else t.get_fontname())
        if not _is_black_like(t.get_color()) and mcolors.to_rgba(t.get_color())[:3] != (1.0, 1.0, 1.0):
            colored.append(t.get_text()[:20])
    if small:
        issues.append(f"{len(small)} 处文字小于 {j['font_min']} pt，例如 {small[:3]}")
    if big:
        issues.append(f"{len(big)} 处文字大于 {j['font_max']} pt（面板标号除外），例如 {big[:3]}")
    bad_f = [f for f in fams if not re.search(r"Arial|Helvetica|Liberation Sans|Nimbus Sans|TeX Gyre Heros", f)]
    if bad_f:
        issues.append(f"使用了非 Arial/Helvetica 字体: {bad_f}")
    if colored:
        issues.append(f"{len(colored)} 处彩色文字（Nature 建议文字用黑色，颜色交给色块/线段）: {colored[:4]}")
    thin, thick = [], []
    for ln in fig.findobj(mpl.lines.Line2D):
        if not ln.get_visible() or ln.get_linestyle() in ("None", "none", "") or ln.get_linewidth() == 0:
            continue
        lw = ln.get_linewidth()
        if lw < j["line_min"] - 1e-6:
            thin.append(round(lw, 2))
        elif lw > j["line_max"] * 1.6:
            thick.append(round(lw, 2))
    if thin:
        issues.append(f"{len(thin)} 条线细于 {j['line_min']} pt（印刷可能断线）: {sorted(set(thin))[:5]}")
    if thick:
        issues.append(f"{len(thick)} 条线明显粗于 {j['line_max']} pt: {sorted(set(thick))[:5]}")
    grid_axes = 0
    for ax in fig.axes:
        gl = [g for g in ax.get_xgridlines() + ax.get_ygridlines() if g.get_visible()]
        if gl:
            grid_axes += 1
    if grid_axes:
        issues.append(f"{grid_axes} 个子图开着背景网格线（Nature 指南要求避免）")
    ov = _text_overlaps(fig)
    if ov:
        issues.append(f"{len(ov)} 处文字互相重叠，例如 {ov[:3]}")
    cols = _data_colors(fig)
    if len(cols) >= 2:
        rep = cvd_report(cols)
        if rep["worst_cvd"] < 6:
            issues.append(f"配色在色盲模拟下最接近的一对 {rep['worst_pair']} 色差 ΔE={rep['worst_cvd']:.1f}（<6，难以区分）")
    if verbose:
        print(f"尺寸 {wmm:.1f}×{hmm:.1f} mm；字体 {sorted(fams)}；数据颜色 {cols}")
    return issues


def _text_overlaps(fig, tol_px=0.5):
    """找出画出来的文字之间的重叠（刻度字、标签、标题、标注、面板标号），返回 [(文字1, 文字2), ...]。
    只看文字和文字，不看文字压在数据上的情况。"""
    import numpy as np
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    tick_ids, drawn = set(), []
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            eps = abs(hi - lo) * 1e-6 if np.isfinite(hi - lo) else 0.0
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                for lab in (tick.label1, tick.label2):
                    tick_ids.add(id(lab))
                    loc = tick.get_loc()
                    if (ax.axison and axis.get_visible() and lab.get_visible() and lab.get_text().strip()
                            and loc is not None and lo - eps <= loc <= hi + eps):
                        drawn.append(lab)
    texts = [t for t in fig.findobj(mpl.text.Text)
             if id(t) not in tick_ids and t.get_visible() and t.get_text().strip()] + drawn
    boxes = []
    for t in texts:
        try:
            bb = mpl.text.Text.get_window_extent(t, renderer=r)    # 只算文字本身，不含标注的引线
        except Exception:
            continue
        if bb.width > 1 and bb.height > 1 and np.all(np.isfinite([bb.x0, bb.y0, bb.x1, bb.y1])):
            boxes.append((t.get_text().strip()[:16], bb))
    out = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            w = min(a.x1, b.x1) - max(a.x0, b.x0)
            h = min(a.y1, b.y1) - max(a.y0, b.y0)
            if w > tol_px * fig.dpi / 72 and h > tol_px * fig.dpi / 72:
                out.append((boxes[i][0], boxes[j][0]))
    return out


def _data_colors(fig, max_n=12):
    """收集图中用于区分数据的颜色（线、散点、柱），忽略黑白灰。"""
    seen = []
    def add(c):
        try:
            r, g, b, a = mcolors.to_rgba(c)
        except Exception:
            return
        if a < 0.3:
            return
        if max(r, g, b) - min(r, g, b) < 0.08:  # 灰度
            return
        h = mcolors.to_hex((r, g, b))
        if h not in seen:
            seen.append(h)
    for ax in fig.axes:
        for ln in ax.get_lines():
            if ln.get_visible():
                add(ln.get_color())
        for coll in ax.collections:
            if isinstance(coll, mpl.collections.PathCollection) and coll.get_array() is None:
                fc = coll.get_facecolor()
                if len(fc) and len(fc) <= 3:
                    add(fc[0])
        for p in ax.patches:
            if p.get_visible() and p.get_fill():
                add(p.get_facecolor())
    return seen[:max_n]
