"""配色与色盲检查。

OKABE_ITO：Wong, B. Points of view: Color blindness. Nature Methods 8, 441 (2011) 推荐的 8 色，
Nature research figure guide 把它作为色盲友好配色示例列出。
色盲模拟用 Machado, Oliveira & Fernandes (2009) 严重度 1.0 的矩阵，色差用 OKLab ΔE×100
（与常见可视化校验工具同一口径：≥8 好，6–8 需配合直接标注或线型，<6 难区分）。
"""
from __future__ import annotations
import itertools
import math
from matplotlib import colors as mcolors

OKABE_ITO = {
    "black": "#000000", "orange": "#E69F00", "skyblue": "#56B4E9", "green": "#009E73",
    "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7",
}
# 多数折线/柱状图里推荐的使用顺序（先用对比最强的几种；黄色只做填充不做细线）
OKABE_ITO_ORDERED = ["#0072B2", "#D55E00", "#009E73", "#E69F00", "#56B4E9", "#CC79A7", "#000000", "#F0E442"]
# Pangu-Weather (Nature 2023) Fig.2 那种“红/蓝/黑”三系列写法
NATURE_RB = ["#E41A1C", "#1F3FD6", "#000000"]
GREYS = {"text": "#000000", "dark": "#4D4D4D", "mid": "#8C8C8C", "light": "#BFBFBF", "faint": "#E6E6E6"}
SEQUENTIAL = ["viridis", "cividis", "Blues", "YlGnBu", "magma"]
DIVERGING = ["RdBu_r", "PuOr_r", "BrBG", "PiYG"]

_MACHADO = {
    "protan": [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
    "deutan": [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]],
}


def _s2lin(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _lin_rgb(c):
    r, g, b = mcolors.to_rgb(c)
    return [_s2lin(r), _s2lin(g), _s2lin(b)]


def _oklab(lin):
    r, g, b = lin
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l, m, s = (math.copysign(abs(v) ** (1 / 3), v) for v in (l, m, s))
    return (0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
            1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
            0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s)


def _sim(lin, kind):
    M = _MACHADO[kind]
    return [max(0.0, min(1.0, sum(M[i][k] * lin[k] for k in range(3)))) for i in range(3)]


def delta_e(c1, c2, kind=None):
    a, b = _lin_rgb(c1), _lin_rgb(c2)
    if kind:
        a, b = _sim(a, kind), _sim(b, kind)
    p, q = _oklab(a), _oklab(b)
    return 100 * math.dist(p, q)


def cvd_report(colors):
    """所有颜色两两比较：正常视觉与红/绿色盲模拟下的最小色差。"""
    worst, pair, worst_n = 1e9, None, 1e9
    rows = []
    for c1, c2 in itertools.combinations(colors, 2):
        d = min(delta_e(c1, c2, "protan"), delta_e(c1, c2, "deutan"))
        n = delta_e(c1, c2)
        rows.append((c1, c2, round(n, 1), round(d, 1)))
        if d < worst:
            worst, pair = d, (c1, c2)
        worst_n = min(worst_n, n)
    return {"worst_cvd": worst, "worst_pair": pair, "worst_normal": worst_n, "pairs": rows}
