"""体检已有的图（PDF）：量出图里真实的字号、字体、线宽、颜色，并按期刊栏宽换算成印刷字号。

用法（命令行）:
    python -m topfig.audit 图1.pdf 图2.pdf --journal nature
用法（代码）:
    from topfig.audit import audit_pdf
    r = audit_pdf("fig.pdf", journal="nature")
说明: 投稿时 LaTeX/Word 会把图缩放到栏宽，所以真正印出来的字号 = 保存时字号 × (栏宽 / 图宽)。
本工具按“最接近的标准栏宽”换算，同时给出单栏和双栏两种假设。只读，不改原文件。"""
from __future__ import annotations
import re, sys, json, collections, argparse
import pymupdf as fitz
from . import JOURNALS

PT2MM = 25.4 / 72


def _wq(pairs, q):
    pairs = sorted(pairs)
    tot = sum(w for _, w in pairs)
    acc = 0
    for v, w in pairs:
        acc += w
        if acc >= q * tot:
            return v
    return pairs[-1][0] if pairs else float("nan")


def audit_pdf(path, journal="nature", page=0):
    j = JOURNALS[journal]
    doc = fitz.open(path)
    p = doc[page]
    W = p.rect.width * PT2MM
    H = p.rect.height * PT2MM
    spans = [s for b in p.get_text("dict")["blocks"] for l in b.get("lines", []) for s in l["spans"] if s["text"].strip()]
    sizes, fonts, colored, panel = [], collections.Counter(), [], []
    for s in spans:
        t = s["text"].strip(); n = len(t)
        sizes.append((s["size"], n))
        fonts[re.sub(r"^[A-Z]{6}\+", "", s["font"])] += n
        c = s.get("color", 0)
        rgb = ((c >> 16) & 255, (c >> 8) & 255, c & 255)
        if max(rgb) - min(rgb) > 40:
            colored.append(t[:18])
        if re.fullmatch(r"\(?[a-zA-Z]\)?", t) and (s["flags"] & 16 or "Bold" in s["font"]):
            panel.append((t, round(s["size"], 1)))
    dr = p.get_drawings()
    widths = [(d["width"], 1) for d in dr if d.get("width") is not None and d["type"] in ("s", "fs") and d["width"] > 0]
    nimg = len(p.get_image_info())
    res = {"file": str(path), "w_mm": round(W, 1), "h_mm": round(H, 1), "n_text": len(spans), "n_paths": len(dr), "n_images": nimg,
           "fonts": dict(fonts.most_common(5)), "colored_text": colored[:8], "panel_labels": panel[:12]}
    if sizes:
        res["size_raw_min"] = round(min(s for s, _ in sizes), 2)
        res["size_raw_median"] = round(_wq(sizes, 0.5), 2)
        res["size_raw_max"] = round(max(s for s, _ in sizes), 2)
    if widths:
        res["line_raw_median"] = round(_wq(widths, 0.5), 2)
        res["line_raw_min"] = round(min(w for w, _ in widths), 2)
    # 换算到印刷尺寸
    for name, target in (("单栏", j["widths"]["single"]), ("双栏", j["widths"]["double"])):
        k = target / W
        if sizes:
            res[f"印刷字号_{name}_中位数"] = round(res["size_raw_median"] * k, 2)
            res[f"印刷字号_{name}_最小"] = round(res["size_raw_min"] * k, 2)
            res[f"印刷字号_{name}_最大"] = round(res["size_raw_max"] * k, 2)
        if widths:
            res[f"印刷线宽_{name}_中位数"] = round(res["line_raw_median"] * k, 2)
    # 结论
    target = j["widths"]["single"] if W < (j["widths"]["single"] + j["widths"]["double"]) / 2 else j["widths"]["double"]
    k = target / W
    name = "单栏" if target == j["widths"]["single"] else "双栏"
    notes = []
    if sizes:
        lo, med, hi = res["size_raw_min"] * k, res["size_raw_median"] * k, res["size_raw_max"] * k
        if med > j["font_max"] + 0.3:
            notes.append(f"按{name} {target} mm 印刷，文字中位字号 {med:.1f} pt，偏大（规范 {j['font_min']}–{j['font_max']} pt）")
        if lo < j["font_min"] - 0.3:
            notes.append(f"最小字号 {lo:.1f} pt，低于 {j['font_min']} pt")
        if hi > j["font_max"] + 1.5:
            notes.append(f"最大字号 {hi:.1f} pt（标题或标号过大）")
    if widths and res["line_raw_median"] * k > j["line_max"] * 1.5:
        notes.append(f"线宽中位数 {res['line_raw_median'] * k:.2f} pt，偏粗")
    if colored:
        notes.append(f"有 {len(colored)} 处彩色文字")
    if nimg and not sizes:
        notes.append("图是位图（无可编辑文字），Nature 要求矢量、文字可编辑")
    bad = [f for f in fonts if not re.search(r"Arial|Helvetica|Liberation|Nimbus|Myriad", f)]
    if bad:
        notes.append(f"字体非 Arial/Helvetica: {bad[:3]}")
    res["假设印刷宽度"] = f"{name} {target} mm"
    res["问题"] = notes
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", nargs="+")
    ap.add_argument("--journal", default="nature")
    a = ap.parse_args()
    for f in a.pdf:
        r = audit_pdf(f, a.journal)
        print(json.dumps(r, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
