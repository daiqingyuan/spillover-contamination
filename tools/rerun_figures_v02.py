"""Redraws Figs. 1 to 6 and the figure of the online appendix, and compares their source data with the frozen ones.

Each script (paper/jmlr_v01/figures/FIG*.py) reads the records of the archive and writes <name>.pdf, <name>.png and
<name>_source_data.xlsx into the folder given as its argument. The environment variable QINGYUAN_LIB points the scripts
to paper/figures/style/, which holds the figure-style package topfig, so no other copy of it is used. The source-data
workbooks are compared cell by cell with those of paper/jmlr_v01/figures/ (numbers within 1e-12). The drawings
themselves are not compared pixel by pixel, since the font and the matplotlib version change the rasterisation; the
fonts embedded in each PDF are reported (the frozen figures embed Liberation Sans, drawn with matplotlib 3.10.9).

Usage (repository root, with the records archive extracted into it): python3 -I tools/rerun_figures_v02.py [--out DIR]
Needs matplotlib, numpy, pandas and openpyxl. Writes RERUN_FIGURES_REPORT.json into the output folder (default
outputs/figures); exit status 1 if a script fails or a source-data cell differs. An output folder that exists is refused.
"""
from pathlib import Path
import argparse, json, math, os, re, subprocess, sys

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ['FIG1_overview_v05', 'FIG2_deletion_v01', 'FIG3_timing_v01', 'FIG4_gaps_v02', 'FIG5_controlled_v03', 'FIG6_leaderboard_v02',
           'FIGOA1_emulation_v01']
FROZEN = ROOT / 'paper' / 'jmlr_v01' / 'figures'
STYLE = ROOT / 'paper' / 'figures' / 'style'


def cells(path):
    import openpyxl
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    return {ws.title: [list(r) for r in ws.iter_rows(values_only=True)] for ws in wb.worksheets}


def same(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return (math.isnan(a) and math.isnan(b)) or abs(a - b) <= 1e-12
    return a == b


def compare(frozen, new):
    x, y = cells(frozen), cells(new)
    diffs, n = [], 0
    if list(x) != list(y):
        return 0, [f'sheets differ: {list(x)} vs {list(y)}']
    for sheet in x:
        if len(x[sheet]) != len(y[sheet]):
            diffs.append(f'{sheet}: {len(x[sheet])} rows vs {len(y[sheet])}')
            continue
        for i, (ra, rb) in enumerate(zip(x[sheet], y[sheet])):
            if len(ra) != len(rb):
                diffs.append(f'{sheet} row {i + 1}: lengths differ')
                continue
            for j, (a, b) in enumerate(zip(ra, rb)):
                n += 1
                if not same(a, b):
                    diffs.append(f'{sheet} row {i + 1} col {j + 1}: {a!r} vs {b!r}')
    return n, diffs[:20]


def fonts(pdf):
    raw = pdf.read_bytes()
    return sorted({m.decode('latin-1') for m in re.findall(rb'/BaseFont\s*/([A-Za-z0-9+\-_.,]+)', raw)})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=ROOT / 'outputs' / 'figures')
    a = ap.parse_args(argv)
    out = a.out.resolve()
    if out.exists():
        raise SystemExit(f'{out} exists; give another --out')
    out.mkdir(parents=True)
    if not (STYLE / 'topfig' / 'qingyuan.py').is_file():
        raise SystemExit(f'the style package is not in {STYLE}')
    env = dict(os.environ, QINGYUAN_LIB=str(STYLE), MPLBACKEND='Agg')
    report, failed = dict(style=str(STYLE.relative_to(ROOT)), figures={}), False
    for stem in FIGURES:
        script = FROZEN / f'{stem}.py'
        run = subprocess.run([sys.executable, '-I', '-B', str(script), str(out)], cwd=ROOT, env=env, capture_output=True, text=True)
        entry = dict(script=script.relative_to(ROOT).as_posix(), returncode=run.returncode,
                     stdout_tail=run.stdout.strip().splitlines()[-4:], stderr_tail=run.stderr.strip().splitlines()[-6:])
        written = [f'{stem}{s}' for s in ('.pdf', '.png', '_source_data.xlsx')]
        entry['written'] = [w for w in written if (out / w).is_file()]
        problems = [] if run.returncode == 0 else ['the script failed']
        problems += [f'missing {w}' for w in written if w not in entry['written']]
        if not problems:
            n, diffs = compare(FROZEN / f'{stem}_source_data.xlsx', out / f'{stem}_source_data.xlsx')
            entry.update(cells_compared=n, source_data_identical=not diffs, fonts_rerun=fonts(out / f'{stem}.pdf'))
            if (FROZEN / f'{stem}.pdf').is_file():
                entry['fonts_frozen'] = fonts(FROZEN / f'{stem}.pdf')
            problems += diffs
        entry['problems'] = problems
        failed |= bool(problems)
        report['figures'][stem] = entry
        print(f'{stem}: exit {run.returncode}; ' + (f'{entry.get("cells_compared", 0)} source-data cells identical; fonts '
              f'{", ".join(entry.get("fonts_rerun", []))}' if not problems else 'PROBLEMS: ' + '; '.join(problems[:5])))
    report['all_source_data_identical'] = not failed
    (out / 'RERUN_FIGURES_REPORT.json').write_text(json.dumps(report, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'source data of all {len(FIGURES)} figures identical to the frozen ones' if not failed else 'DIFFERENCES found', '->',
          out / 'RERUN_FIGURES_REPORT.json')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
