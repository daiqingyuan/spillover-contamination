"""Reruns the exploratory analyses E1 to E12 of the Hubble comparison and L1 of the leaderboards, and compares their
outputs with the frozen ones.

The scripts are run as they are here: scripts/hubble_comparison_exploratory_v01.py (E1 to E3), _e4_v01.py to
_e12_v01.py, and scripts/leaderboard_tolerance_exploratory_l1_v01.py (L1). They are public copies that differ from the
frozen scripts in one thing, the default of PEA_ROOT, a folder of the analysis machine (REDACTIONS.json gives the SHA-256
of the originals). An output that records the SHA-256 of its script therefore names the public copy; the comparison takes
the copy for its original and reports it. Each script reads its inputs under the folder named by the
environment variable PEA_ROOT and writes under PEA_ROOT/evidence/<its folder>/. Each therefore runs on its own copy of
its inputs, outputs/exploratory/<analysis>/, and the frozen records under evidence/ are only read. JSON outputs are
compared as parsed values (the NumPy version and the time of writing that some of them record are reported, not
compared), CSV outputs byte by byte. Where an output is not identical, its numbers are compared one by one: sums of
many floating-point values can differ in the last digits between machines and NumPy versions, so an output whose
numbers all agree within 1e-9, with every other value equal, is reported as equal within 1e-9, with the largest
difference.

The leaderboard analysis itself (scripts/leaderboard_tolerance_v01.py) reads item-level data of another project, which
are not redistributed. It is run and compared in the same way when these data are in data/anchor_dif_v01/, where
tools/fetch_leaderboard_data_v01.py puts them; without them it is listed as skipped. The script checks its own SHA-256
against its freeze record, so the copy of that record in the folder of the run names the public copy of the script. E13, which describes the test on
new model families, reads session exports that are not distributed; its two records are in
evidence/blind_families_v02/, and tools/check_paper_numbers_v02.py counts its first part again from the tables there.

Usage (repository root, with the records archive extracted into it):
    python3 -I tools/rerun_exploratory_v02.py [--only E7,E10] [--out DIR]
Writes RERUN_EXPLORATORY_REPORT.json into the output folder (default outputs/exploratory); exit status 1 if an output
differs from the frozen one beyond 1e-9 or a script fails. An output folder that exists is refused.
"""
from pathlib import Path
import argparse, csv, hashlib, io, json, math, os, shutil, subprocess, sys

ROOT = Path(__file__).resolve().parents[1]
EVAL = 'evidence/hubble_comparison_v01_evaluation'
ANALYSIS = [f'{EVAL}/analysis/HELDOUT.json', f'{EVAL}/analysis/REPORT.json', f'{EVAL}/analysis/CALIBRATION.json']
E6_INPUTS = ['evidence/hubble_comparison_v01_exploratory_e5_v01/E5_RESULT.json',
             f'{EVAL}/batch2_hubble_comparison_evaluate_20261219T075957_685253Z_f196/hubble_comparison_v01_results.tar.xz.part00',
             'evidence/hubble_eval_v02_evaluation/archive/evaluation/analysis/SCORES.csv.gz', 'data/hubble_eval_v01/mapping']
STATIONS, PAGES = 'evidence/model_comparison_v03', 'evidence/wiki_model_comparison_v01'
PAIR = [f'{EVAL}/analysis/HELDOUT.json', f'{EVAL}/analysis/CALIBRATION.json']
LEADERBOARD = 'evidence/leaderboard_tolerance_v01'
LEADERBOARD_DATA = 'data/anchor_dif_v01'
FREEZE_LEADERBOARD = 'protocol/leaderboard_tolerance_freeze_record_v01.json'
hubble = lambda k, inputs: (f'scripts/hubble_comparison_exploratory_e{k}_v01.py', f'evidence/hubble_comparison_v01_exploratory_e{k}_v01', inputs)
RUNS = {
    'E1_E3': ('scripts/hubble_comparison_exploratory_v01.py', 'evidence/hubble_comparison_v01_exploratory_v01', ANALYSIS),
    'E4': hubble(4, ANALYSIS),
    'E5': hubble(5, ANALYSIS),
    'E6': hubble(6, ANALYSIS + E6_INPUTS),
    'E7': hubble(7, PAIR),
    'E8': hubble(8, PAIR),
    'E9': hubble(9, PAIR),
    'E10': hubble(10, PAIR),
    'E11': hubble(11, PAIR[1:] + [f'{STATIONS}/STATION_MODELS.csv', f'{PAGES}/WIKI_MODELS.csv']),
    'E12': hubble(12, PAIR + [f'{STATIONS}/STATION_MODELS.csv', f'{STATIONS}/STATION_PAIRS.csv', f'{PAGES}/WIKI_MODELS.csv',
                              f'{PAGES}/WIKI_PAIRS.csv', 'evidence/hubble_comparison_v01_exploratory_e4_v01/E4_RESULT.json']),
    'L1': ('scripts/leaderboard_tolerance_exploratory_l1_v01.py', f'{LEADERBOARD}_exploratory_l1_v01',
           [f'{LEADERBOARD}/LEADERBOARD_RESULT.json'] + [f'{LEADERBOARD}/LB_{b}_{t}.csv' for b in ('arc', 'gsm8k', 'hellaswag', 'mmlu')
                                                         for t in ('adjacent', 'pairs')]),
    'leaderboards': ('scripts/leaderboard_tolerance_v01.py', LEADERBOARD,
                     [LEADERBOARD_DATA, 'protocol/LEADERBOARD_TOLERANCE_DESIGN_v01_zh.md', FREEZE_LEADERBOARD]),
}
REPORTED_ONLY = {'numpy_version', 'numpy', 'written_utc'}
ORIGINAL_OF = {r['public_sha256']: r['original_sha256'] for r in json.loads((ROOT / 'REDACTIONS.json').read_text(encoding='utf-8'))['files']}
TOL = 1e-9


def number(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return None
    return None


def close(x, y, acc):
    """True when x and y have the same structure and every number agrees within TOL; acc collects the differences."""
    if isinstance(x, dict) and isinstance(y, dict):
        return set(x) == set(y) and all([close(x[k], y[k], acc) for k in x])
    if isinstance(x, list) and isinstance(y, list):
        return len(x) == len(y) and all([close(u, v, acc) for u, v in zip(x, y)])
    if x == y:
        return True
    u, v = number(x), number(y)
    if u is None or v is None or not (math.isfinite(u) and math.isfinite(v)):
        return False
    acc.append(abs(u - v))
    return abs(u - v) <= TOL


def copy_inputs(rels, root):
    for rel in rels:
        src, dst = ROOT / rel, root / rel
        if not src.exists():
            raise SystemExit(f'missing input {rel}: extract the records archive into {ROOT}')
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns('.DS_Store'))
        else:
            shutil.copy2(src, dst)


def compare(frozen_dir, new_dir):
    out = dict(files=[], differences=[], reported={})
    frozen = sorted(p.name for p in frozen_dir.iterdir() if p.is_file() and p.name != '.DS_Store')
    new = sorted(p.name for p in new_dir.iterdir() if p.is_file()) if new_dir.is_dir() else []
    if frozen != new:
        out['differences'].append(f'files differ: frozen {frozen}, rerun {new}')
    for name in sorted(set(frozen) & set(new)):
        a, b = frozen_dir / name, new_dir / name
        acc = []
        if name.endswith('.json'):
            x, y = json.loads(a.read_text(encoding='utf-8')), json.loads(b.read_text(encoding='utf-8'))
            for k in REPORTED_ONLY:
                if k in x or k in y:
                    out['reported'][f'{name}:{k}'] = dict(frozen=x.pop(k, None), rerun=y.pop(k, None))
            if y.get('script_sha256') in ORIGINAL_OF:      # the public copy stands for the frozen script
                out['reported'][f'{name}:script_sha256'] = dict(frozen=x.get('script_sha256'), rerun=y['script_sha256'])
                y['script_sha256'] = ORIGINAL_OF[y['script_sha256']]
            same = x == y
            near = same or close(x, y, acc)
            where = sorted(k for k in set(x) | set(y) if x.get(k) != y.get(k))
        else:
            same = a.read_bytes() == b.read_bytes()
            rx = list(csv.reader(io.StringIO(a.read_text(encoding='utf-8'))))
            ry = list(csv.reader(io.StringIO(b.read_text(encoding='utf-8'))))
            near = same or close(rx, ry, acc)
            where = []
        entry = dict(file=name, identical=same, equal_within_tolerance=near)
        if not same:
            entry.update(values_differing=len(acc), largest_difference=max(acc) if acc else None)
        if not near:
            out['differences'].append(f'{name}: differs beyond {TOL:g}' + (f' under {where[:8]}' if where else ''))
        out['files'].append(entry)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', help='comma-separated names of the runs to make: ' + ', '.join(RUNS))
    ap.add_argument('--out', type=Path, default=ROOT / 'outputs' / 'exploratory')
    a = ap.parse_args(argv)
    names = a.only.split(',') if a.only else list(RUNS)
    unknown = [n for n in names if n not in RUNS]
    if unknown:
        raise SystemExit(f'no such run: {unknown}; choose from {list(RUNS)}')
    out = a.out.resolve()
    if out.exists():
        raise SystemExit(f'{out} exists; give another --out')
    report, failed = dict(runs={}, skipped={}), False
    for name in names:
        script, out_rel, inputs = RUNS[name]
        if name == 'leaderboards' and not (ROOT / LEADERBOARD_DATA / 'arc_normal.csv').is_file():
            report['skipped'][name] = f'the third-party data are not in {LEADERBOARD_DATA}/; tools/fetch_leaderboard_data_v01.py puts them there'
            print(f'{name}: skipped, {report["skipped"][name]}')
            continue
        root = out / name
        copy_inputs(inputs, root)
        if name == 'leaderboards':
            digest, record = hashlib.sha256((ROOT / script).read_bytes()).hexdigest(), root / FREEZE_LEADERBOARD
            record.write_text(record.read_text(encoding='utf-8').replace(ORIGINAL_OF.get(digest, digest), digest), encoding='utf-8')
        env = dict(os.environ, PEA_ROOT=str(root))
        run = subprocess.run([sys.executable, '-I', '-B', str(ROOT / script)], cwd=root, env=env, capture_output=True, text=True)
        entry = dict(script=script, returncode=run.returncode, stdout_tail=run.stdout.strip().splitlines()[-3:],
                     stderr_tail=run.stderr.strip().splitlines()[-5:])
        if run.returncode == 0:
            entry.update(compare(ROOT / out_rel, root / out_rel))
        else:
            entry['differences'] = ['the script failed']
        failed |= bool(entry['differences'])
        report['runs'][name] = entry
        files = entry.get('files', [])
        ident = sum(f['identical'] for f in files)
        near = [f for f in files if not f['identical'] and f['equal_within_tolerance']]
        print(f'{name}: exit {run.returncode}, {len(files)} outputs: {ident} identical to the frozen ones'
              + (f', {len(near)} equal within {TOL:g} (largest difference {max(f["largest_difference"] or 0 for f in near):.2g})' if near else '')
              + ('' if not entry['differences'] else '; ' + '; '.join(entry['differences'])))
    out.mkdir(parents=True, exist_ok=True)
    every = [f for r in report['runs'].values() for f in r.get('files', [])]
    report['tolerance'] = TOL
    report['all_identical'] = not failed and all(f['identical'] for f in every)
    report['all_equal_within_tolerance'] = not failed
    (out / 'RERUN_EXPLORATORY_REPORT.json').write_text(json.dumps(report, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    if any(k.endswith(':script_sha256') for r in report['runs'].values() for k in r.get('reported', {})):
        print('outputs that record the SHA-256 of their script name the public copy; it is taken as that of the original (REDACTIONS.json)')
    print(('all outputs identical to the frozen ones' if report['all_identical'] else f'all outputs identical to the frozen ones or equal within {TOL:g}')
          if not failed else 'DIFFERENCES found', '->', out / 'RERUN_EXPLORATORY_REPORT.json')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
