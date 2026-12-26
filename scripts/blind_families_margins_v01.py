#!/usr/bin/env python3
"""Calibration margins for the blind test of new model families on the station domains (version 1, 2026-12-21).

Reads one frozen file, evidence/model_comparison_v03/STATION_MODELS.csv (written by scripts/model_comparison_v03.py
from the saved station predictions of the four calibration families), and writes the table of range margins that the
blind test applies to model families that took no part in it. Nothing is trained or evaluated.

For each station domain (ghcn, usgs) and each of the six designs scored against the registered sham control C
(Z+Zc, R, Q, L, S, T), with sigma_k the spillover of calibration family k on the retained units of that design
(exposed minus clean, scaled mean absolute error, the point estimate of the frozen file):

    r_minus = min(0, min_k sigma_k)        r_plus = max(0, max_k sigma_k)
    B_unk   = r_plus - r_minus             margin when neither compared model is known to be clean
    B_t     = max(-r_minus, r_plus)        margin when one compared model is known to be clean

These are the margins of the range rule with zero in the range, computed from all four calibration families (n = 4).

Writes BLIND_MARGINS_v01.json into a new folder (default evidence/blind_families_v01) and refuses to overwrite.
Standard library only.
    python3 -I -B scripts/blind_families_margins_v01.py [--out DIR]
"""
import argparse
import csv
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
SOURCE = 'evidence/model_comparison_v03/STATION_MODELS.csv'
SOURCE_SHA256 = '0baa18c4ce78de3e49a5d15e36714a093c4c4e01ff6c03f1973e041b65339b58'
DOMAINS = ['ghcn', 'usgs']
DESIGNS = ['Z+Zc', 'R', 'Q', 'L', 'S', 'T']
FAMILIES = ['chronos2', 'moirai2', 'timesfm25', 'tirex']
METRIC, CONTROL = 'scaled_mae', 'C'
WORLDS = {'ghcn': 12, 'usgs': 15}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / 'evidence/blind_families_v01'))
    args = ap.parse_args()
    out_dir = Path(args.out)
    target = out_dir / 'BLIND_MARGINS_v01.json'
    if target.exists():
        raise SystemExit(f'refusing to overwrite {target}')

    src = ROOT / SOURCE
    got = sha256(src)
    if got != SOURCE_SHA256:
        raise SystemExit(f'{SOURCE}: SHA-256 {got} differs from the pinned {SOURCE_SHA256}')
    with open(src, newline='', encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))

    cells, used = [], 0
    for dom in DOMAINS:
        for des in DESIGNS:
            sel = [r for r in rows if r['domain'] == dom and r['policy'] == des
                   and r['metric'] == METRIC and r['control'] == CONTROL]
            fams = sorted(r['family'] for r in sel)
            if fams != sorted(FAMILIES):
                raise SystemExit(f'{dom} {des}: families {fams}')
            if {int(r['worlds']) for r in sel} != {WORLDS[dom]}:
                raise SystemExit(f'{dom} {des}: worlds {sorted({r["worlds"] for r in sel})}')
            for key in ('saturation', 'n_retained', 'world_range'):
                if len({r[key] for r in sel}) != 1:
                    raise SystemExit(f'{dom} {des}: {key} differs between families')
            sig = {r['family']: float(r['spillover']) for r in sel}
            r_minus = min(0.0, min(sig.values()))
            r_plus = max(0.0, max(sig.values()))
            cells.append({
                'domain': dom, 'design': des, 'saturation': sel[0]['saturation'],
                'worlds': WORLDS[dom], 'world_range': sel[0]['world_range'], 'n_retained': int(sel[0]['n_retained']),
                'spillover': {k: sig[k] for k in FAMILIES},
                'r_minus': r_minus, 'r_plus': r_plus,
                'B_unk': r_plus - r_minus, 'B_t': max(-r_minus, r_plus),
                'family_at_r_minus': min(sig, key=sig.get) if r_minus < 0.0 else None,
                'family_at_r_plus': max(sig, key=sig.get) if r_plus > 0.0 else None,
            })
            used += len(sel)
    if used != len(DOMAINS) * len(DESIGNS) * len(FAMILIES):
        raise SystemExit(f'rows used: {used}')

    n = len(FAMILIES)
    result = {
        'id': 'blind_families_margins_v01',
        'status': 'calibration table computed from frozen records before any run of a new model family',
        'written_utc': datetime.now(timezone.utc).isoformat(),
        'python': platform.python_version(),
        'script': 'scripts/blind_families_margins_v01.py',
        'script_sha256': sha256(__file__),
        'input': {'path': SOURCE, 'sha256': got, 'rows': len(rows), 'rows_used': used},
        'metric': METRIC, 'control': CONTROL, 'designs': DESIGNS, 'domains': DOMAINS,
        'calibration_families': FAMILIES, 'n_calibration': n,
        'definition': ('sigma_k: spillover of calibration family k on the retained units of a design (exposed minus '
                       'clean, scaled mean absolute error, point estimate of the input file); '
                       'r_minus = min(0, min_k sigma_k); r_plus = max(0, max_k sigma_k); '
                       'B_unk = r_plus - r_minus; B_t = max(-r_minus, r_plus)'),
        'calibration_size_bounds': {
            'both_models_exposed': {'formula': '2/(n+2)', 'numerator': 2, 'denominator': n + 2},
            'one_model_exposed': {'formula': '1/(n+1)', 'numerator': 1, 'denominator': n + 1},
        },
        'cells': cells,
    }
    out_dir.mkdir(parents=True, exist_ok=False)
    text = json.dumps(result, indent=1, ensure_ascii=False) + '\n'
    target.write_text(text, encoding='utf-8')
    print(f'wrote {target} ({len(text.encode("utf-8"))} bytes), SHA-256 {sha256(target)}')
    for c in cells:
        print(f"{c['domain']:4s} {c['design']:5s} r_minus {c['r_minus']:+.6f} r_plus {c['r_plus']:+.6f} "
              f"B_unk {c['B_unk']:.6f} B_t {c['B_t']:.6f}")


if __name__ == '__main__':
    main()
