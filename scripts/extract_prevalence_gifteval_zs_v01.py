#!/usr/bin/env python3
"""GiftEval-ZS settings of label L5 (rules, section 1.2): the evaluation settings of GIFT-Eval marked as part of the
GiftEval-ZS benchmark in appendix Table 7 of D08 (the TiRex paper, pinned in section 8 of the rules), as GIFT-Eval dataset
configurations (D20 dataset_configurations.csv, pinned in section 8).

Reads the page of D08 that holds Table 7 with pdftotext -layout (poppler), parses its 55 rows (name, GiftEval-ZS mark,
frequency, number of series, horizon and windows of the short, medium and long terms), and writes the configurations
name/frequency/term of every term with a horizon. Checks: the two documents have the SHA-256 pinned in section 8 of the
rules (freeze record, inputs); 55 rows; every
configuration is one of the 97 of D20 and every configuration of D20 is in the table once; 81 marked configurations (the
number the paper states) in 45 rows and 16 unmarked. Writes evidence/prevalence_v01/labels_v01/GIFTEVAL_ZS_D08_TABLE7_v01.json,
created exclusively.
Usage (project root): python3 scripts/extract_prevalence_gifteval_zs_v01.py
"""
import csv
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import freeze_prevalence_rules_v01 as FZ  # noqa: E402

DOCS = 'evidence/prevalence_v01/coding_v01/material_v1.0/文档'
D08 = f'{DOCS}/D08/2505.23719v2.pdf'
D20 = f'{DOCS}/D20/dataset_configurations.csv'
OUT = 'evidence/prevalence_v01/labels_v01/GIFTEVAL_ZS_D08_TABLE7_v01.json'
CAPTION = 'Table 7: GiftEval'
TERMS = ('short', 'medium', 'long')
ROW = re.compile(r'^\s*([a-z0-9_]+)\s+(x\s+)?([0-9]*[A-Za-z]+)\s+(\d+)\s+(\d+|-)\s+(\d+|-)\s+(\d+|-)\s+(\d+|-)\s+(\d+|-)\s+(\d+|-)\s*$')
N_ROWS, N_MARKED, N_ALL = 55, 81, 97


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse(page):
    """Rows of Table 7 in the text of its page: dict(name, marked, freq, series, short, medium, long), a term [horizon,
    windows] or None."""
    rows = []
    for line in page.splitlines():
        m = ROW.match(line)
        if not m:
            continue
        v = m.groups()
        terms = {}
        for k, t in enumerate(TERMS):
            hor, win = v[4 + 2 * k], v[5 + 2 * k]
            require((hor == '-') == (win == '-'), f'Horizon and windows disagree in {line.strip()}')
            terms[t] = None if hor == '-' else [int(hor), int(win)]
        require(terms['short'] is not None, f'No short term in {line.strip()}')
        rows.append(dict(name=v[0], marked=v[1] is not None, freq=v[2], series=int(v[3]), **terms))
    return rows


def configurations(rows, marked):
    return sorted(f"{r['name']}/{r['freq']}/{t}" for r in rows if r['marked'] == marked for t in TERMS if r[t] is not None)


def main(root=ROOT, now=None):
    root = Path(root)
    require(not (root / OUT).exists(), OUT + ' exists')
    pinned = json.loads((root / FZ.RECORD).read_text(encoding='utf-8'))['inputs']
    for path in (D08, D20):
        require((root / path).is_file(), f'Missing {path}')
        require(sha(root / path) == pinned[path], f'{path} does not have the SHA-256 pinned in section 8 of the rules')
    text = subprocess.run(['pdftotext', '-layout', str(root / D08), '-'], capture_output=True, check=True).stdout.decode('utf-8')
    pages = text.split('\f')
    hits = [i for i, p in enumerate(pages) if CAPTION in p]
    require(len(hits) == 1, f'{CAPTION} found on {len(hits)} pages')
    page = pages[hits[0]]
    require('part of GiftEval-ZS benchmark are marked' in ' '.join(page.split()), 'The caption does not say how the settings are marked')
    rows = parse(page)
    require(len(rows) == N_ROWS, f'{len(rows)} rows of Table 7; {N_ROWS} expected')
    zs, other = configurations(rows, True), configurations(rows, False)
    with open(root / D20, encoding='utf-8') as f:
        d20 = [r['dataset'] for r in csv.DictReader(f)]
    require(len(d20) == N_ALL == len(set(d20)), 'D20 does not list 97 distinct configurations')
    require(sorted(zs + other) == sorted(d20), 'The configurations of Table 7 are not those of D20: '
            + ', '.join(sorted(set(zs + other) ^ set(d20))[:6]))
    require(len(zs) == N_MARKED and len(other) == N_ALL - N_MARKED, f'{len(zs)} marked and {len(other)} unmarked configurations')
    version = subprocess.run(['pdftotext', '-v'], capture_output=True).stderr.decode('utf-8').splitlines()[0].strip()
    record = dict(record_id='prevalence_gifteval_zs_d08_table7_v01', created_utc=(now or datetime.now(timezone.utc)).isoformat(),
                  label='L5', source=dict(path=D08, sha256=pinned[D08], page=hits[0] + 1, extraction=f'{version}, -layout'),
                  configurations_list=dict(path=D20, sha256=pinned[D20]),
                  rows=rows, marked_rows=sum(r['marked'] for r in rows), giftevalzs_configurations=zs,
                  other_configurations=other,
                  note=('Configurations are name/frequency/term as in D20; a term enters when Table 7 gives it a horizon. '
                        'L5 applies to every evaluation series of the marked configurations.'))
    (root / OUT).parent.mkdir(parents=True, exist_ok=True)
    with open(root / OUT, 'x', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False, indent=1) + '\n')
    return record


if __name__ == '__main__':
    rec = main()
    print(json.dumps(dict(out=OUT, sha256=sha(ROOT / OUT), rows=len(rec['rows']), marked_rows=rec['marked_rows'],
                          giftevalzs=len(rec['giftevalzs_configurations']), other=rec['other_configurations']), indent=1))
