#!/usr/bin/env python3
"""Descriptions of the station blind test that were defined after its results were seen, second record.

Adds to BLIND_FAMILIES_AFTER_RESULT_v01.json, which stays as it is:

  - the comparisons with one model exposed (S2) without the three sessions that shared a runtime; S1 is computed again
    and has to equal the first record
  - the counts by pair of families (S1) and by exposed family (S2), read from the tables of stage 2
  - the relative gain from exposure of every family at its learning rate in the two pilots, over that of Chronos-2

Uses the reader, the interval and the scores of scripts/blind_families_analysis_v02.py. No declaration or verdict of the
registered analysis is changed. Standard library and numpy.
    python3 -I -B scripts/describe_blind_families_after_result_v02.py
"""
import collections
import csv
import hashlib
import itertools
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import blind_families_analysis_v02 as AN

A = ROOT / AN.OUT
FIRST = ROOT / 'evidence/blind_families_v02/BLIND_FAMILIES_AFTER_RESULT_v01.json'
OUT = ROOT / 'evidence/blind_families_v02/BLIND_FAMILIES_AFTER_RESULT_v02.json'
PILOT_NEW = ROOT / 'evidence/blind_families_v02/PILOT_RESULT_v02.json'
PILOT_CAL = ROOT / 'evidence/TPAMI_LR_PILOT_RESULT_v01b.json'
SHARED = ('flowstate_ghcn_b', 't0gamma_ghcn_a', 't0gamma_ghcn_b')


def need(ok, what):
    if not ok:
        raise SystemExit('stopped: ' + what)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def worlds_without_shared(reader, families):
    out = {}
    for f in families:
        for d in AN.DOMAINS:
            ws = reader.complete_worlds(f, d)
            for s in SHARED:
                fam, dom, grp = s.split('_')
                if (fam, dom) == (f, d):
                    ws = [w for w in ws if (int(w.split('_')[1]) <= AN.GROUP_SIZE) != (grp == 'a')]
            out[(f, d)] = ws
    return out


def without_shared(reader, families, M, worlds, one_exposed):
    rows = []
    pairs = list(itertools.permutations(families, 2)) if one_exposed else list(itertools.combinations(families, 2))
    for d in AN.DOMAINS:
        for s in AN.DESIGNS:
            for a, b in pairs:
                ws = AN.pair_worlds(worlds, a, b, d)
                if len(ws) < AN.MIN_WORLDS:
                    continue
                right = reader.clean_retained if one_exposed else reader.exposed_retained
                x = [reader.exposed_retained(a, d, w, s) - right(b, d, w, s) for w in ws]
                c = np.array([reader.clean_retained(a, d, w, s) - reader.clean_retained(b, d, w, s) for w in ws])
                g = AN.gap_row(x, M[(d, s)]['B_t' if one_exposed else 'B_unk'])
                rows.append(dict(domain=d, **g, **AN.score(g, float(c.mean()), AN.MC.t_interval(c))))
    res = dict(judged=len(rows), judged_by_domain=dict(collections.Counter(r['domain'] for r in rows)))
    for rule in ('plain', 'margin'):
        res[rule] = {k: sum(bool(r[f'{rule}_{f}']) for r in rows) for k, f in (('declared', 'declares'), ('covered', 'covers'), ('opposite', 'opposite'), ('clearly_correct', 'clearly_correct'))}
    return res


def table(name):
    with open(A / name, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def counts(rows, key):
    out = {}
    for r in rows:
        x = out.setdefault(key(r), dict(comparisons=0, margin_declared=0, plain_declared=0, margin_not_covered=0, plain_not_covered=0, plain_not_covered_ghcn=0, margin_opposite=0, plain_opposite=0))
        yes = lambda k: r[k] == 'True'
        x['comparisons'] += 1
        for rule in ('margin', 'plain'):
            x[f'{rule}_declared'] += yes(f'{rule}_declares')
            x[f'{rule}_not_covered'] += not yes(f'{rule}_covers')
            x[f'{rule}_opposite'] += yes(f'{rule}_opposite')
        x['plain_not_covered_ghcn'] += (not yes('plain_covers')) and r['domain'] == 'ghcn'
    return out


def main():
    need(not OUT.exists(), f'{OUT.name} is written once')
    res = json.loads((A / 'STAGE2_RESULT.json').read_text())
    need(all(sha(A / n) == s for n, s in res['tables'].items()), 'the tables are not those of stage 2')
    first = json.loads(FIRST.read_text())
    need(first['stage2_sha256'] == sha(A / 'STAGE2_RESULT.json'), 'the first record belongs to another result')
    fams = res['families']
    reader, M = AN.Reader({f: 'new' for f in fams}, allow_control=True), AN.margins()
    worlds = worlds_without_shared(reader, fams)
    s1, s2 = (without_shared(reader, fams, M, worlds, x) for x in (False, True))
    old = first['S1_without_the_sessions_of_the_shared_runtime']
    need(all(old[k] == s1[k] for k in ('judged', 'judged_by_domain', 'plain', 'margin')), 'S1 differs from the first record')
    pn, pc = json.loads(PILOT_NEW.read_text()), json.loads(PILOT_CAL.read_text())
    need(pn['tau_ref'] == pc['tau_ref'], 'the two pilots have different references')
    sel = json.loads((ROOT / AN.SELECTION).read_text())
    gain = {x['family']: x['tau_rel'] / pn['tau_ref'] for x in sel['selected']}
    rate = {f: pc['selection'][f]['learning_rate'] for f in pc['selection']}
    gain_cal = {f: next(v['tau_rel'] for k, v in pc['table'][f].items() if float(k) == rate[f]) / pc['tau_ref'] for f in rate}
    body = dict(id='blind_families_after_result_v02', written_utc=datetime.now(timezone.utc).isoformat(),
                status='defined after the results of stage 2 were seen; descriptions, no part of a verdict',
                adds_to=dict(path=FIRST.relative_to(ROOT).as_posix(), sha256=sha(FIRST)), stage2_sha256=sha(A / 'STAGE2_RESULT.json'), script_sha256=sha(__file__),
                sessions_left_out=list(SHARED), S1_without_the_sessions_of_the_shared_runtime=s1, S2_without_the_sessions_of_the_shared_runtime=s2,
                S1_by_pair=counts(table('S1_COMPARISONS.csv'), lambda r: r['A'] + '/' + r['B']), S2_by_exposed_family=counts(table('S2_COMPARISONS.csv'), lambda r: r['A']),
                gain_on_the_exposed_pilot_pages_over_that_of_chronos2=dict(new_families=gain, calibration_families=gain_cal, inputs={p.relative_to(ROOT).as_posix(): sha(p) for p in (PILOT_NEW, PILOT_CAL)}))
    OUT.write_text(json.dumps(body, indent=1) + '\n', encoding='utf-8')
    print(json.dumps({k: body[k] for k in ('S1_without_the_sessions_of_the_shared_runtime', 'S2_without_the_sessions_of_the_shared_runtime', 'S1_by_pair', 'S2_by_exposed_family', 'gain_on_the_exposed_pilot_pages_over_that_of_chronos2')}, indent=1))


if __name__ == '__main__':
    main()
