#!/usr/bin/env python3
"""Tests of the two-stage analysis of the blind test and of its independent recomputation. Nothing here is a result:
where stored records are used they are those of the four calibration families, which stand in for one another, and the
output goes to a scratch folder that the caller names.

split         For each of the six ways to take two of the four calibration families, those two stand in for new
              families and the other two for calibration families. The code of the formal stages then produces every
              table (S1, S2, S3, family spillovers) and the independent recomputation must agree with all of them.
control       Stage 1 cannot open a prediction of control C, and its list of files names none.
seal          Stage 2 refuses a stage-1 file that was changed after it was sealed.
registration  The record of the registration of the sealed stage-1 file is accepted only when it names that file and
              the design and is later than the seal; a formal stage 2 does not start without it.
lines         Made-up comparisons: the three lines, the count of opposite declarations against the declarations, no
              declaration at all (with and without coverage), nothing judged, and the condition of three new families in
              each domain. The analysis and the recomputation give the same summary. The constants of the analysis equal
              those of the design.
lists         Made-up comparisons: an equal-number list holds as many comparisons as the margin declares, the ones with
              the largest tolerances, ties in the order of the rows.
relations     A made-up comparison that is declared in the opposite direction and covered stops the stage.

The formal stages are never started from here.

    python3 -I -B scripts/test_blind_families_analysis_v02.py SCRATCH_DIR
"""
import itertools
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / 'scripts'))
import blind_families_analysis_v02 as A
import blind_families_recompute_v02 as R

NEW = ['f1', 'f2', 'f3', 'f4']


def refused(fn, *args, **kw):
    try:
        fn(*args, **kw)
    except SystemExit as exc:
        return str(exc)
    return None


def made_up(n, declared, opposite, covered, pairs=None, domains=('ghcn', 'usgs')):
    """n judged comparisons spread over the domains and the pairs of NEW: the first `declared` are declared by both rules,
    the first `opposite` of these in the opposite direction, the last `covered` rows are covered."""
    pairs = pairs or list(itertools.combinations(NEW, 2))
    rows = []
    for i in range(n):
        a, b = pairs[i % len(pairs)]
        dec, opp, cov = i < declared, i < opposite, i >= n - covered
        row = dict(set='T', domain=domains[i % len(domains)], design='R', A=a, B=b, judged=True, tolerance=float(n - i), margin=0.5, gap=1.0,
                   clean_gap=-1.0 if opp else 1.0, clean_gap_clear=True, same_direction=not opp, in_range=cov, family_outside_range=not cov, spillover_A=0.0,
                   differential_spillover=0.0 if cov else 1.0)
        for rule in ('plain', 'margin'):
            row.update({f'{rule}_declares': dec, f'{rule}_covers': cov, f'{rule}_opposite': dec and opp, f'{rule}_clear_reversal': dec and opp,
                        f'{rule}_clearly_correct': dec and not opp})
        rows.append(row)
    return rows


def both(rows, new, domains, key='verdict'):
    """The summary of the analysis and of the recomputation for the same made-up rows; they must be equal."""
    mine = A.tally(rows, set(new), list(domains), key=key)
    keys = [(r['domain'], r['design'] + str(i), r['A'], r['B']) for i, r in enumerate(rows)]
    theirs = R.lines(keys, {k: r for k, r in zip(keys, rows) if r['judged']}, set(new), tuple(domains), key)
    R.deep(theirs, json.loads(json.dumps(mine)), 'made-up summary')
    return mine


def main():
    scratch = Path(sys.argv[1])
    assert not scratch.exists(), 'name a folder that does not exist'
    scratch.mkdir(parents=True)
    A.check_frozen()
    kinds = {f: 'calibration' for f in A.CALIBRATION}
    extra = dict(mode='test: calibration families stand in for new families; not a result')
    report = dict(splits=[])
    for new in itertools.combinations(A.CALIBRATION, 2):
        new = list(new)
        partners = [f for f in A.CALIBRATION if f not in new]
        out = scratch / ('split_' + '_'.join(new))
        A.run_stage1(out, new, kinds, extra)
        s1, s2, s3, fam = A.run_stage2(out, new, partners, kinds, extra)
        assert (len(s1), len(s2), len(s3), len(fam)) == (12, 24, 48, 24), (len(s1), len(s2), len(s3), len(fam))
        rec = R.recompute(out, new, partners, {f: True for f in A.CALIBRATION})
        assert all(sorted(v['in_the_table']) == v['compared'] for v in rec['columns'].values())
        assert rec['summary']['S1']['margin']['verdict'] == A.NOT_GIVEN            # two families stand in: no verdict
        report['splits'].append(dict(new=new, calibration=partners, values_and_flags_compared=rec['values_and_flags_compared'],
                                     summary_values_compared=rec['summary_values_compared'], largest_absolute_difference=rec['largest_absolute_difference'],
                                     exact_ties=rec['exact_ties']['number'],
                                     declared={k: {r: rec['summary'][k][r]['declared'] for r in ('plain', 'margin')} for k in ('S1', 'S2', 'S3_reported_only')}))
    # control: the reader of stage 1 refuses policy C, and no stage-1 file list names a prediction of C
    reader = A.Reader(kinds, allow_control=False)
    world = reader.world_names('usgs')[0]
    msg = refused(reader.loss, 'chronos2', 'usgs', world, 'C')
    assert msg is not None and 'not opened in this stage' in msg, msg
    assert reader.loss('chronos2', 'usgs', world, 'Z').shape[0] == 64
    for folder in scratch.glob('split_*'):
        files = json.loads((folder / 'STAGE1_DECLARATIONS.json').read_text())['files']
        assert not any('_C/predictions.npz' in p for p in files) and any('_Z/predictions.npz' in p for p in files)
    report['control'] = 'stage 1 refused policy C: ' + msg
    # seal: a stage-1 file changed after sealing is refused by stage 2
    new, partners = list(A.CALIBRATION[:2]), list(A.CALIBRATION[2:])
    out = scratch / 'seal'
    A.run_stage1(out, new, kinds, extra)
    path = out / 'STAGE1_DECLARATIONS.json'
    body = json.loads(path.read_text())
    row = next(r for r in body['rows'] if r['judged'])
    row['margin_declares'] = not row['margin_declares']
    path.write_text(json.dumps(body, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    msg = refused(A.run_stage2, out, new, partners, kinds, extra)
    assert msg is not None and 'differ from their seal' in msg, msg
    report['seal'] = 'stage 2 ' + msg
    # registration of the sealed stage-1 file
    out = scratch / 'registration'
    A.run_stage1(out, new, kinds, extra)
    seal = json.loads((out / 'STAGE1_SEAL.json').read_text())
    msg = refused(A.run_stage2, out, new, partners, kinds, extra, formal=True)
    assert msg is not None and 'regist' in msg and not (out / 'STAGE2_RESULT.json').exists(), msg
    sealed = datetime.fromisoformat(seal['sealed_utc']) - timedelta(hours=2)          # a seal two hours old, so that a registration can lie between it and now
    seal = dict(seal, sealed_utc=sealed.isoformat())
    good = dict(record_id='blind_families_stage1_registration_record_v02', design_sha256=A.DESIGN_SHA256, stage1_sha256=seal['sha256'],
                registration_url='https://osf.io/xxxxx (made up for the test)', registered_utc=(sealed + timedelta(hours=1)).astimezone(timezone.utc).isoformat())
    cases = dict(accepted=good, earlier_than_the_seal=dict(good, registered_utc=(sealed - timedelta(hours=1)).isoformat()), another_file=dict(good, stage1_sha256='0' * 64),
                 another_design=dict(good, design_sha256='1' * 64), no_address=dict(good, registration_url=''), not_utc=dict(good, registered_utc=good['registered_utc'].replace('+00:00', '')),
                 in_the_future=dict(good, registered_utc=(sealed + timedelta(days=3650)).isoformat()), another_record=dict(good, record_id='x'))
    outcome = {}
    for name, rec in cases.items():
        p = scratch / f'registration_record_{name}.json'
        p.write_text(json.dumps(rec, indent=1) + '\n')
        outcome[name] = refused(A.stage1_registration, seal, p)
    assert outcome.pop('accepted') is None and all(v is not None for v in outcome.values()), outcome
    assert refused(A.stage1_registration, seal, scratch / 'no_such_record.json') is not None
    report['registration'] = dict(formal_stage_2_without_the_record='stage 2 ' + msg, refused_records=sorted(outcome))
    # lines: made-up comparisons through the analysis and the recomputation
    cases = {'no declaration': (72, 0, 0, 72, 'reliable_but_too_conservative'), 'fifteen declared': (72, 15, 0, 62, 'reliable_and_usable'),
             'fifteen declared, one opposite': (72, 15, 1, 70, 'unreliable'), 'twenty declared, one opposite': (72, 20, 1, 70, 'reliable_and_usable'),
             'coverage below the line': (72, 30, 0, 61, 'unreliable'), 'declaration rate below the line': (72, 14, 0, 72, 'reliable_but_too_conservative'),
             'no declaration, coverage below the line': (72, 0, 0, 60, 'unreliable')}
    report['lines'] = {}
    for name, (n, dec, opp, cov, want) in cases.items():
        t = both(made_up(n, dec, opp, cov), NEW, A.DOMAINS)
        assert t['margin']['verdict'] == want and t['margin']['opposite_allowed'] == (dec * 5) // 100, (name, t['margin'])
        assert (t['margin']['opposite_share_of_declared'] is None) == (dec == 0)
        report['lines'][name] = t['margin']['verdict']
    three = list(itertools.combinations(NEW[:3], 2))
    t = both(made_up(18, 4, 0, 16, pairs=three, domains=('usgs',)), NEW, A.DOMAINS)       # one domain has no judged comparison
    assert t['margin']['verdict'] == A.NOT_GIVEN and t['margin']['line_coverage'] and t['margin']['line_declaration_rate'] and not t['enough_new_families_in_each_domain']
    t = both(made_up(36, 8, 0, 32, pairs=three), NEW, A.DOMAINS)                             # three families in each domain
    assert t['margin']['verdict'] == 'reliable_and_usable' and t['enough_new_families_in_each_domain']
    t = both(made_up(36, 8, 0, 32, pairs=three[:1]), NEW, A.DOMAINS)                         # two families only
    assert t['margin']['verdict'] == A.NOT_GIVEN
    t = both(made_up(18, 4, 0, 16, pairs=three, domains=('usgs',)), NEW, ['usgs'], key='descriptive_status')
    assert t['margin']['descriptive_status'] == 'reliable_and_usable' and 'verdict' not in t['margin']
    report['lines']['three families in one domain only'] = A.NOT_GIVEN
    t = both([dict(r, judged=False) for r in made_up(12, 4, 0, 12)], NEW, A.DOMAINS)       # nothing judged: counts of zero, no verdict
    assert t['judged'] == 0 and t['margin']['verdict'] == A.NOT_GIVEN and t['margin']['coverage'] is None
    d = json.loads((HERE / A.DESIGN).read_text())                                          # the constants of the analysis are those of the design
    assert d['judgement']['lines'] == A.LINES and d['analysis']['min_worlds'] == A.MIN_WORLDS and d['judgement']['minimum_families'] == A.MIN_FAMILIES
    assert d['analysis']['designs'] == A.DESIGNS and d['analysis']['equal_number']['domain_order'] == A.DOMAINS and d['calibration_families'] == A.CALIBRATION
    assert d['judgement']['not_given'] == A.NOT_GIVEN and sorted(d['formal']['domains']) == sorted(A.DOMAINS)
    report['lines']['constants'] = 'equal to the design'
    # lists: as many as the margin declares, the largest tolerances, ties in the order of the rows
    rows = [dict(judged=True, domain=d, tolerance=t, margin_declares=m) for d, t, m in
            (('ghcn', 3.0, True), ('ghcn', 5.0, False), ('ghcn', 5.0, False), ('usgs', 1.0, True), ('usgs', 4.0, False), ('usgs', 0.0, False), ('ghcn', 0.5, True))]
    rows.insert(3, dict(judged=False, domain='ghcn'))
    taken = A.equal_number(rows)
    flags = lambda k: [r.get(k) for r in rows]
    assert {k: v['number'] for k, v in taken.items()} == dict(pooled=3, ghcn=2, usgs=1), taken
    assert flags('equal_number_pooled') == [False, True, True, None, False, True, False, False], flags('equal_number_pooled')
    assert flags('equal_number_domain') == [False, True, True, None, False, True, False, False], flags('equal_number_domain')
    assert taken['pooled']['smallest_tolerance_taken'] == 4.0 and taken['usgs']['smallest_tolerance_taken'] == 4.0
    msg = refused(A.equal_number, [dict(judged=True, domain='ghcn', tolerance=0.0, margin_declares=True)])
    assert msg is not None and 'without a plain declaration' in msg, msg
    report['lists'] = 'as many as the margin declares, largest tolerances first, ties in row order'
    # relations: an opposite declaration that is covered stops the stage
    bad = made_up(4, 2, 1, 4)
    msg = refused(A.check_relations, bad, 'T')
    assert msg is not None and 'opposite declaration is covered' in msg, msg
    bad = made_up(4, 2, 0, 3)
    bad[0]['differential_spillover'] = 0.1                                                     # not covered although the spillover is within the margin
    msg = refused(A.check_relations, bad, 'T')
    assert msg is not None and 'within the margin' in msg, msg
    assert refused(A.check_relations, made_up(8, 4, 0, 6), 'T') is None
    report['relations'] = 'violations stop the stage'
    print(json.dumps(report, indent=1))
    print('all tests passed')


if __name__ == '__main__':
    main()
