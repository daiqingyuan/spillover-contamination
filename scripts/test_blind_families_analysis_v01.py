#!/usr/bin/env python3
"""Tests of the two-stage analysis of the blind test and of its independent recomputation, on the stored records of the
four calibration families. Nothing here is a result: families stand in for one another, and the output goes to a scratch
folder that the caller names.

split     For each of the six ways to take two of the four calibration families, those two stand in for new families
          and the other two for calibration families. The code of the formal stages then produces every table (S1, S2,
          S3, family spillovers) and the independent recomputation must agree with all of them.
control   Stage 1 cannot open a prediction of control C, and its list of files names none.
seal      Stage 2 refuses a stage-1 file that was changed after it was sealed.

The formal stages are never started from here.

    python3 -I -B scripts/test_blind_families_analysis_v01.py SCRATCH_DIR
"""
import itertools
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / 'scripts'))
import blind_families_analysis_v01 as A
import blind_families_recompute_v01 as R


def refused(fn, *args):
    try:
        fn(*args)
    except SystemExit as exc:
        return str(exc)
    return None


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
        report['splits'].append(dict(new=new, calibration=partners, values_and_flags_compared=rec['values_and_flags_compared'],
                                     largest_absolute_difference=rec['largest_absolute_difference'], exact_ties=rec['exact_ties']['number'],
                                     counts={k: {r: v[r]['declared'] for r in ('plain', 'margin')} for k, v in rec['counts'].items()}))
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
    print(json.dumps(report, indent=1))
    print('all tests passed')


if __name__ == '__main__':
    main()
