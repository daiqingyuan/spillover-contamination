"""Checks the exports of the engineering rehearsal of the exposure-intensity study and writes a summary. Not evidence:
the rehearsal trains control models on a learning-rate-pilot world (reserve pages only).

Usage: python3 scripts/check_intensity_wiki_rehearsal_v01.py --export chronos2=DIR --export timesfm25=DIR [--pilot-run DIR]
Each DIR holds export_index.json and the parts of one rehearsal session. --pilot-run: a run copy of the learning-rate
pilot (out/jobs/...), used to compare the 96-step control job with the job of the pilot on the same world.
"""
from pathlib import Path
import argparse, hashlib, io, json, os, statistics, sys, tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
os.environ['INTENSITY_REHEARSAL'] = '1'
import run_intensity_wiki_v01 as R

DEST = ROOT / 'evidence/intensity_wiki_v01/rehearsal'
sha = lambda b: hashlib.sha256(b).hexdigest()


def unpack(directory, dest):
    index = json.loads((directory / 'export_index.json').read_text())
    data = b''
    for part in index['parts']:
        blob = (directory / part['name']).read_bytes()
        assert len(blob) == part['bytes'] and sha(blob) == part['sha256'], 'part differs from the index: ' + part['name']
        data += blob
    assert sha(data) == index['archive_sha256'] and len(data) == index['archive_bytes'], 'archive differs from the index'
    target = dest / 'run_copies' / index['run_id']
    assert not target.exists(), 'already unpacked: ' + str(target)
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:xz') as tar:
        members = tar.getmembers()
        assert all(m.isfile() and not m.name.startswith('/') and '..' not in Path(m.name).parts for m in members), 'unexpected member in the archive'
        for m in members:
            out = target / m.name
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(tar.extractfile(m).read())
    return index, target


def check_family(family, directory, dest, pilot_run):
    index, run = unpack(Path(directory), dest)
    session = f'{family}_int_rehearsal'
    assert index['run_id'].startswith('intensity_wiki_' + session + '_'), 'the export belongs to another session'
    jobs = R.job_list(session)
    assert json.loads((run / 'evidence/job_list.json').read_text()) == jobs, 'job list of the run differs from the runner'
    results = {j['id']: json.loads((run / 'out/jobs' / j['id'] / 'result.json').read_text()) for j in jobs}
    checks, gpus, rows = [], set(), {}

    def check(name, ok):
        checks.append(dict(check=name, passed=bool(ok)))

    for j in jobs:
        r = results[j['id']]
        gpus.add(r['environment']['gpu'])
        check(j['id'] + ': passed', r['status'] == 'passed' and r['job'] == j and r['rehearsal'] is True)
        check(j['id'] + ': scripts', r['runner_sha256'] == R.file_sha(Path(R.__file__)) and r['execution_core_sha256'] == R.file_sha(Path(R.P.__file__)))
        if j['kind'] == 'train':
            n = j['steps']
            check(j['id'] + ': steps', r['steps_completed'] == n == r['steps_of_execution_code'] and len(r['losses']) == n and len(r['intended_batches']) == n)
            if 'learning_rates' in r:
                lrs = r['learning_rates']
                check(j['id'] + ': linear decay over the steps of the condition',
                      len(lrs) == n and abs(lrs[0] / j['lr'] - 1) < 1e-6 and abs(lrs[-1] / (j['lr'] / n) - 1) < 1e-6)
            rows[j['id']] = dict(steps=n, train_seconds=round(r['train_seconds'], 1), elapsed_seconds=round(r['elapsed_seconds'], 1),
                                 seconds_per_step=round(r['train_seconds'] / n, 3), peak_cuda_allocated_gib=round(r['peak_cuda_allocated_bytes'] / 2 ** 30, 2),
                                 final_state_sha256=r['final_state_sha256'], median_array_hash=r['predictions']['median_array_hash'])
    check('one GPU model, one of the allowed', len(gpus) == 1 and gpus <= set(R.ALLOWED_GPUS) and index['gpu'] in gpus)
    rep = next(j for j in jobs if 'repeat_of' in j)
    a, b = results[rep['id']], results[rep['repeat_of']]
    check('repeat identical bit for bit', a['final_state_sha256'] == b['final_state_sha256'] and a['predictions'] == b['predictions'] and a['losses'] == b['losses'])
    states = {rows[j['id']]['final_state_sha256'] for j in jobs if j['kind'] == 'train' and 'repeat_of' not in j}
    check('the three controls are different trainings', len(states) == 3)
    pilot = None
    if pilot_run:
        p = Path(pilot_run) / 'out/jobs' / f'train_{family}_pilot_01_C_lr1e-06' / 'result.json'
        if p.is_file():
            q = json.loads(p.read_text())
            pilot = dict(job=p.parent.name, gpu=q['environment']['gpu'], same_gpu_model=q['environment']['gpu'] in gpus,
                         identical=q['final_state_sha256'] == b['final_state_sha256'] and q['predictions']['median_array_hash'] == b['predictions']['median_array_hash'])
    return dict(session=session, run_id=index['run_id'], gpu=sorted(gpus), archive_sha256=index['archive_sha256'], status='passed' if all(c['passed'] for c in checks) else 'failed',
                checks=len(checks), failed=[c['check'] for c in checks if not c['passed']], jobs=rows, control_96_steps_against_the_learning_rate_pilot=pilot,
                stages={s['stage']: s['seconds'] for s in json.loads((run / 'evidence/stages.json').read_text())})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--export', action='append', required=True)
    ap.add_argument('--pilot-run')
    ap.add_argument('--dest', default=str(DEST))
    a = ap.parse_args(argv)
    dest = Path(a.dest)
    out = dest / 'summary_v01.json'
    assert not out.exists(), 'summary exists: ' + str(out)
    families = {}
    for item in a.export:
        family, directory = item.split('=', 1)
        families[family] = check_family(family, directory, dest, a.pilot_run)
    summary = dict(summary_id='intensity_wiki_rehearsal_summary_v01', note='engineering rehearsal, not evidence: control trainings on a learning-rate-pilot world',
                   runner_sha256=R.file_sha(Path(R.__file__)), design_sha256=R.file_sha(R.DESIGN), families=families,
                   status='passed' if all(f['status'] == 'passed' for f in families.values()) else 'failed')
    out.write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps({k: (v if k != 'families' else {f: {x: y for x, y in fv.items() if x != 'stages'} for f, fv in v.items()}) for k, v in summary.items()}, indent=1))


if __name__ == '__main__':
    main()
