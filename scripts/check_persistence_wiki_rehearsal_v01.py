"""Checks the exports of the engineering rehearsal of the persistence study and writes a summary. Not evidence: the
rehearsal trains the control on a learning-rate-pilot world (reserve pages only).

Usage: python3 scripts/check_persistence_wiki_rehearsal_v01.py --export chronos2=DIR --export timesfm25=DIR --pilot-run DIR
Each DIR holds export_index.json and the parts of one rehearsal session. --pilot-run: the run copy of the learning-rate pilot
(evidence/tpami_lr_pilot_v01b_run_copies/<run id>), whose control job on the same world at the learning rate of the family
the exposure phase must equal bit for bit (design, rehearsal).
Checks per family: every job passed, as a rehearsal, with the runner and the execution code that are here, on one allowed GPU
model; F equals F of the pilot; exposure phase: 96 steps, losses, intended batches, learning rates (when recorded) from the
learning rate to zero, the Chronos-2 audit ledger passed, state and predictions at k000 and losses equal to the pilot job;
background phase: starts from the exposure state, 384 steps, losses, intended batches, learning rates (when recorded) from the
learning rate to zero over 384 steps, the Chronos-2 audit ledger passed, the states after 128 and 256 steps kept; four
checkpoints with pairwise different states, each with its prediction file; the repeat identical bit for bit. The job checks of
the session verifier (check_training, load_predictions; scripts/verify_persistence_wiki_session_v01.py) are applied to the
records of the rehearsal, and the session files are checked for the fields that the verifier reads.
"""
from pathlib import Path
import argparse, hashlib, io, json, os, sys, tarfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
os.environ['PERSISTENCE_REHEARSAL'] = '1'
import run_persistence_wiki_v01 as R

DEST = ROOT / 'evidence/persistence_wiki_v01/rehearsal'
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


def linear(lrs, lr, n):
    return isinstance(lrs, list) and len(lrs) == n and all(abs(lrs[s] / (lr * (n - s) / n) - 1) < 1e-6 for s in range(n))


def predictions_ok(folder, rec):
    path = folder / 'predictions.npz'
    if not path.is_file() or R.file_sha(path) != rec['file_sha256']:
        return False
    with np.load(path, allow_pickle=False) as z:
        m = z['median']
    return m.dtype == np.float32 and m.shape == (3, 64, R.P.H_LEN) and bool(np.isfinite(m).all()) and R.P.array_hash(m) == rec['median_array_hash']


SESSION_FIELDS = {'evidence/run.json': ('run_id', 'zip_name', 'zip_sha256', 'started_utc'), 'evidence/gpu.json': ('name', 'bound_for_all_jobs'),
                  'evidence/jobs_completed.json': ('count', 'session', 'nonfinite_jobs', 'finished_utc'),
                  'evidence/chronos2_gate/result.json': ('status', 'actual_verified_optimizer_updates', 'base_all_state_unchanged', 'base_initial_state_sha256',
                                                         'base_final_state_sha256', 'clone_parameters_changed', 'clone_final_state_sha256')}


def verifier_accepts(family, session, jobs, results, run):
    """The job checks of the session verifier applied to the records of the rehearsal (inputs of the rehearsal)."""
    import verify_persistence_wiki_session_v01 as V
    man, man_sha = R.inputs_manifest()
    saved, out = R.INPUTS, {}
    R.INPUTS = R.REHEARSAL_INPUTS
    try:
        for j in jobs:
            r, dd = results[j['id']], run / 'out/jobs' / j['id']
            try:
                R.require(r['job'] == j and r['session'] == session and r['inputs_manifest_sha256'] == man_sha and all(k in r for k in V.SOURCES)
                          and r.get('test_mode') in (None, False) and V.utc(r['started_utc']) < V.utc(r['finished_utc']), 'job fields')
                if j['kind'] == 'gate':
                    R.require(r.get('gate_passed') is True and isinstance(r.get('selftest'), dict), 'gate fields')
                else:
                    R.require(r['training_seed'] == man['worlds'][j['world']]['training_seed'] and isinstance(r.get('initial_state_sha256'), str), 'seed or initial state')
                if j['kind'] == 'train':
                    for k in V.check_training(j, r, dd, man, family):
                        V.load_predictions(run, j['id'], r, k)
                elif j['kind'] == 'base_eval':
                    V.load_predictions(run, j['id'], r)
                out[j['id']] = 'accepted'
            except Exception as exc:   # reported, not raised: the summary lists every refusal
                out[j['id']] = f'refused: {type(exc).__name__}: {exc}'
    finally:
        R.INPUTS = saved
    return out


def check_family(family, directory, dest, pilot_run):
    index, run = unpack(Path(directory), dest)
    session = f'{family}_per_rehearsal'
    assert index['run_id'].startswith('persistence_wiki_' + session + '_'), 'the export belongs to another session'
    jobs = R.job_list(session)
    assert json.loads((run / 'evidence/job_list.json').read_text()) == jobs, 'job list of the run differs from the runner'
    results = {j['id']: json.loads((run / 'out/jobs' / j['id'] / 'result.json').read_text()) for j in jobs}
    checks, gpus, rows = [], set(), {}
    pilot = Path(pilot_run) / 'out/jobs'

    def check(name, ok):
        checks.append(dict(check=name, passed=bool(ok)))

    for j in jobs:
        r, dd = results[j['id']], run / 'out/jobs' / j['id']
        gpus.add((r.get('environment') or {}).get('gpu'))
        check(j['id'] + ': passed', r['status'] == 'passed' and r['job'] == j and r['rehearsal'] is True)
        check(j['id'] + ': scripts', r['runner_sha256'] == R.file_sha(Path(R.__file__)) and r['execution_core_sha256'] == R.file_sha(Path(R.P.__file__)))
        if j['kind'] == 'base_eval':
            q = json.loads((pilot / f"F_{family}_pilot_01" / 'result.json').read_text())
            check(j['id'] + ': predictions', predictions_ok(dd, r['predictions']))
            check(j['id'] + ': equal to F of the learning-rate pilot', q['predictions']['median_array_hash'] == r['predictions']['median_array_hash'])
        if j['kind'] != 'train':
            continue
        exp, bg, ck = r['exposure'], r['background'], r['checkpoints']
        check(j['id'] + ': exposure phase of 96 steps', exp['steps_completed'] == R.STEPS_EXPOSURE == r['steps_of_execution_code']
              and len(exp['losses']) == R.STEPS_EXPOSURE and len(exp['intended_batches']) == R.STEPS_EXPOSURE)
        check(j['id'] + ': background phase of 384 steps from the exposure state', bg['steps_completed'] == R.STEPS_BACKGROUND
              and len(bg['losses']) == R.STEPS_BACKGROUND and len(bg['intended_batches']) == R.STEPS_BACKGROUND
              and bg['initial_state_sha256'] == exp['final_state_sha256'] != bg['final_state_sha256'])
        for name, ph, n in (('exposure', exp, R.STEPS_EXPOSURE), ('background', bg, R.STEPS_BACKGROUND)):
            if 'learning_rates' in ph:
                check(f"{j['id']}: learning rate of the {name} phase decays linearly to zero over {n} steps", linear(ph['learning_rates'], j['lr'], n))
            if family == 'chronos2':
                ledger = dd / f'audit_{name}.json'
                check(f"{j['id']}: Chronos-2 audit of the {name} phase", ledger.is_file() and json.loads(ledger.read_text()).get('status') == 'passed')
        kept = bg.get('kept_state_sha256', bg.get('saved_state_sha256'))
        states = dict(k000=exp['final_state_sha256'], k128=kept.get('128'), k256=kept.get('256'), k384=bg['final_state_sha256'])
        check(j['id'] + ': four checkpoints with the states of the phases, pairwise different',
              sorted(ck) == list(R.CHECKPOINTS) and all(ck[k]['state_sha256'] == states[k] for k in R.CHECKPOINTS) and len(set(states.values())) == 4)
        check(j['id'] + ': prediction file of every checkpoint', all(predictions_ok(dd / k, ck[k]['predictions']) for k in R.CHECKPOINTS))
        check(j['id'] + ': no model weights kept', not (dd / 'tmp_models').exists())
        q = json.loads((pilot / f"train_{family}_pilot_01_C_lr1e-06" / 'result.json').read_text())
        same = dict(state=q['final_state_sha256'] == exp['final_state_sha256'],
                    predictions=q['predictions']['median_array_hash'] == ck['k000']['predictions']['median_array_hash'], losses=q['losses'] == exp['losses'])
        check(j['id'] + ': exposure phase equal to the learning-rate pilot job bit for bit', all(same.values()))
        rows[j['id']] = dict(exposure_train_seconds=round(exp['train_seconds'], 1), background_train_seconds=round(bg['train_seconds'], 1),
                             elapsed_seconds=round(r['elapsed_seconds'], 1), peak_cuda_allocated_gib=round(r['peak_cuda_allocated_bytes'] / 2 ** 30, 2),
                             states=states, k_median_array_hash={k: ck[k]['predictions']['median_array_hash'] for k in R.CHECKPOINTS},
                             against_the_learning_rate_pilot=dict(same, job=q['job']['id'] if isinstance(q.get('job'), dict) else None,
                                                                  gpu=(q.get('environment') or {}).get('gpu')),
                             first_and_last_loss=dict(exposure=[exp['losses'][0], exp['losses'][-1]], background=[bg['losses'][0], bg['losses'][-1]]))
    check('one GPU model, one of the allowed', len(gpus) == 1 and gpus <= set(R.ALLOWED_GPUS) and index['gpu'] in gpus)
    fields = {rel: all(k in json.loads((run / rel).read_text()) for k in keys) for rel, keys in SESSION_FIELDS.items() if (run / rel).is_file()}
    stages = json.loads((run / 'evidence/stages.json').read_text())
    check('session files with the fields the verifier reads', len(fields) == len(SESSION_FIELDS) and all(fields.values())
          and all('stage' in x and 'returncode' in x for x in stages) and 'gate_chronos2_two_updates' in [x['stage'] for x in stages])
    accepted = verifier_accepts(family, session, jobs, results, run)
    check('records accepted by the job checks of the session verifier', all(v == 'accepted' for v in accepted.values()))
    rep = next(j for j in jobs if 'repeat_of' in j)
    a, b = results[rep['id']], results[rep['repeat_of']]
    outcome = lambda x: ({k: (v['state_sha256'], v['predictions']) for k, v in x['checkpoints'].items()}, x['exposure']['losses'], x['background']['losses'])
    check('repeat identical bit for bit', outcome(a) == outcome(b))
    return dict(session=session, run_id=index['run_id'], gpu=sorted(gpus), archive_sha256=index['archive_sha256'],
                status='passed' if all(c['passed'] for c in checks) else 'failed', checks=len(checks),
                failed=[c['check'] for c in checks if not c['passed']], jobs=rows, verifier_job_checks=accepted,
                stages={s['stage']: s['seconds'] for s in json.loads((run / 'evidence/stages.json').read_text())})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--export', action='append', required=True)
    ap.add_argument('--pilot-run', required=True)
    ap.add_argument('--dest', default=str(DEST))
    a = ap.parse_args(argv)
    dest = Path(a.dest)
    out = dest / 'summary_v03.json'   # the rehearsal with the notebooks of bundle v03 (earlier attempts: attempt1_v01.json, attempt2_v02.json)
    assert not out.exists(), 'summary exists: ' + str(out)
    families = {}
    for item in a.export:
        family, directory = item.split('=', 1)
        families[family] = check_family(family, directory, dest, a.pilot_run)
    summary = dict(summary_id='persistence_wiki_rehearsal_summary_v03',
                   note='engineering rehearsal, not evidence: the control on a learning-rate-pilot world, exposure and background phases',
                   runner_sha256=R.file_sha(Path(R.__file__)), design_sha256=R.file_sha(R.DESIGN), inputs_manifest_sha256=R.inputs_manifest()[1],
                   pilot_run=Path(a.pilot_run).name, families=families,
                   status='passed' if all(f['status'] == 'passed' for f in families.values()) else 'failed')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps({k: (v if k != 'families' else {f: {x: y for x, y in fv.items() if x not in ('stages', 'jobs')} for f, fv in v.items()})
                      for k, v in summary.items()}, indent=1))


if __name__ == '__main__':
    main()
