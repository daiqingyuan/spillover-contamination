"""Check of the engineering rehearsal of the formal language-model runner (not evidence; before the freeze).

Reads the three exports under evidence/llm_module_v01/formal_rehearsal/exports/<family>/, unpacks them into
evidence/llm_module_v01/formal_rehearsal/run_copies/ and writes evidence/llm_module_v01/formal_rehearsal/summary_v01.json.
Checked per family: the run used the rehearsal bundle; an allowed GPU; the five jobs of the rehearsal, all passed and
recorded as completed; runner, design, pilot runner and emulation module of the bundle; the gate; the emulation left the
parameters unchanged and its repeat is identical bit for bit; emulation and training took the same batches and start
with the same loss and gradient norm; the evaluations hold the token offsets of the world and their unit losses recompute.
Compared with earlier sessions: the training job of the control policy against the job of the pilot or of the
learning-rate extension with the same family, world and learning rate (identical bit for bit on the same GPU model).
Only the control policy was run: no exposure effect can be formed from these records.
Usage: LLM_FORMAL_REHEARSAL=1 python3 scripts/check_llm_module_formal_rehearsal_v01.py
"""
from pathlib import Path
import json, math, os

os.environ['LLM_FORMAL_REHEARSAL'] = '1'

import numpy as np

import run_llm_module_formal_v01 as X
import verify_llm_module_pilot_session_v01 as V

R = X.R
ROOT = R.ROOT
HOME = ROOT / 'evidence/llm_module_v01/formal_rehearsal'
BUNDLE = ROOT / 'dist/llm_formal_rehearsal_bundle_manifest_v01.json'
EARLIER = ('evidence/llm_module_v01/pilot/run_copies', 'evidence/llm_module_v01/lr_extension/run_copies')
FILES = dict(runner_sha256='scripts/run_llm_module_formal_v01.py', design_sha256='protocol/llm_module_formal_design_v01.json', pilot_runner_sha256='scripts/run_llm_module_pilot_v01.py',
             emulation_sha256='scripts/llm_module_emulation_v01.py')
require = R.require


def earlier_job(family, world, lr):
    """A passed training job of the control policy with this family, world and learning rate in an earlier verified session."""
    for base in EARLIER:
        for path in sorted((ROOT / base).glob('*/out/jobs/*/result.json')):
            rep = json.loads(path.read_text())
            job = rep.get('job', {})
            if job.get('kind') == 'train' and job.get('family') == family and job.get('world') == world and job.get('policy') == 'C' and job.get('lr') == lr and rep.get('status') == 'passed':
                return path, rep
    return None, None


def check(family, d, man, bundle):
    c = V.Checks()
    folder, index = V.unpack(HOME / 'exports' / family, HOME / 'run_copies')
    session = family + X.REHEARSAL_SUFFIX
    jobs = X.rehearsal_jobs(session, d, man)
    run, gpu = (json.loads((folder / f'evidence/{k}.json').read_text()) for k in ('run', 'gpu'))
    listed, completed = (json.loads((folder / f'evidence/{k}.json').read_text()) for k in ('job_list', 'jobs_completed'))
    c.ok(run['zip_sha256'] == bundle['zip_sha256'] and run['run_id'] == folder.name == index['run_id'] and gpu['name'] in R.ALLOWED_GPUS, 'Bundle, run or GPU')
    c.ok(listed == {session: jobs} and sorted(p.name for p in (folder / 'out/jobs').iterdir()) == sorted(j['id'] for j in jobs), 'Job list')
    c.ok(completed['count'] == len(jobs) - 1 and completed['ended'] == 'all jobs' and completed['nonfinite'] == [], 'Completion record')
    reps = {j['id']: R.read_result(folder / 'out', j['id']) for j in jobs}
    meta, arrays = R.load_world(jobs[0]['world'])
    for job in jobs:
        rep = reps[job['id']]
        c.ok(rep['job'] == job and rep['session'] == session and rep['status'] == 'passed' and rep['formal_rehearsal'] is True and rep['design_frozen'] is False, 'Job record: ' + job['id'])
        c.ok(all(rep[k] == bundle['files'][rel] for k, rel in FILES.items()) and rep['environment']['gpu'] == gpu['name'] and rep['test_mode'] is False, 'Files or GPU of ' + job['id'])
        if job['kind'] == 'gate':
            c.ok(rep['gate_passed'] is True and rep['gate']['bitwise_repeat'] and rep['gate']['weight_files_sha256'] == d['families'][family]['weights'], 'Gate')
            continue
        ev = V.load_evaluation(folder, job['id'], rep, c)
        c.ok(rep['evaluation']['finite'] is True, 'Evaluation of ' + job['id'])
        V.check_evaluation(ev, meta, arrays, family, job['id'], c)
    gate, f_eval, emu, again, train = (reps[j['id']] for j in jobs)
    c.ok(len({r['initial_state_sha256'] for r in reps.values()}) == 1, 'Released weights')
    for rep, job in ((emu, jobs[2]), (again, jobs[3]), (train, jobs[4])):
        c.ok(rep['steps_completed'] == R.STEPS and rep['learning_rates'] == [job['lr'] * max(0.0, (R.STEPS - s) / R.STEPS) for s in range(R.STEPS)]
             and all(math.isfinite(v) for v in rep['losses'] + rep['grad_norms_before_clipping']) and rep['final_state_sha256'] != rep['initial_state_sha256'], 'Log of ' + job['id'])
    c.ok(emu['parameters_unchanged_by_emulation'] is True and emu['displacement_norm'] > 0 and again['repeat'] == dict(of=jobs[2]['id'], identical=True)
         and again['final_state_sha256'] == emu['final_state_sha256'] and again['losses'] == emu['losses'] and again['evaluation']['arrays'] == emu['evaluation']['arrays'], 'Emulation and its repeat')
    c.ok(emu['intended_batches'] == train['intended_batches'] and emu['training_seed'] == train['training_seed'] and emu['losses'][0] == train['losses'][0]
         and emu['grad_norms_before_clipping'][0] == train['grad_norms_before_clipping'][0], 'Emulation and training do not start alike')
    path, before = earlier_job(family, jobs[4]['world'], jobs[4]['lr'])
    c.ok(before is not None, 'No earlier training job to compare with')
    same_gpu = before['environment']['gpu'] == gpu['name']
    identical = bool(before['final_state_sha256'] == train['final_state_sha256'] and before['losses'] == train['losses'] and before['evaluation']['arrays'] == train['evaluation']['arrays'])
    c.ok(identical or not same_gpu, 'The training job differs from the earlier session on the same GPU model')
    loss = lambda rep_id: np.load(folder / 'out/jobs' / rep_id / 'evaluation.npz')['loss_target'].astype(np.float64)
    f, e, t = loss(jobs[1]['id']), loss(jobs[2]['id']), loss(jobs[4]['id'])
    return dict(status='passed', checks=c.n, run_id=run['run_id'], archive_sha256=index['archive_sha256'], gpu=gpu['name'], learning_rate=jobs[4]['lr'],
                seconds=dict(gate=gate['elapsed_seconds'], f_eval=f_eval['elapsed_seconds'], emulation_job=emu['elapsed_seconds'], emulation=emu['emulation_seconds'],
                             training_job=train['elapsed_seconds'], training=train['train_seconds']),
                peak_cuda_allocated_gib=dict(emulation=emu['peak_cuda_allocated_bytes_emulation'] / 2**30, emulation_job=emu['peak_cuda_allocated_bytes'] / 2**30,
                                             training_job=train['peak_cuda_allocated_bytes'] / 2**30),
                repeat_identical=True, parameters_unchanged_by_emulation=True, step0_identical=True,
                earlier_training_job=dict(path=str(path.relative_to(ROOT)), same_gpu_model=same_gpu, identical=identical),
                control_policy_only=dict(note='changes of the unit losses under the control policy (no unit is exposed); engineering agreement of emulation and training, not an exposure effect',
                                         mean_change_emulated=float((e - f).mean()), mean_change_trained=float((t - f).mean()),
                                         relative_l2_difference_of_changes=float(np.linalg.norm((e - f) - (t - f)) / np.linalg.norm(t - f)),
                                         correlation_of_changes=float(np.corrcoef(e - f, t - f)[0, 1])))


def main():
    require(not (HOME / 'summary_v01.json').exists(), 'The summary exists')
    d = X.design()
    man = X.open_worlds(d)
    bundle = json.loads(BUNDLE.read_text())
    require(bundle['mode'] == 'rehearsal' and all(R.file_sha(ROOT / rel) == h for rel, h in bundle['files'].items()), 'The files of the project are not those of the rehearsal bundle')
    families = {f: check(f, d, man, bundle) for f in d['families']}
    summary = dict(result_id='llm_module_formal_rehearsal_summary_v01', status='not evidence', created_utc=R.now(), bundle_zip_sha256=bundle['zip_sha256'],
                   bundle_manifest_sha256=R.file_sha(BUNDLE), design_sha256=bundle['files'][FILES['design_sha256']], runner_sha256=bundle['files'][FILES['runner_sha256']],
                   world=man['world_keys'][0], families=families, script_sha256=R.file_sha(__file__))
    R.write_json(HOME / 'summary_v01.json', summary)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
