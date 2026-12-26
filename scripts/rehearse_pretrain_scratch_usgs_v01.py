"""CPU rehearsal of the control pretrained from scratch in the streamflow domain (E8): the whole chain in test mode.

A micro model (not the study's architecture) is trained for a few hundred steps on a toy corpus with the stand-in pack: the
material of the two pilot worlds under the names of all worlds, each with its own training seed. The material of the
confirmatory worlds does not enter. For each of the six sessions of the design, in order: the job list of the runner, every
job as its own process, the records that a session notebook writes, the export, its reassembly and extraction, and the session
verifier in test mode. After the pilot session: the pilot rule and its decision. After the five confirmatory sessions: the
confirmatory analysis and the exploratory record of the pilot worlds. The numbers have no scientific meaning and are not
results of the study; the summary lists the ones that were computed.

Usage: python3 scripts/rehearse_pretrain_scratch_usgs_v01.py WORK [SECONDS]
       WORK is a folder outside the project; a call continues where the previous one stopped and returns after about SECONDS.
"""
from __future__ import annotations

import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

SCALE = dict(steps=300, batch=16, repeats=3, size='tiny', selftest_steps=10, selftest_batch=8, selftest_repeats=1)
HERE = Path(__file__).resolve().parent
RUNNER = HERE / 'run_pretrain_scratch_usgs_v01.py'
now = lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    work, budget = Path(argv[0]).resolve(), float(argv[1]) if len(argv) > 1 else 120.0
    t0 = time.monotonic()
    work.mkdir(parents=True, exist_ok=True)
    os.environ.update(SCRATCH_TEST='1', SCRATCH_TEST_SCALE=json.dumps(SCALE), SCRATCH_CORPUS_DIR=str(work / 'raw'), SCRATCH_TEST_PLAN=str(work / 'plan.json'),
                      SCRATCH_TEST_PACK=str(work / 'pack'), PYTHONDONTWRITEBYTECODE='1')
    sys.path.insert(0, str(HERE))
    import analyze_pretrain_scratch_usgs_v01 as A
    import pretrain_scratch_data_v01 as D
    import pretrain_scratch_usgs_standin_v01 as T
    import run_pretrain_scratch_usgs_v01 as R
    import verify_pretrain_scratch_session_v01 as V0
    import verify_pretrain_scratch_usgs_session_v01 as V
    assert R.TEST and work != D.ROOT and D.ROOT not in work.parents, 'The rehearsal works outside the project, in test mode'
    if not (work / 'pack').exists():
        T.toy_plan(work)
        T.stand_in_pack(work / 'pack')
    pack = json.loads((work / 'pack/manifest.json').read_text())
    d = R.design()
    d = dict(d, worlds=dict(d['worlds'], pack_sha256=pack['worlds_sha256']))
    evidence = work / 'evidence'

    def verified_record(session):
        return evidence / 'sessions' / f'{session}_verification.json'

    for session in d['sessions']:
        if verified_record(session).exists():
            continue
        run = work / 'runs' / f'pretrain_scratch_{session}_T'
        out = run / 'out'
        out.mkdir(parents=True, exist_ok=True)
        if not (run / 'started.json').exists():
            (run / 'started.json').write_text(json.dumps(dict(started_utc=now())))
        jobs = json.loads(subprocess.run([sys.executable, str(RUNNER), '--session', session, '--list'], capture_output=True, text=True, check=True, env=os.environ).stdout)
        for job in jobs:
            result = out / 'jobs' / job['id'] / 'result.json'
            if result.exists():
                assert json.loads(result.read_text())['status'] == 'passed', 'A job of an earlier call did not pass: ' + job['id']
                continue
            if time.monotonic() - t0 > budget:
                print(json.dumps(dict(status='continue', session=session, next_job=job['id'])))
                return
            p = subprocess.run([sys.executable, str(RUNNER), '--session', session, '--job', job['id'], '--out', str(out)], capture_output=True, text=True, env=os.environ)
            assert p.returncode == 0, p.stdout[-500:] + p.stderr[-1500:]
        manifest = T.evidence_files(run, session, jobs, started_utc=json.loads((run / 'started.json').read_text())['started_utc'], run_id=run.name)
        idx, data = V0.reassemble(T.export_of(run, work / 'exports' / session, run.name))
        copy, n = V0.extract(data, idx, work / 'copies')
        rec = V.verify(session, copy, d, manifest, jobs, allow_test=True)
        rec.update(status='passed_session_export_verification', evidence=True, rehearsal=True, run_copy=str(copy), extracted_files=n, verifier_sha256=D.file_sha(V.__file__), created_utc=now())
        verified_record(session).parent.mkdir(parents=True, exist_ok=True)
        verified_record(session).write_text(json.dumps(rec, indent=1) + '\n')
        if d['sessions'][session]['kind'] == 'pilot':
            res = A.pilot_result(d, evidence=evidence, pack=work / 'pack')
            A.dump(evidence / 'pilot/PILOT.json', res)
            A.dump(work / 'decision.json', dict(design_sha256=R.DESIGN_SHA, passes=True, rule_passes=res['passes'], conditions=res['rule']['conditions'], created_utc=now(),
                                              note='rehearsal: the confirmatory sessions run whatever the toy pilot says'))
    if not (evidence / 'analysis/RESULT.json').exists():
        res = A.confirmatory_result(d, json.loads((work / 'decision.json').read_text()), evidence=evidence, pack=work / 'pack')
        A.dump(evidence / 'analysis/RESULT.json', res)
        A.dump(evidence / 'exploratory/PILOT_WORLDS.json', A.pilot_worlds_result(d, evidence=evidence, pack=work / 'pack'))
    pilot, res = json.loads((evidence / 'pilot/PILOT.json').read_text()), json.loads((evidence / 'analysis/RESULT.json').read_text())
    sessions = {s: json.loads(verified_record(s).read_text()) for s in d['sessions']}
    summary = dict(
        record_id='pretrain_scratch_usgs_rehearsal_cpu_v01', created_utc=now(), status='engineering rehearsal on CPU in test mode; not evidence',
        model='micro architecture of the test mode (d_model 32, one encoder and one decoder layer); not the architecture of the study',
        corpus='toy corpus of generated series (30 and 12 series)', scale=SCALE,
        worlds='stand-in pack: the material of world_01 and world_02 under the names of all worlds, each with its own training seed; no material of a confirmatory world',
        design_sha256_at_the_rehearsal=D.file_sha(R.DESIGN), design_status=d.get('status'),
        sources={n: D.file_sha(HERE / n) for n in sorted(set(R.SOURCES) | set(A.SOURCES) | {'verify_pretrain_scratch_usgs_session_v01.py', 'verify_pretrain_scratch_session_v01.py',
                                                                                              'pretrain_scratch_usgs_standin_v01.py', 'rehearse_pretrain_scratch_usgs_v01.py'})},
        sessions={s: dict(jobs=v['jobs'], worlds=v['worlds'], training_jobs=len(v['training_jobs']), repeats_identical=v['repeats_identical'], extracted_files=v['extracted_files'])
                  for s, v in sessions.items()},
        training_jobs=sum(len(v['training_jobs']) for v in sessions.values()),
        toy_numbers_computed=dict(
            note='computed from micro models on the material of the pilot worlds; they say nothing about the study',
            pilot=dict(passes=pilot['passes'], conditions=pilot['rule']['conditions'], tau=pilot['rule']['tau'], tau_interval=pilot['rule']['tau_interval'], placebo=pilot['rule']['placebo'],
                       control_mean=pilot['rule']['control_mean'], seasonal_naive_mean=pilot['rule']['seasonal_naive_mean'], last_value_mean=pilot['rule']['last_value_mean'],
                       public_mean=pilot['rule']['public_mean']),
            confirmatory=dict(readings=res['readings'], interpretable=res['interpretable'], competence=res['competence'],
                              tests={k: dict(mean=v['mean'], p_two_sided=v['p_two_sided'], worlds_below_0=v['worlds_below_0']) for k, v in res['tests'].items()})))
    A.dump(work / 'REHEARSAL_RESULT.json', summary)
    print(json.dumps(dict(status='done', training_jobs=summary['training_jobs'], sessions=list(sessions), readings=res['readings'], pilot_passes=pilot['passes'])))


if __name__ == '__main__':
    main()
