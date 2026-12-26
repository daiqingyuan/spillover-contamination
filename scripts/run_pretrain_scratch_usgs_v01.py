"""Session runner of the control pretrained from scratch in the streamflow domain (E8; design
protocol/pretrain_scratch_usgs_design_v01.json).

One process per job, started by the session notebook:
  --session S --list                     prints the jobs of the session as JSON
  --session S --job J --out OUT          runs one job; its record is OUT/jobs/J/result.json
The gates and the training jobs are those of the registered control on Wikipedia page views
(scripts/run_pretrain_scratch_v01.py: gate_corpus, gate_selftest, run_train, called unchanged) with the world pack of this
study in the place of its pack. Jobs of a session, in order: the gate `corpus` (reads the downloaded corpus files, checks every
file and the corpus digest, writes the arrays that the training jobs read), the gate `selftest` (determinism of the training on
this GPU and equality with the reference training: arm Q of the first pilot world for a few steps, hashes only), then the three
arms of the session's worlds at the number of repeats of the design, and one repeated control. Jobs that carry the same `round`
run side by side on the GPU of the session, each in its own process (with_rounds of the registered runner): arm by arm, C first.
A confirmatory session lists its jobs only when the decision of the pilot exists, belongs to this design and says `passed`.

SCRATCH_TEST=1 (tests and the CPU rehearsal only): micro architecture, CPU allowed, the scale given in SCRATCH_TEST_SCALE and
the world pack given in SCRATCH_TEST_PACK; the records say so and are refused by the verifier of formal sessions.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pretrain_scratch_data_v01 as D
import pretrain_scratch_job_v01 as J
import pretrain_scratch_v01 as S
import run_pretrain_scratch_v01 as R0

ROOT = D.ROOT
DESIGN = ROOT / 'protocol/pretrain_scratch_usgs_design_v01.json'
DESIGN_SHA = 'c9dc3f9c0a90dde1b05bf61232b55365dfdb7ecbeebe763f938235a34951f553'   # frozen design (protocol/pretrain_scratch_usgs_freeze_record_v01.json)
PILOT_DECISION = ROOT / 'protocol/pretrain_scratch_usgs_pilot_decision_v01.json'     # written from the verified pilot session
FREEZE_RECORD = ROOT / 'protocol/pretrain_scratch_usgs_freeze_record_v01.json'
REGISTRATION = ROOT / 'protocol/pretrain_scratch_usgs_osf_registration_v01.json'     # written after the registration of the freeze was read back
TEST = R0.TEST
PACK = Path(os.environ['SCRATCH_TEST_PACK']) if TEST and os.environ.get('SCRATCH_TEST_PACK') else ROOT / 'data/controlled/pretrain_scratch_usgs_v01'
SOURCES = ('run_pretrain_scratch_usgs_v01.py', 'run_pretrain_scratch_v01.py', 'pretrain_scratch_job_v01.py', 'pretrain_scratch_data_v01.py', 'pretrain_scratch_v01.py')
KINDS = ('pilot', 'confirmatory')
require = S.require
now, file_sha, write_json = R0.now, R0.file_sha, R0.write_json


def configure():
    """The functions of the registered runner read its module constants: the world pack and the design hash of this study."""
    R0.PACK, R0.DESIGN_SHA = PACK, DESIGN_SHA


def design():
    d = json.loads(DESIGN.read_text(encoding='utf-8'))
    require(DESIGN_SHA is None or file_sha(DESIGN) == DESIGN_SHA, 'The design differs from the frozen design')
    t = d['training']
    require((J.LEARNING_RATE, J.WARMUP, J.WEIGHT_DECAY, J.MAX_GRAD_NORM, J.BATCH) == (t['learning_rate'], t['warmup_steps'], t['weight_decay'], t['max_grad_norm'], t['batch']),
            'The training constants of the job module differ from the design')
    require(d['model']['sizes']['tiny'] == S.TINY and (d['model']['context'], d['model']['horizon']) == (S.CONTEXT, S.HORIZON), 'The model of the design differs from the model module')
    if TEST:
        d = dict(d, test_scale=json.loads(os.environ['SCRATCH_TEST_SCALE']))
    return d


def frozen(d):
    return DESIGN_SHA is not None and str(d.get('status', '')).startswith('frozen')


def require_frozen_files():
    """For the local tools of the formal stages (bundles, verification, analysis): the design, the runner, the scripts, the base
    files, the corpus plan and the world pack equal the freeze record. Returns the record."""
    require(FREEZE_RECORD.exists() and DESIGN_SHA is not None, 'The study is not frozen')
    rec = json.loads(FREEZE_RECORD.read_text(encoding='utf-8'))
    require(rec['design']['sha256'] == DESIGN_SHA == file_sha(DESIGN), 'The design differs from the freeze record')
    require(file_sha(ROOT / rec['runner']['path']) == rec['runner']['sha256'], 'The runner differs from the freeze record')
    for group in ('scripts', 'base_files'):
        for rel, digest in rec[group].items():
            require(file_sha(ROOT / rel) == digest, 'A file differs from the freeze record: ' + rel)
    require(file_sha(ROOT / rec['corpus']['plan']) == rec['corpus']['plan_sha256'], 'The corpus plan differs from the freeze record')
    pack = ROOT / rec['world_pack']['path']
    require(file_sha(pack / 'manifest.json') == rec['world_pack']['manifest_sha256'] and file_sha(pack / 'worlds_v01.npz') == rec['world_pack']['worlds_sha256'],
            'The world pack differs from the freeze record')
    return rec


def require_registration():
    """Formal bundles are built after the registration of the freeze: its record names the freeze record that was registered."""
    require(REGISTRATION.exists(), 'No registration record: the registration of the freeze comes first')
    reg = json.loads(REGISTRATION.read_text(encoding='utf-8'))
    require(reg.get('freeze_record_sha256') == file_sha(FREEZE_RECORD) and reg.get('design_sha256') == DESIGN_SHA
            and str(reg.get('registration_url', '')).startswith('https://osf.io/'), 'The registration record does not belong to this freeze')
    return reg


def require_pilot_passed():
    """The confirmatory stage follows a pilot that passed: its decision belongs to this design and says so."""
    require(PILOT_DECISION.exists(), 'No decision of the pilot: the pilot comes first')
    r = json.loads(PILOT_DECISION.read_text(encoding='utf-8'))
    require(r.get('design_sha256') == DESIGN_SHA and r.get('passes') is True, 'The pilot did not pass or its decision belongs to another design')
    return r


def job_list(session, d=None):
    d = d or design()
    require(session in d['sessions'], 'Unknown session: ' + session)
    s = d['sessions'][session]
    require(s['kind'] in KINDS, 'Unknown kind of session: ' + str(s['kind']))
    if s['kind'] == 'confirmatory' and not TEST:
        require_pilot_passed()
    repeats = int(d['test_scale']['repeats']) if TEST else int(d['exposure']['repeats'])
    steps = R0.steps_of(d)
    gates = [dict(id='gate_corpus', kind='gate', gate='corpus'), dict(id='gate_selftest', kind='gate', gate='selftest')]
    jobs = [dict(id=f'{w}_{arm}_r{repeats}', kind='train', world=w, arm=arm, repeats=repeats, size='tiny', steps=steps) for w in s['worlds'] for arm in S.ARMS]
    first = jobs[0]
    return gates + R0.with_rounds(jobs, dict(first, id=first['id'] + '_repeat', kind='repeat', repeat_of=first['id']), d['execution']['parallel'])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True)
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--job')
    ap.add_argument('--out', type=Path)
    a = ap.parse_args(argv)
    d = design()
    configure()
    if a.list:
        print(json.dumps(job_list(a.session, d)))
        return
    require(TEST or frozen(d), 'The design of the study is not frozen')
    require(not R0.REHEARSAL, 'This study has no rehearsal mode')
    require(a.job is not None and a.out is not None, '--job and --out are required')
    jobs = {j['id']: j for j in job_list(a.session, d)}
    require(a.job in jobs, 'Unknown job for this session')
    job = jobs[a.job]
    out = a.out / 'jobs' / a.job
    out.mkdir(parents=True, exist_ok=False)
    scripts = Path(__file__).resolve().parent
    report = dict(job=job, session=a.session, status='running', started_utc=now(), test_mode=TEST, rehearsal=False, design_sha256=DESIGN_SHA,
                  sources={n: file_sha(scripts / n) for n in SOURCES}, pack_sha256=json.loads((PACK / 'manifest.json').read_text())['worlds_sha256'])
    write_json(out / 'result.json', report)
    t0 = time.monotonic()
    try:
        if job.get('gate') == 'corpus':
            report['environment'] = dict(python=sys.version.split()[0], numpy=np.__version__, pyarrow=__import__('pyarrow').__version__, gpu=os.environ.get('SCRATCH_GPU_NAME', 'not used'))
            R0.gate_corpus(a.out, d, report)
            report['gate_passed'] = True
        else:
            env = report['environment'] = R0.environment()
            if job.get('gate') == 'selftest':
                R0.gate_selftest(a.out, d, report, env)
            else:
                R0.run_train(job, a.out, d, report, env)
        report['status'] = 'passed'
    except BaseException as exc:
        report.update(status='nonfinite' if isinstance(exc, FloatingPointError) else 'failed', error_type=type(exc).__name__, error_message=str(exc),
                      traceback=traceback.format_exc())
        raise
    finally:
        report.update(finished_utc=now(), elapsed_seconds=time.monotonic() - t0)
        write_json(out / 'result.json', report)
        print(json.dumps(dict(job=a.job, status=report['status'], seconds=round(report['elapsed_seconds'], 1))), flush=True)


if __name__ == '__main__':
    main()
