#!/usr/bin/env python3
"""Step-0 values of the control trainings of the exposure-intensity study, for the step-0 check of the emulation under its
conditions (E1, protocol/gradpred_intensity_design_v01.json). Reads only the verified run copies of the six intensity
sessions (evidence/intensity_wiki_v01/sessions/*_verification.json name them); writes once
protocol/gradpred_intensity_step0_reference_v01.json.

Per family, world and control job (B, A9, D, LP, LM; the controls of A1 and D1 are those of B and D): the loss of the first
batch and the gradient norm the training job logged at step 0 (TimesFM 2.5: before clipping; Chronos-2: after its native
clipping, so it is recorded and not compared), and the SHA-256 of the job record they come from. The controls of LP and LM
train on the batches of B from the same base model, so their step-0 values must equal those of B; the script requires it.

Usage: python3 scripts/extract_intensity_step0_v01.py
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, sys

ROOT = Path(__file__).resolve().parents[1]
SESSIONS = ROOT / 'evidence/intensity_wiki_v01/sessions'
OUT = ROOT / 'protocol/gradpred_intensity_step0_reference_v01.json'
FAMILIES = ('chronos2', 'timesfm25')
CONTROLS = ('B', 'A9', 'D', 'LP', 'LM')
NORM_KEY = dict(chronos2='grad_norms_after_native_clipping', timesfm25='grad_norms_before_clipping')
WORLDS = tuple(f'world_{i:02d}' for i in range(1, 17))


def require(ok, msg):
    if not ok:
        raise SystemExit('STOP: ' + msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    require(not OUT.exists(), f'{OUT.relative_to(ROOT)} exists')
    out = dict(reference_id='gradpred_intensity_step0_reference_v01', created_utc=datetime.now(timezone.utc).isoformat(),
               script_sha256=sha(Path(__file__)), source='verified run copies of the exposure-intensity sessions',
               norm_logged=NORM_KEY, sessions={}, values={f: {} for f in FAMILIES})
    for path in sorted(SESSIONS.glob('*_verification.json')):
        rec = json.loads(path.read_text())
        require(rec['status'] == 'passed_session_export_verification', 'Session not verified: ' + path.name)
        family = rec['family']
        require(family in FAMILIES, 'Unknown family: ' + family)
        run = ROOT / rec['run_copy']
        require(run.name == rec['run_id'] and (run / 'out/jobs').is_dir(), 'Run copy missing: ' + rec['run_id'])
        out['sessions'][rec['session']] = dict(run_id=rec['run_id'], verification_record_sha256=sha(path))
        for job in sorted((run / 'out/jobs').iterdir()):
            parts = job.name.split('_')
            if not (job.name.startswith(f'train_{family}_world_') and job.name.endswith('_C')):
                continue
            world, condition = f'{parts[2]}_{parts[3]}', parts[4]
            if condition not in CONTROLS:
                continue
            r = json.loads((job / 'result.json').read_text())
            require(r['status'] == 'passed' and r['job']['condition'] == condition and r['job']['world'] == world and r['job']['policy'] == 'C',
                    'Job record differs from its folder: ' + job.name)
            require(world not in out['values'][family] or condition not in out['values'][family][world], 'Job in two sessions: ' + job.name)
            out['values'][family].setdefault(world, {})[condition] = dict(
                job=job.name, session=rec['session'], loss=float(r['losses'][0]), grad_norm=float(r[NORM_KEY[family]][0]),
                learning_rate=float(r['job']['lr']), steps=int(r['job']['steps']), result_sha256=sha(job / 'result.json'))
    for f in FAMILIES:
        require(sorted(out['values'][f]) == list(WORLDS), 'Worlds missing for ' + f)
        for w in WORLDS:
            v = out['values'][f][w]
            require(sorted(v) == sorted(CONTROLS), f'Controls missing: {f} {w}')
            for c in ('LP', 'LM'):
                require(v[c]['loss'] == v['B']['loss'] and v[c]['grad_norm'] == v['B']['grad_norm'],
                        f'Step 0 of the control of {c} differs from that of B: {f} {w}')
    OUT.write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(dict(out=str(OUT.relative_to(ROOT)), sha256=sha(OUT), sessions=sorted(out['sessions'])), indent=1))


if __name__ == '__main__':
    main()
