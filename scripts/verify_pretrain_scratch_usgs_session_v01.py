"""Verifies the export of one session of the control pretrained from scratch in the streamflow domain (E8) and keeps a copy
of the run.

The checks are those of the verifier of the registered control on Wikipedia page views
(scripts/verify_pretrain_scratch_session_v01.verify, called unchanged; its module text lists them: archive, bundle, GPU,
environment, corpus files, job list, sources, gates, training, arms, repeat, rounds, run), applied with the design, the world
pack, the partner worlds, the job list and the bundle of this study. The job list is the list of the runner of this study: the
three arms of the session's worlds at the number of repeats of the design and one repeated control; a run that lacks a job, or
holds a job that did not pass, is refused, so an incomplete run of a session is never accepted. A confirmatory session is
verified only when the decision of the pilot says `passed`.
Usage: python3 scripts/verify_pretrain_scratch_usgs_session_v01.py --session S --export DIR [--dest DIR]
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pretrain_scratch_data_v01 as D
import pretrain_scratch_v01 as S
import run_pretrain_scratch_usgs_v01 as R
import verify_pretrain_scratch_session_v01 as V0

ROOT = D.ROOT
EVIDENCE = ROOT / 'evidence/pretrain_scratch_usgs_v01'
require = S.require
read = V0.read


def manifest_path(stage):
    return ROOT / f'dist/pretrain_scratch_usgs_{stage}_bundle_manifest_v01.json'


def record_path(session, evidence=EVIDENCE):
    return Path(evidence) / 'sessions' / f'{session}_verification.json'


def configure(d):
    """The registered verifier reads the world pack and the design hash from the registered runner and the partner worlds from
    the registered data module: those of this study are put in their place."""
    R.configure()
    D.PARTNER = dict(d['worlds']['partner'])


def verify(session, run, d, manifest, expected_jobs, allow_test=False):
    require(session in d['sessions'], 'Unknown session: ' + session)
    stage = d['sessions'][session]['kind']
    configure(d)
    out = V0.verify(session, run, d, manifest, expected_jobs, stage, allow_test=allow_test)
    require(out['worlds'] == sorted(d['sessions'][session]['worlds']) and len(out['training_jobs']) == 3 * len(out['worlds']) + 1 and out['repeats_identical'] == 1,
            'The session did not train the three arms of its worlds and one repeated control')
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True)
    ap.add_argument('--export', type=Path, required=True)
    ap.add_argument('--dest', type=Path, default=EVIDENCE / 'run_copies')
    a = ap.parse_args(argv)
    record = record_path(a.session)
    require(not record.exists(), 'Verification record exists')
    d = R.design()                                                             # refuses a design that differs from the frozen one
    require(R.frozen(d) and not R.TEST, 'The design is not frozen, or test mode')
    require(a.session in d['sessions'], 'Unknown session: ' + a.session)
    stage = d['sessions'][a.session]['kind']
    R.require_frozen_files()
    manifest = read(manifest_path(stage))
    require(manifest['design_sha256'] == R.DESIGN_SHA and all(manifest['files'][p] == D.file_sha(ROOT / p) for p in manifest['files'] if p.startswith('scripts/')),
            'The bundle does not hold the frozen design and scripts')
    idx, data = V0.reassemble(a.export)
    run, n = V0.extract(data, idx, a.dest)
    out = verify(a.session, run, d, manifest, R.job_list(a.session, d))
    out.update(status='passed_session_export_verification', created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), archive_sha256=idx['archive_sha256'],
               archive_bytes=idx['archive_bytes'], parts=len(idx['parts']), extracted_files=n, run_copy=str(run.relative_to(ROOT)) if run.resolve().is_relative_to(ROOT) else str(run),
               verifier_sha256=D.file_sha(Path(__file__)), registered_verifier_sha256=D.file_sha(Path(V0.__file__)), evidence=True)
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
