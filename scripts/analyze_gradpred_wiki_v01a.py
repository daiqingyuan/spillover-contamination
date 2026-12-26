"""Analysis of gate G0 under amendment A; runs once.

Amendment: protocol/gradpred_wiki_design_v01_amendment_a.json, frozen with this script before any amended job and
before any score (protocol/gradpred_wiki_amendment_a_freeze_record_v01.json). Everything that produces a number is
the frozen analysis (scripts/analyze_gradpred_wiki_v01.analyze, called unchanged): scoring, pooling, bootstrap, the two
criteria, the descriptive comparisons. What differs is where the TiRex forecasts come from and how those sessions are
verified: fast3 is verified as frozen; TiRex comes from the sessions tirex_a1 and tirex_a2 of
scripts/run_gradpred_wiki_v01a.py, verified here against the amended job list, sources and bundle. For an amended job
the composition of the frozen core is a record (it may exceed the frozen tolerance), not a requirement. One rule is
added before anything is written: the base forecasts saved by every emulation job must agree with the base forecasts
of the main grid for the same family and world (relative L2 difference at most BINDING_TOLERANCE), which ties every
saved array to its world. The output folder is fixed (OUT_DIR).
Usage: python3 scripts/analyze_gradpred_wiki_v01a.py --export fast3=DIR --export tirex_a1=DIR --export tirex_a2=DIR
"""
from pathlib import Path, PurePosixPath
import argparse, io, json, sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import analyze_gradpred_wiki_v01 as A1
import run_gradpred_wiki_v01a as RA

R, AN, M, X = A1.R, A1.AN, A1.M, A1.X
FREEZE_A = ROOT / 'protocol/gradpred_wiki_amendment_a_freeze_record_v01.json'
MANIFEST_A = ROOT / 'dist/gradpred_wiki_bundle_manifest_v01a.json'
SOURCES_A = dict(runner_sha256='scripts/run_gradpred_wiki_v01a.py', core_sha256='scripts/gradpred_core_v01a.py',
                 frozen_runner_sha256='scripts/run_gradpred_wiki_v01.py', frozen_core_sha256='scripts/gradpred_core_v01.py',
                 main_runner_sha256='scripts/run_tpami_main_wiki_v01.py', execution_core_sha256='scripts/run_tpami_lr_pilot_v01b.py',
                 adapters_sha256='scripts/tpami_model_adapters_v01.py')
SESSIONS = ('fast3', 'tirex_a1', 'tirex_a2')
OUT_DIR = ROOT / 'evidence/gradpred_wiki_v01/analysis_v01a'
BINDING_TOLERANCE = 0.01
require, sha = A1.require, A1.sha


def verify_frozen_a():
    require(RA.AMENDMENT_SHA is not None, 'The amendment is not frozen')
    am = RA.amendment()
    require(am['status'].startswith('frozen'), 'Amendment status is not frozen')
    fr = json.loads(FREEZE_A.read_text())
    require(fr['amendment_sha256'] == RA.AMENDMENT_SHA and fr['design_sha256'] == R.DESIGN_SHA
            and fr['files']['scripts/analyze_gradpred_wiki_v01a.py'] == X.file_sha(Path(__file__)), 'Amendment or analysis script differs from its freeze record')
    changed = [p for p, h in fr['files'].items() if X.file_sha(ROOT / p) != h]
    require(not changed, 'Frozen files changed: ' + ', '.join(changed))
    return am, fr


def check_job_a(j, session, r, files, d):
    """One job record of an amended session; as analyze_gradpred_wiki_v01.check_job, with the amended sources and
    mode, and with the composition as a record instead of a requirement."""
    sources = {k: X.file_sha(ROOT / p) for k, p in SOURCES_A.items()}
    require(r['job'] == j and r['session'] == session and r['status'] == 'passed' and r['design_sha256'] == R.DESIGN_SHA
            and r['amendment_sha256'] == RA.AMENDMENT_SHA and r['main_grid_design_sha256'] == M.DESIGN_SHA,
            'Job record not passed or not bound to the frozen design and amendment: ' + j['id'])
    require(all(r[k] == v for k, v in sources.items()), 'Job ran other sources: ' + j['id'])
    require((r.get('environment') or {}).get('gpu') == R.REQUIRED_GPU, 'GPU differs: ' + j['id'])
    if j['kind'] == 'gate':
        require(r.get('gate_passed') is True, 'Gate did not pass: ' + j['id'])
        return None
    E = d['emulation']
    require(r['mode'] == 'direct' and r['initial_state_sha256'] == d['base_state_sha256'][j['family']] and r['training_mode'] is False,
            'Mode or base state differs: ' + j['id'])
    require(j['family'] not in E['equivalence']['required_for'] or r['equivalence']['max_rel'] <= E['equivalence']['tolerance'],
            'Equivalence outside the tolerance: ' + j['id'])
    add, rows = r['additivity'], r['row_independence']
    require(add['gated'] is False and np.isfinite(add['relative_gradient_difference']) and np.isfinite(rows['shape_effect'])
            and np.isfinite(rows['coupling']), 'Recorded diagnostics missing: ' + j['id'])
    ref, gate, s0 = d['main_grid_control_step0'][j['family']][j['world']], E['step0_gate'], r['step0']
    require(s0['loss_logged'] == ref['loss'] and s0['grad_norm_logged'] == ref['grad_norm'] and s0['gated'] == (j['family'] in gate['families']),
            'Step-0 reference differs from the design: ' + j['id'])
    require(not s0['gated'] or (abs(s0['loss_emulated'] / ref['loss'] - 1) <= gate['tolerance']
                                and abs(s0['grad_norm_emulated'] / ref['grad_norm'] - 1) <= gate['tolerance']),
            'Step 0 of the control differs from the main-grid training log: ' + j['id'])
    require(sha(files['emulation.npz']) == r['emulation']['file_sha256'] and sha(files['emulation_info.json']) == r['emulation']['info_sha256'],
            'Saved emulation changed: ' + j['id'])
    with np.load(io.BytesIO(files['emulation.npz']), allow_pickle=False) as z:
        arrays = {k: z[k].copy() for k in z.files}
    require(set(arrays) == set(A1.MODELS), 'Unexpected emulation arrays: ' + j['id'])
    for k, v in arrays.items():
        require(v.dtype == np.float32 and v.shape == (3, 64, X.H_LEN) and np.isfinite(v).all()
                and X.array_hash(v) == r['emulation']['array_hashes'][k], 'Emulated forecasts malformed: ' + j['id'] + ' ' + k)
    info = json.loads(files['emulation_info.json'])
    require(info['mode'] == 'direct' and len(info['control_steps']) == X.STEPS and len(info['pair_info']) == 32
            and isinstance(r['peak_cuda_allocated_bytes'], int) and isinstance(r['parameter_count'], int) and isinstance(r['replay_passes'], list),
            'Emulation record incomplete: ' + j['id'])
    return arrays, info


def verify_session_a(session, folder, d, am, freeze_utc):
    """Every job record of an amended session; returns as analyze_gradpred_wiki_v01.verify_session."""
    idx, files = A1.read_export(session, folder)
    J = lambda name: json.loads(files[name])
    manifest = json.loads(MANIFEST_A.read_text())
    run = J('evidence/run.json')
    require(run['run_id'] == idx['run_id'] and run['zip_sha256'] == manifest['zip_sha256'] and manifest['amendment_sha256'] == RA.AMENDMENT_SHA
            and manifest['design_sha256'] == R.DESIGN_SHA, 'The run used another bundle, design or amendment')
    require(J('evidence/gpu.json')['name'] == R.REQUIRED_GPU and idx['gpu'] == R.REQUIRED_GPU, 'GPU differs: ' + session)
    jobs = RA.job_list(session, am)
    require(J('evidence/job_list.json') == jobs, 'Job list differs from the frozen list: ' + session)
    require(all(s['returncode'] == 0 for s in J('evidence/stages.json')), 'A stage failed: ' + session)
    require(J('evidence/jobs_completed.json')['count'] == sum(j['kind'] != 'gate' for j in jobs), 'Session incomplete: ' + session)
    found = sorted({PurePosixPath(n).parts[2] for n in files if n.startswith('out/jobs/')})
    require(found == sorted(j['id'] for j in jobs), 'Job folders differ from the frozen list: ' + session)
    out, previous, seconds = {}, None, 0.0
    for j in jobs:
        base = f"out/jobs/{j['id']}/"
        r = J(base + 'result.json')
        got = check_job_a(j, session, r, {n[len(base):]: b for n, b in files.items() if n.startswith(base)}, d)
        start, finish = AN.utc(r['started_utc']), AN.utc(r['finished_utc'])
        require(freeze_utc < start < finish and (previous is None or previous <= start), 'Jobs before the freeze, overlapping or out of order: ' + j['id'])
        previous = finish
        seconds += r['elapsed_seconds']
        if got is not None:
            out[j['family'], j['world']] = dict(report=r, arrays=got[0], info=got[1])
    summary = dict(session=session, run_id=idx['run_id'], archive_sha256=idx['archive_sha256'], bundle_zip_sha256=run['zip_sha256'],
                   jobs=len(jobs), job_seconds=seconds, first_job_started_utc=J(f"out/jobs/{jobs[0]['id']}/result.json")['started_utc'],
                   last_job_finished_utc=previous.isoformat(), amendment_sha256=RA.AMENDMENT_SHA,
                   peak_cuda_allocated_bytes_max=max(v['report']['peak_cuda_allocated_bytes'] for v in out.values()),
                   composition_relative_difference={w: v['report']['additivity']['relative_gradient_difference'] for (_, w), v in out.items()},
                   row_independence={w: dict(shape_effect=v['report']['row_independence']['shape_effect'], coupling=v['report']['row_independence']['coupling'])
                                     for (_, w), v in out.items()})
    return summary, out


def base_forecast_binding(emu):
    """The base forecasts F saved by the emulation jobs against those of the main grid, per family and world."""
    _, freeze_main = AN.verify_frozen()
    d_main = M.design()
    W = {w: AN.world_inputs(w, d_main) for w in AN.WORLDS}
    out = {}
    for family in A1.FAMILIES:
        trained, _ = A1.main_grid_models(family, d_main, W, freeze_main)
        relative, identical, worst = [], 0, 0.0
        for w in AN.WORLDS:
            a, b = trained[w]['F'], emu[family, w]['arrays']['F']
            diff = b.astype(np.float64) - a.astype(np.float64)
            rel = float(np.linalg.norm(diff) / np.linalg.norm(a.astype(np.float64)))
            require(rel <= BINDING_TOLERANCE, f'Emulated base forecasts do not match the main grid: {family} {w}')
            relative.append(rel); identical += int(np.array_equal(a, b)); worst = max(worst, float(np.abs(diff).max()))
        out[family] = dict(max_relative_l2_difference=max(relative), max_abs_difference=worst, bit_identical_worlds=identical)
    return out


def analyze(exports):
    require(sorted(exports) == sorted(SESSIONS), 'Three session exports are required: ' + ', '.join(SESSIONS))
    am, fra = verify_frozen_a()
    freeze_a_utc = AN.utc(fra['created_utc'])
    frozen_verify, frozen_sessions = A1.verify_session, R.SESSIONS
    emu = {}

    def verify(session, folder, d, freeze_utc):
        summary, got = (frozen_verify(session, folder, d, freeze_utc) if session == 'fast3'
                        else verify_session_a(session, folder, d, am, freeze_a_utc))
        emu.update(got)
        return summary, got

    # The frozen analysis function runs unchanged; it is only told which sessions exist and how each is verified.
    A1.verify_session, R.SESSIONS = verify, dict(fast3=frozen_sessions['fast3'], tirex_a1=('tirex',), tirex_a2=('tirex',))
    try:
        result = A1.analyze(exports)
    finally:
        A1.verify_session, R.SESSIONS = frozen_verify, frozen_sessions
    result.update(base_forecast_binding=dict(tolerance=BINDING_TOLERANCE, families=base_forecast_binding(emu)),
                  criteria_reference=am['criteria_reference'],
                  amendment=dict(path=AN.rel(RA.AMENDMENT), sha256=RA.AMENDMENT_SHA, summary=am['summary'],
                                 freeze_record=dict(path=AN.rel(FREEZE_A), sha256=X.file_sha(FREEZE_A), created_utc=fra['created_utc'])),
                  analysis_script_a_sha256=X.file_sha(Path(__file__)), superseded_session=am['superseded_session'])
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--export', action='append', required=True, help='SESSION=FOLDER (three times: fast3, tirex_a1, tirex_a2)')
    a = ap.parse_args(argv)
    require(not OUT_DIR.exists(), 'The analysis runs once; its output folder exists: ' + AN.rel(OUT_DIR))
    result = analyze(dict(item.split('=', 1) for item in a.export))
    OUT_DIR.mkdir(parents=True)
    (OUT_DIR / 'RESULT.json').write_text(json.dumps(result, indent=1, allow_nan=False) + '\n')
    (OUT_DIR / 'CELLS.csv').write_text(A1.cells_csv(result['cells']))
    print(json.dumps(dict(status=result['status'], g0=result['g0'], base_forecast_binding=result['base_forecast_binding'], out=AN.rel(OUT_DIR)), indent=1))


if __name__ == '__main__':
    main()
