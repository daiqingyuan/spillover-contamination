"""Analysis of the frozen-gradient emulation under the conditions of the exposure-intensity study (E1); runs once.

Design: protocol/gradpred_intensity_design_v01.json, frozen with the emulation code and this script before any emulated
forecast existed (protocol/gradpred_intensity_freeze_record_v01.json). Inputs: the export folders of the four Colab
sessions (export_index.json and its parts, as copied from Drive) and the verified sessions of the intensity study.
  1. Session verification, in memory: parts and archive hashes, bundle, GPU, job list, stages, and every job record
     (design, sources, status, order in time, base state, equivalence, step-0 record against the reference, input checks,
     file and array hashes of the saved forecasts).
  2. Measured values: the trained forecasts of the intensity study, read and scored as scripts/analyze_intensity_wiki_v01.py
     reads and scores them (its functions, called unchanged); the pooled values must equal its RESULT.json.
  3. Emulated values: the emulated forecasts scored and pooled by the same functions: per world the base forecasts and the
     control of the B job, the controls of the jobs of LP, LM, A9 and D, A1 against the control of B and D1 against that of
     D (the controls of the intensity study); the controls of the A1 and D1 jobs must equal those of B and D.
  4. Per family and condition: r_tau = emulated tau / measured tau, d_lambda and d_G (emulated minus measured), with paired
     world-bootstrap intervals (descriptive), and the reading of the design. Descriptive: lambda_X by stratum, displacement
     norms, step-0 and equivalence records. No p-values.
Usage: python3 scripts/analyze_gradpred_intensity_v01.py --export chronos2_a=DIR --export chronos2_b=DIR \
           --export timesfm25_a=DIR --export timesfm25_b=DIR
Output, written once: evidence/gradpred_intensity_v01/analysis/RESULT.json and CELLS.csv.
"""
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import argparse, csv, hashlib, io, json, math, platform, sys, tarfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_gradpred_intensity_v01 as RI
import analyze_intensity_wiki_v01 as AI
import analyze_tpami_main_wiki_v01 as MA

R, I, M, P = RI.R, RI.I, RI.M, RI.P
FREEZE = ROOT / 'protocol/gradpred_intensity_freeze_record_v01.json'
MANIFEST = ROOT / 'dist/gradpred_intensity_bundle_manifest_v01.json'
OUT = ROOT / 'evidence/gradpred_intensity_v01/analysis'
FAMILIES, CONDITIONS, POLICIES, WORLDS = RI.FAMILIES, RI.CONDITIONS, RI.POLICIES, RI.WORLDS
STRATA = ('stratum_0', 'stratum_1', 'stratum_2', 'stratum_3')
SOURCES = dict(runner_sha256='scripts/run_gradpred_intensity_v01.py', inputs_module_sha256='scripts/gradpred_intensity_inputs_v01.py',
               core_sha256='scripts/gradpred_core_v01a.py', frozen_core_sha256='scripts/gradpred_core_v01.py',
               wiki_runner_sha256='scripts/run_gradpred_wiki_v01.py', intensity_runner_sha256='scripts/run_intensity_wiki_v01.py',
               main_runner_sha256='scripts/run_tpami_main_wiki_v01.py', execution_core_sha256='scripts/run_tpami_lr_pilot_v01b.py',
               adapters_sha256='scripts/tpami_model_adapters_v01.py')
OWN_CONTROL = ('B', 'LP', 'LM', 'A9', 'D')          # conditions whose job's control is the control of the condition
SAME_CONTROL = dict(A1='B', D1='D')                  # conditions trained against the control of another condition
CONTROL_TOL = 1e-6                                   # emulated controls of A1 and D1 against those of B and D, relative
require = RI.require
sha = lambda b: hashlib.sha256(b).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def utc(s):
    return datetime.fromisoformat(s)


# ---------------------------------------------------------------- freeze and session exports

def verify_frozen():
    require(RI.DESIGN_SHA is not None, 'The design is not frozen')
    d = RI.design()
    require(d['status'].startswith('frozen'), 'Design status is not frozen')
    fr = json.loads(FREEZE.read_text())
    require(fr['design_sha256'] == RI.DESIGN_SHA and fr['files']['scripts/analyze_gradpred_intensity_v01.py'] == P.file_sha(Path(__file__)),
            'Design or analysis script differs from the freeze record')
    changed = [p for p, h in fr['files'].items() if P.file_sha(ROOT / p) != h]
    require(not changed, 'Frozen files changed: ' + ', '.join(changed))
    r = d['analysis']['readings']
    require(r['accurate'] == 'r_tau inside [0.8, 1.25] and |d_lambda| <= 0.05' and r['inaccurate'] == 'r_tau outside [0.67, 1.5] or |d_lambda| > 0.10',
            'Readings differ from the design')
    return d, fr


def read_export(session, folder):
    """Join the parts of one session export and return (index, {member name: bytes}); nothing is written."""
    folder = Path(folder)
    idx = json.loads((folder / 'export_index.json').read_text())
    require(idx['run_id'].startswith(f'gradpred_intensity_{session}_'), 'Export belongs to another session: ' + idx['run_id'])
    data = b''
    for part in idx['parts']:
        blob = (folder / part['name']).read_bytes()
        require(len(blob) == part['bytes'] and sha(blob) == part['sha256'], 'Export part differs from the index: ' + part['name'])
        data += blob
    require(len(data) == idx['archive_bytes'] and sha(data) == idx['archive_sha256'], 'Joined archive differs from the index')
    files = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:xz') as tar:
        for m in tar.getmembers():
            parts = PurePosixPath(m.name).parts
            require(m.isfile() and parts[0] in ('out', 'evidence') and '..' not in parts, 'Unexpected archive member: ' + m.name)
            files[m.name] = tar.extractfile(m).read()
    return idx, files


def check_job(j, session, r, files, d, sources, step0):
    """One job record against the frozen design, sources and step-0 reference. Returns (arrays, info) for an emulation job,
    None for a gate."""
    require(r['job'] == j and r['session'] == session and r['status'] == 'passed' and r['design_sha256'] == RI.DESIGN_SHA
            and r['test_mode'] is False, 'Job record not passed or not bound to the frozen design: ' + j['id'])
    require(r.get('gpu') in RI.ALLOWED_GPUS, 'GPU not allowed: ' + j['id'])
    if j['kind'] == 'gate':
        require(r.get('gate_passed') is True, 'Gate did not pass: ' + j['id'])
        return None
    require(all(r[k] == v for k, v in sources.items()), 'Job ran other sources: ' + j['id'])
    E = d['emulation']
    require(r['initial_state_sha256'] == d['base_state_sha256'][j['family']] and r['training_mode'] is False, 'Base state or mode differs: ' + j['id'])
    eq = E['equivalence']
    require(j['family'] not in eq['required_for'] or r['equivalence']['max_rel'] <= eq['tolerance'], 'Equivalence outside the tolerance: ' + j['id'])
    c = j['condition']
    ref = step0['values'][j['family']][j['world']][c if c in ('LP', 'LM') else RI.GI.CONTROL_SET[c]]
    s0, gate = r['step0'], E['step0']
    require(s0['loss_logged'] == ref['loss'] and s0['grad_norm_logged'] == ref['grad_norm'] and s0['gated'] == (j['family'] in gate['gated_families']),
            'Step-0 reference differs: ' + j['id'])
    require(not s0['gated'] or (abs(s0['loss_emulated'] / ref['loss'] - 1) <= gate['tolerance']
                                and abs(s0['grad_norm_emulated'] / ref['grad_norm'] - 1) <= gate['tolerance']),
            'Step 0 of the control differs from the training log: ' + j['id'])
    inp = r['inputs']
    require(inp['steps'] == j['steps'] and inp['rounds'] == d['conditions'][c]['core_rounds'] and inp['steps_checked'] == {p: j['steps'] for p in POLICIES},
            'Input checks incomplete: ' + j['id'])
    require(sha(files['emulation.npz']) == r['emulation']['file_sha256'] and sha(files['emulation_info.json']) == r['emulation']['info_sha256'],
            'Saved emulation changed: ' + j['id'])
    with np.load(io.BytesIO(files['emulation.npz']), allow_pickle=False) as z:
        arrays = {k: z[k].copy() for k in z.files}
    require(set(arrays) == {'F', 'C', *POLICIES}, 'Unexpected emulation arrays: ' + j['id'])
    for k, v in arrays.items():
        require(v.dtype == np.float32 and v.shape == (3, 64, P.H_LEN) and np.isfinite(v).all() and P.array_hash(v) == r['emulation']['array_hashes'][k],
                'Emulated forecasts malformed: ' + j['id'] + ' ' + k)
    info = json.loads(files['emulation_info.json'])
    require(len(info['control_steps']) == j['steps'] and info['learning_rate'] == j['lr'], 'Emulation record differs from the job: ' + j['id'])
    return arrays, info


def verify_session(session, folder, d, freeze_utc, step0):
    idx, files = read_export(session, folder)
    J = lambda name: json.loads(files[name])
    manifest = json.loads(MANIFEST.read_text())
    run = J('evidence/run.json')
    require(run['run_id'] == idx['run_id'] and run['zip_sha256'] == manifest['zip_sha256'] and manifest['design_sha256'] == RI.DESIGN_SHA,
            'The run used another bundle or design')
    gpu = J('evidence/gpu.json')['name']
    require(gpu in RI.ALLOWED_GPUS and idx['gpu'] == gpu, 'GPU differs: ' + session)
    jobs = RI.job_list(session, d)
    require(J('evidence/job_list.json') == jobs, 'Job list differs from the frozen list: ' + session)
    require(all(s['returncode'] == 0 for s in J('evidence/stages.json')), 'A stage failed: ' + session)
    require(J('evidence/jobs_completed.json')['count'] == sum(j['kind'] != 'gate' for j in jobs), 'Session incomplete: ' + session)
    found = sorted({PurePosixPath(n).parts[2] for n in files if n.startswith('out/jobs/')})
    require(found == sorted(j['id'] for j in jobs), 'Job folders differ from the frozen list: ' + session)
    sources = {k: P.file_sha(ROOT / p) for k, p in SOURCES.items()}
    out, previous, seconds = {}, None, 0.0
    for j in jobs:
        base = f"out/jobs/{j['id']}/"
        r = J(base + 'result.json')
        require(r.get('gpu', gpu) == gpu, 'A job ran on another GPU model: ' + j['id'])
        got = check_job(j, session, r, {n[len(base):]: b for n, b in files.items() if n.startswith(base)}, d, sources, step0)
        start, finish = utc(r['started_utc']), utc(r['finished_utc'])
        require(freeze_utc < start < finish and (previous is None or previous <= start), 'Jobs before the freeze, overlapping or out of order: ' + j['id'])
        previous = finish
        seconds += r['elapsed_seconds']
        if got is not None:
            out[j['family'], j['world'], j['condition']] = dict(report=r, arrays=got[0], info=got[1])
    summary = dict(session=session, run_id=idx['run_id'], archive_sha256=idx['archive_sha256'], bundle_zip_sha256=run['zip_sha256'], gpu=gpu,
                   jobs=len(jobs), job_seconds=seconds, last_job_finished_utc=previous.isoformat())
    return summary, out


# ---------------------------------------------------------------- emulated forecasts as the models of the intensity study

def emulated_models(family, emu):
    """{job id of the intensity study: forecasts} built from the emulation jobs, and the checks of the shared models."""
    preds, checks = {}, dict(base_forecast_max_rel=0.0, control_max_rel={})
    rel = lambda a, b: float(np.max(np.abs(a.astype(np.float64) - b)) / max(1e-12, float(np.max(np.abs(b.astype(np.float64))))))
    for w in WORLDS:
        base = emu[family, w, 'B']['arrays']
        preds[f'F_{family}_{w}'] = base['F']
        for c in CONDITIONS:
            a = emu[family, w, c]['arrays']
            checks['base_forecast_max_rel'] = max(checks['base_forecast_max_rel'], rel(a['F'], base['F']))
            if c in OWN_CONTROL:
                preds[f'train_{family}_{w}_{c}_C'] = a['C']
            for pol in POLICIES:
                preds[f'train_{family}_{w}_{c}_{pol}'] = a[pol]
        for c, owner in SAME_CONTROL.items():
            x = rel(emu[family, w, c]['arrays']['C'], emu[family, w, owner]['arrays']['C'])
            checks['control_max_rel'][c] = max(checks['control_max_rel'].get(c, 0.0), x)
    require(all(v <= CONTROL_TOL for v in checks['control_max_rel'].values()), 'Emulated controls of A1 or D1 differ from those of B or D')
    return preds, checks


def scored(family, preds, d_int, W):
    rows = []
    for w in WORLDS:
        rows += AI.world_records(family, w, W[w], preds, d_int)
    by_key = {(r['world'], r['condition'], r['metric'], r['policy'], r['scope']): r for r in rows}
    require(len(by_key) == len(rows) and all(r['defined'] for r in rows), 'Records missing or undefined')
    return by_key


def paired(measured, emulated, condition, scope, index):
    """Measured and emulated pooled values of one condition from the same resampled worlds in every draw."""
    sm, am, cm, em = AI.arrays(measured, condition, MA.PRIMARY, scope)
    se, ae, ce, ee = AI.arrays(emulated, condition, MA.PRIMARY, scope)
    require(not em and not ee, 'A world is undefined in a comparison')
    pm, vm = AI.pooled_values(sm, am, cm, index)
    pe, ve = AI.pooled_values(se, ae, ce, index)
    diff = lambda a, b: None if a is None or b is None else a - b
    out = dict(measured={q: MA.summarize_draws(pm[q], vm[q]) for q in ('tau', 'lambda_X', 'recovery_G')},
               emulated={q: MA.summarize_draws(pe[q], ve[q]) for q in ('tau', 'lambda_X', 'recovery_G')},
               r_tau=MA.summarize_draws(MA.ratio_point(pe['tau'], pm['tau']), MA.ratio_values(ve['tau'], vm['tau'])),
               d_lambda=MA.summarize_draws(diff(pe['lambda_X'], pm['lambda_X']), ve['lambda_X'] - vm['lambda_X']),
               d_G=MA.summarize_draws(diff(pe['recovery_G'], pm['recovery_G']), ve['recovery_G'] - vm['recovery_G']))
    return out


def reading(cmp):
    r, dl = cmp['r_tau']['point'], cmp['d_lambda']['point']
    if r is None or dl is None:
        return 'undefined'
    if 0.8 <= r <= 1.25 and abs(dl) <= 0.05:
        return 'accurate'
    if not 0.67 <= r <= 1.5 or abs(dl) > 0.10:
        return 'inaccurate'
    return 'intermediate'


def analyze(exports):
    d, fr = verify_frozen()
    freeze_utc = utc(fr['created_utc'])
    step0 = RI.step0_reference()
    require(sorted(exports) == sorted(RI.SESSIONS), 'Every session export is required: ' + ', '.join(sorted(RI.SESSIONS)))
    sessions, emu = {}, {}
    for session in sorted(RI.SESSIONS):
        sessions[session], got = verify_session(session, exports[session], d, freeze_utc, step0)
        emu.update(got)
    require(sorted(emu) == sorted((f, w, c) for f in FAMILIES for w in WORLDS for c in CONDITIONS), 'Emulations missing')
    first, second, d_int = AI.verify_frozen()
    main_design = M.design()
    W = {w: MA.world_inputs(w, main_design) for w in WORLDS}
    index = MA.bootstrap_index()['all16']
    families, cells = {}, []
    for family in FAMILIES:
        stored = json.loads((ROOT / d['base']['intensity_results'][family]['path']).read_bytes())
        require(P.file_sha(ROOT / d['base']['intensity_results'][family]['path']) == d['base']['intensity_results'][family]['sha256'],
                'Intensity result changed: ' + family)
        records = AI.session_records(family, second)
        _, preds_m = AI.load_family(d_int, records)
        require(all(p is not None for p in preds_m.values()), 'A trained model of the intensity study is missing: ' + family)
        measured = scored(family, preds_m, d_int, W)
        preds_e, checks = emulated_models(family, emu)
        emulated = scored(family, preds_e, d_int, W)
        out = {}
        for c in CONDITIONS:
            cmp = paired(measured, emulated, c, 'overall', index)
            ref = stored['pooled'][MA.PRIMARY][c]['overall']['quantities']
            for q in ('tau', 'lambda_X', 'recovery_G'):
                got = cmp['measured'][q]
                require(math.isclose(got['point'], ref[q]['point'], rel_tol=1e-9, abs_tol=1e-12)
                        and all(math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12) for a, b in zip(got['interval'], ref[q]['interval'])),
                        f'Measured value differs from the intensity RESULT.json: {family} {c} {q}')
            strata = {s: paired(measured, emulated, c, s, index) for s in STRATA}
            disp = {z: emu[family, w, c]['report']['displacement_norm'][z] / emu[family, w, 'B']['report']['displacement_norm'][z]
                    for w in WORLDS for z in POLICIES}
            out[c] = dict(reading=reading(cmp), **cmp,
                          strata={s: dict(measured=v['measured']['lambda_X'], emulated=v['emulated']['lambda_X']) for s, v in strata.items()},
                          displacement_relative_to_B=dict(min=min(disp.values()), max=max(disp.values()),
                                                          mean=float(np.mean(list(disp.values())))),
                          step0_loss_ratio=dict(min=min(emu[family, w, c]['report']['step0']['loss_ratio'] for w in WORLDS),
                                                max=max(emu[family, w, c]['report']['step0']['loss_ratio'] for w in WORLDS)),
                          max_identity_deviation=abs(cmp['d_G']['point'] + cmp['d_lambda']['point']))
            cells.append(dict(family=family, condition=c, reading=out[c]['reading'], r_tau=cmp['r_tau']['point'], r_tau_interval=cmp['r_tau']['interval'],
                              d_lambda=cmp['d_lambda']['point'], d_lambda_interval=cmp['d_lambda']['interval'],
                              tau_measured=cmp['measured']['tau']['point'], tau_emulated=cmp['emulated']['tau']['point'],
                              lambda_X_measured=cmp['measured']['lambda_X']['point'], lambda_X_emulated=cmp['emulated']['lambda_X']['point']))
        families[family] = dict(conditions=out, shared_model_checks=checks,
                                summary={k: [c for c in CONDITIONS if out[c]['reading'] == k] for k in ('accurate', 'intermediate', 'inaccurate', 'undefined')},
                                equivalence_max_rel=max(emu[family, w, c]['report']['equivalence']['max_rel'] for w in WORLDS for c in CONDITIONS))
    return dict(result_id='gradpred_intensity_result_v01', created_utc=now(), design_sha256=RI.DESIGN_SHA,
                freeze_record=dict(path=str(FREEZE.relative_to(ROOT)), sha256=P.file_sha(FREEZE), created_utc=fr['created_utc']),
                analysis_script_sha256=P.file_sha(Path(__file__)), readings_rule=d['analysis']['readings'], primary_loss=MA.PRIMARY,
                bootstrap=dict(seed_sequence=list(MA.BOOT_KEY), draws=MA.DRAWS, interval='numpy.quantile [0.025, 0.975], linear', set='all16'),
                families=families, cells=cells, sessions=sessions, p_values=None,
                environment=dict(python=platform.python_version(), numpy=np.__version__),
                stated_before_the_runs=d['stated_before_the_runs'], interpretation=d['interpretation'])


def cells_csv(cells):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(cells[0]), lineterminator='\n')
    w.writeheader()
    for c in cells:
        w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in c.items()})
    return buf.getvalue()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--export', action='append', default=[], help='SESSION=DIR')
    a = ap.parse_args(argv)
    exports = dict(x.split('=', 1) for x in a.export)
    require(not OUT.exists(), 'Result folder exists: ' + str(OUT))
    result = analyze(exports)
    OUT.mkdir(parents=True)
    (OUT / 'CELLS.csv').write_text(cells_csv(result['cells']))
    (OUT / 'RESULT.json').write_text(json.dumps(result, indent=1) + '\n')
    print(json.dumps({f: v['summary'] for f, v in result['families'].items()}, indent=1))


if __name__ == '__main__':
    main()
