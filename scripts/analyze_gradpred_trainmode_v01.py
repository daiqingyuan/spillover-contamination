"""Analysis of the training-mode emulation of Chronos-2 (diagnostic E1b); runs once.

Design: protocol/gradpred_trainmode_design_v01.json, frozen with the training-mode core, the runner, the bundle builder and
this script before any training-mode emulation existed (protocol/gradpred_trainmode_freeze_record_v01.json). Inputs: the
export folders of the two Colab sessions (export_index.json and its parts, as copied from Drive), the exports of E1 for
Chronos-2 (pinned by the design) and the verified sessions of the intensity study.
  1. Session verification, in memory: parts and archive hashes, bundle, GPU, job list, stages, the Chronos-2 gate, the input
     checks (recomputed here), and every job record: design, sources, status, order in time after the freeze, base state,
     equivalence, the step-0 record against the reference (alignment recomputed), the inputs, training seed and evaluation
     set against the E1 job of the same world and condition, mode, dropout and generator records, file and array hashes.
  2. Measured values: the trained forecasts of the intensity study, read and scored by the functions of
     scripts/analyze_intensity_wiki_v01.py and scripts/analyze_gradpred_intensity_v01.py, called unchanged; the pooled values
     must equal the intensity RESULT.json.
  3. Evaluation mode: the Chronos-2 sessions of E1 verified, scored and compared by the functions of its analysis; the
     comparisons must equal the E1 RESULT.json.
  4. Training mode: the forecasts of this diagnostic scored and pooled by the same functions (the conditions of the intensity
     study that this diagnostic does not emulate are given as missing models; their records are left out).
  5. Per condition (B, LM): r_tau, d_lambda and d_G with paired world-bootstrap intervals, the reading of E1's rule,
     log(r_tau in training mode / r_tau in evaluation mode) from the same draws, and the attribution of the design.
     Descriptive: tau under B over tau under LM, lambda_X by stratum, displacement norms relative to E1, step-0 alignment,
     the reproduction jobs, equivalence and generator records. No p-values.
Usage: python3 scripts/analyze_gradpred_trainmode_v01.py --export chronos2_tm_a=DIR --export chronos2_tm_b=DIR
Output, written once: evidence/gradpred_trainmode_v01/analysis/RESULT.json and CELLS.csv.
"""
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import argparse, csv, hashlib, io, json, math, platform, sys, tarfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_gradpred_trainmode_v01 as RT
import analyze_gradpred_intensity_v01 as AE      # the frozen analysis of E1; its functions are called unchanged
import analyze_intensity_wiki_v01 as AW          # the frozen analysis of the intensity study (the module E1's analysis imports)

RI, MA, M, P = AE.RI, AE.MA, AE.M, AE.P
FREEZE = ROOT / 'protocol/gradpred_trainmode_freeze_record_v01.json'
MANIFEST = ROOT / 'dist/gradpred_trainmode_bundle_manifest_v01.json'
OUT = ROOT / 'evidence/gradpred_trainmode_v01/analysis'
FAMILY, CONDITIONS, POLICIES, WORLDS, STRATA = RT.FAMILY, RT.CONDITIONS, RT.POLICIES, RT.WORLDS, AE.STRATA
E1_SESSIONS = ('chronos2_a', 'chronos2_b')
SOURCES = dict(runner_sha256='scripts/run_gradpred_trainmode_v01.py', e1_runner_sha256='scripts/run_gradpred_intensity_v01.py',
               inputs_module_sha256='scripts/gradpred_intensity_inputs_v01.py', core_sha256='scripts/gradpred_core_v01b.py',
               e1_core_sha256='scripts/gradpred_core_v01a.py', frozen_core_sha256='scripts/gradpred_core_v01.py',
               wiki_runner_sha256='scripts/run_gradpred_wiki_v01.py', intensity_runner_sha256='scripts/run_intensity_wiki_v01.py',
               main_runner_sha256='scripts/run_tpami_main_wiki_v01.py', execution_core_sha256='scripts/run_tpami_lr_pilot_v01b.py')
READINGS = {
    'applies_to': 'per condition (B, LM), primary loss, all units',
    'reading': ('the rule of E1 on the point estimates of the training-mode emulation: accurate when r_tau lies inside [0.8, 1.25] and '
                '|d_lambda| <= 0.05; inaccurate when r_tau lies outside [0.67, 1.5] or |d_lambda| > 0.10; intermediate otherwise'),
    'attribution': {
        'accounted_for': 'the training-mode emulation reads accurate',
        'partly_accounted_for': ('it reads intermediate or inaccurate, |log r_tau| in training mode is smaller than in evaluation mode, and '
                                 'the 95% interval of log_ratio_to_eval excludes 0'),
        'not_accounted_for': 'every other case'}}
DISPLACED = ('C',) + POLICIES
require = RT.require
sha = lambda b: hashlib.sha256(b).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def utc(s):
    return datetime.fromisoformat(s)


def rel(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(a - b)) / max(1e-12, float(np.max(np.abs(b)))))


def same(got, ref, msg):
    """A summary of draws (point, interval, dropped draws) equal to a stored one."""
    close = lambda a, b: (a is None and b is None) or (a is not None and b is not None and math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12))
    ok = close(got['point'], ref['point']) and got.get('draws_dropped', 0) == ref.get('draws_dropped', 0) \
        and (got['interval'] is None) == (ref['interval'] is None) and (got['interval'] is None or all(close(a, b) for a, b in zip(got['interval'], ref['interval'])))
    require(ok, msg)


# ---------------------------------------------------------------- freeze and session exports

def verify_frozen():
    require(RT.DESIGN_SHA is not None, 'The design is not frozen')
    d = RT.design()
    require(d['status'].startswith('frozen'), 'Design status is not frozen')
    fr = json.loads(FREEZE.read_text())
    require(fr['design_sha256'] == RT.DESIGN_SHA and fr['files'].get('scripts/analyze_gradpred_trainmode_v01.py') == P.file_sha(Path(__file__)),
            'Design or analysis script differs from the freeze record')
    changed = [p for p, h in fr['files'].items() if P.file_sha(ROOT / p) != h]
    require(not changed, 'Frozen files changed: ' + ', '.join(changed))
    require(d['analysis']['readings'] == READINGS, 'Readings differ from the design')
    return d, fr


def read_export(session, folder):
    """Join the parts of one session export and return (index, {member name: bytes}); nothing is written."""
    folder = Path(folder)
    idx = json.loads((folder / 'export_index.json').read_text())
    require(idx['run_id'].startswith(f'gradpred_trainmode_{session}_'), 'Export belongs to another session: ' + idx['run_id'])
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


def check_job(j, session, r, files, d, sources, step0, gpu, e1):
    """One job record against the frozen design, the sources, the step-0 reference and the E1 job of the same world and
    condition (e1: its verified report and arrays). Returns (arrays, info)."""
    require(r['job'] == j and r['session'] == session and r['status'] == 'passed' and r['test_mode'] is False and r['design_sha256'] == RT.DESIGN_SHA
            and r['e1_design_sha256'] == RI.DESIGN_SHA and r['step0_reference_sha256'] == RI.STEP0_SHA,
            'Job record not passed or not bound to the frozen design: ' + j['id'])
    require(r['gpu'] == gpu and r['environment']['gpu'] == gpu, 'A job ran on another GPU model: ' + j['id'])
    require(all(r[k] == v for k, v in sources.items()), 'Job ran other sources: ' + j['id'])
    E, c, w = d['emulation'], j['condition'], j['world']
    require(r['initial_state_sha256'] == d['base_state_sha256'][FAMILY], 'Base state differs: ' + j['id'])
    require(r['equivalence']['max_rel'] <= E['equivalence']['tolerance'], 'Equivalence outside the tolerance: ' + j['id'])
    e = e1['report']
    require(r['inputs'] == e['inputs'] and r['training_seed'] == e['training_seed'] and r['evaluation_sha256'] == e['evaluation_sha256']
            and r['exposed_units'] == e['exposed_units'], 'Inputs, seed or evaluation set differ from the E1 job: ' + j['id'])
    inp = r['inputs']
    require(inp['steps'] == j['steps'] and inp['rounds'] == d['conditions'][c]['core_rounds'] and inp['steps_checked'] == {p: j['steps'] for p in POLICIES},
            'Input checks incomplete: ' + j['id'])
    ref = step0['values'][FAMILY][w][c if c in ('LP', 'LM') else RI.GI.CONTROL_SET[c]]
    s0, tol = r['step0'], E['step0_alignment']['tolerance']
    require(s0['reference_job'] == ref['job'] and s0['loss_logged'] == ref['loss'] and s0['grad_norm_logged'] == ref['grad_norm']
            and s0['tolerance'] == tol and s0['gated'] is False and s0['aligned'] == (abs(s0['loss_train'] / ref['loss'] - 1) <= tol)
            and math.isclose(s0['loss_ratio_train'], s0['loss_train'] / ref['loss'], rel_tol=1e-12),
            'Step-0 record differs from the reference: ' + j['id'])
    require(sha(files['emulation.npz']) == r['emulation']['file_sha256'] and sha(files['emulation_info.json']) == r['emulation']['info_sha256'],
            'Saved emulation changed: ' + j['id'])
    with np.load(io.BytesIO(files['emulation.npz']), allow_pickle=False) as z:
        arrays = {k: z[k].copy() for k in z.files}
    require(set(arrays) == {'F', 'C', *POLICIES}, 'Unexpected emulation arrays: ' + j['id'])
    for k, v in arrays.items():
        require(v.dtype == np.float32 and v.shape == (3, RT.UNITS, P.H_LEN) and np.isfinite(v).all() and P.array_hash(v) == r['emulation']['array_hashes'][k],
                'Emulated forecasts malformed: ' + j['id'] + ' ' + k)
    info = json.loads(files['emulation_info.json'])
    require(len(info['control_steps']) == j['steps'] and info['learning_rate'] == j['lr'] and info['mode'] == r['mode'],
            'Emulation record differs from the job: ' + j['id'])
    if j['kind'] == 'reproduce':
        require(j['mode'] == 'eval' and info['mode'] == 'direct', 'The reproduction job did not run the core of E1: ' + j['id'])
    else:
        require(j['kind'] == 'emulate' and j['mode'] == 'train' and info['mode'] == 'direct_train_mode' and info['seed'] == r['training_seed']
                and info['rng_consumption_equal'] is True and info['dropout_rate_config'] == 0.1 and info['composition'] is None
                and r['dropout'] == dict(rates=info['dropout_rates'], config=info['dropout_rate_config'], rng_consumption_equal=True),
                'Training mode, generator or dropout record differs from the design: ' + j['id'])
    return arrays, info


def reproduction(j, r, arrays, e1, gpu):
    """The reproduction job against the E1 job of the same world under B (reported, not a condition for the analysis)."""
    e = e1['report']
    return dict(job=j['id'], e1_job=e['job']['id'], gpu=gpu, e1_gpu=e['gpu'],
                identical={k: r['emulation']['array_hashes'][k] == e['emulation']['array_hashes'][k] for k in sorted(arrays)},
                max_rel={k: rel(arrays[k], e1['arrays'][k]) for k in sorted(arrays)},
                step0_loss_eval=r['step0']['loss_eval'], e1_step0_loss=e['step0']['loss_emulated'],
                displacement_norm=r['displacement_norm'], e1_displacement_norm=e['displacement_norm'],
                backward_calls_equal=r['backward_calls'] == e['backward_calls'])


def verify_session(session, folder, d, freeze_utc, step0, emu_e):
    idx, files = read_export(session, folder)
    J = lambda name: json.loads(files[name])
    manifest = json.loads(MANIFEST.read_text())
    run = J('evidence/run.json')
    require(run['run_id'] == idx['run_id'] and run['zip_sha256'] == manifest['zip_sha256'] and manifest['design_sha256'] == RT.DESIGN_SHA,
            'The run used another bundle or design')
    gpu = J('evidence/gpu.json')['name']
    require(gpu in RT.ALLOWED_GPUS and idx['gpu'] == gpu, 'GPU differs: ' + session)
    jobs = RT.job_list(session, d)
    require(J('evidence/job_list.json') == jobs, 'Job list differs from the frozen list: ' + session)
    require(all(s['returncode'] == 0 for s in J('evidence/stages.json')), 'A stage failed: ' + session)
    require(J('evidence/chronos2_gate/result.json')['status'] == 'passed', 'The Chronos-2 gate did not pass: ' + session)
    require(J('evidence/input_checks.json') == RT.check_inputs(session), 'Input checks differ from the frozen inputs: ' + session)
    done = J('evidence/jobs_completed.json')
    require(done['count'] == len(jobs) and done['session'] == session and done['nonfinite_jobs'] == [], 'Session incomplete: ' + session)
    found = sorted({PurePosixPath(n).parts[2] for n in files if n.startswith('out/jobs/')})
    require(found == sorted(j['id'] for j in jobs), 'Job folders differ from the frozen list: ' + session)
    sources = {k: P.file_sha(ROOT / p) for k, p in SOURCES.items()}
    out, rep, previous, seconds = {}, None, None, 0.0
    for j in jobs:
        base = f"out/jobs/{j['id']}/"
        r = J(base + 'result.json')
        e1 = emu_e[FAMILY, j['world'], j['condition']]
        arrays, info = check_job(j, session, r, {n[len(base):]: b for n, b in files.items() if n.startswith(base)}, d, sources, step0, gpu, e1)
        start, finish = utc(r['started_utc']), utc(r['finished_utc'])
        require(freeze_utc < start < finish and (previous is None or previous <= start), 'Jobs before the freeze, overlapping or out of order: ' + j['id'])
        previous = finish
        seconds += r['elapsed_seconds']
        if j['kind'] == 'reproduce':
            rep = reproduction(j, r, arrays, e1, gpu)
        else:
            out[j['world'], j['condition']] = dict(report=r, arrays=arrays, info=info)
    summary = dict(session=session, run_id=idx['run_id'], archive_sha256=idx['archive_sha256'], bundle_zip_sha256=run['zip_sha256'], gpu=gpu,
                   jobs=len(jobs), job_seconds=seconds, last_job_finished_utc=previous.isoformat())
    return summary, out, rep


def e1_evaluation_mode(d, step0):
    """The Chronos-2 sessions of E1, verified by the functions of its analysis; the exports pinned by the design."""
    d1, fr1 = AE.verify_frozen()
    stored = json.loads((ROOT / d['base']['e1_result']['path']).read_text())
    sessions, emu = {}, {}
    for s in E1_SESSIONS:
        folder = (ROOT / d['base']['e1_exports'][s]['path']).parent
        sessions[s], got = AE.verify_session(s, folder, d1, utc(fr1['created_utc']), step0)
        require(sessions[s]['archive_sha256'] == stored['sessions'][s]['archive_sha256'], 'E1 export differs from the one E1 analysed: ' + s)
        emu.update(got)
    require(sorted(emu) == sorted((FAMILY, w, c) for w in WORLDS for c in RI.CONDITIONS), 'E1 emulations of Chronos-2 missing')
    return stored, sessions, emu


# ---------------------------------------------------------------- scoring

def trainmode_models(emu):
    """{job id of the intensity study: forecasts} of the training-mode emulation and the largest relative difference of the
    base forecasts of the jobs of a world."""
    preds, base_rel = {}, 0.0
    for w in WORLDS:
        base = emu[w, 'B']['arrays']['F']
        preds[f'F_{FAMILY}_{w}'] = base
        for c in CONDITIONS:
            a = emu[w, c]['arrays']
            base_rel = max(base_rel, rel(a['F'], base))
            preds[f'train_{FAMILY}_{w}_{c}_C'] = a['C']
            for pol in POLICIES:
                preds[f'train_{FAMILY}_{w}_{c}_{pol}'] = a[pol]
    return preds, base_rel


def scored_conditions(preds, d_int, W):
    """The records of B and LM through analyze_intensity_wiki_v01.world_records, called unchanged: the models of the other
    conditions of the intensity study are given as missing, so that their records are undefined, and they are left out."""
    need = {j for w in WORLDS for c in AW.CONDITIONS for j in AW.condition_jobs(FAMILY, w, c, d_int).values()}
    require(set(preds) <= need, 'Unexpected emulated model')
    full = {j: preds.get(j) for j in need}
    rows = [r for w in WORLDS for r in AW.world_records(FAMILY, w, W[w], full, d_int) if r['condition'] in CONDITIONS]
    by_key = {(r['world'], r['condition'], r['metric'], r['policy'], r['scope']): r for r in rows}
    require(len(by_key) == len(rows) and all(r['defined'] for r in rows), 'Records of B or LM missing or undefined')
    return by_key


def tau_draws(by_key, condition, index):
    """Point and draws of the pooled tau (primary loss, all units), from the same resampled worlds as every comparison."""
    s, a, n, excluded = AW.arrays(by_key, condition, MA.PRIMARY, 'overall')
    require(not excluded, 'A world is undefined: ' + condition)
    point, values = AW.pooled_values(s, a, n, index)
    return point['tau'], values['tau']


def log_point(x):
    return None if x is None or not x > 0 else math.log(x)


def abs_log(x):
    v = log_point(x)
    return None if v is None else abs(v)


def log_values(v):
    out = np.full(v.shape, np.nan)
    ok = np.isfinite(v) & (v > 0)
    out[ok] = np.log(v[ok])
    return out


def attribution(reading, r_train, r_eval, interval):
    if reading == 'accurate':
        return 'accounted_for'
    closer = abs_log(r_train) is not None and abs_log(r_eval) is not None and abs_log(r_train) < abs_log(r_eval)
    excludes = interval is not None and (interval[0] > 0 or interval[1] < 0)
    if reading in ('intermediate', 'inaccurate') and closer and excludes:
        return 'partly_accounted_for'
    return 'not_accounted_for'


def spread(values):
    v = np.asarray(values, dtype=np.float64)
    return dict(min=float(v.min()), median=float(np.median(v)), max=float(v.max()))


def analyze(exports):
    d, fr = verify_frozen()
    freeze_utc = utc(fr['created_utc'])
    step0 = RI.step0_reference()
    e1_stored, e1_sessions, emu_e = e1_evaluation_mode(d, step0)
    require(sorted(exports) == sorted(RT.SESSIONS), 'Every session export is required: ' + ', '.join(sorted(RT.SESSIONS)))
    sessions, emu_t, repro = {}, {}, {}
    for session in sorted(RT.SESSIONS):
        sessions[session], got, repro[session] = verify_session(session, exports[session], d, freeze_utc, step0, emu_e)
        emu_t.update(got)
    require(sorted(emu_t) == sorted((w, c) for w in WORLDS for c in CONDITIONS), 'Training-mode emulations missing')

    first, second, d_int = AW.verify_frozen()
    W = {w: MA.world_inputs(w, M.design()) for w in WORLDS}
    index = MA.bootstrap_index()['all16']
    records = AW.session_records(FAMILY, second)
    _, preds_m = AW.load_family(d_int, records)
    require(all(p is not None for p in preds_m.values()), 'A trained model of the intensity study is missing')
    measured = AE.scored(FAMILY, preds_m, d_int, W)
    preds_e, shared = AE.emulated_models(FAMILY, emu_e)
    emulated_eval = AE.scored(FAMILY, preds_e, d_int, W)
    preds_t, base_rel = trainmode_models(emu_t)
    emulated_train = scored_conditions(preds_t, d_int, W)

    path = ROOT / d['base']['intensity_result_chronos2']['path']
    stored_int = json.loads(path.read_text())
    e1c = e1_stored['families'][FAMILY]['conditions']
    conditions, cells, taus = {}, [], {}
    for c in CONDITIONS:
        cmp_t = AE.paired(measured, emulated_train, c, 'overall', index)
        cmp_e = AE.paired(measured, emulated_eval, c, 'overall', index)
        ref = stored_int['pooled'][MA.PRIMARY][c]['overall']['quantities']
        for q in ('tau', 'lambda_X', 'recovery_G'):
            same(cmp_t['measured'][q], ref[q], f'Measured value differs from the intensity RESULT.json: {c} {q}')
        for k in ('r_tau', 'd_lambda', 'd_G'):
            same(cmp_e[k], e1c[c][k], f'Evaluation-mode comparison differs from the E1 RESULT.json: {c} {k}')
        reading_e = AE.reading(cmp_e)
        require(reading_e == e1c[c]['reading'], 'Evaluation-mode reading differs from E1: ' + c)
        taus[c] = {k: tau_draws(by_key, c, index) for k, by_key in (('measured', measured), ('training_mode', emulated_train), ('evaluation_mode', emulated_eval))}
        (pt, vt), (pe, ve) = taus[c]['training_mode'], taus[c]['evaluation_mode']
        require(MA.ratio_point(pt, taus[c]['measured'][0]) == cmp_t['r_tau']['point'], 'Pooled tau differs: ' + c)
        log_ratio = MA.summarize_draws(log_point(MA.ratio_point(pt, pe)), log_values(MA.ratio_values(vt, ve)))
        reading_t = AE.reading(cmp_t)
        att = attribution(reading_t, cmp_t['r_tau']['point'], cmp_e['r_tau']['point'], log_ratio['interval'])
        strata = {}
        for s in STRATA:
            vt_s, ve_s = AE.paired(measured, emulated_train, c, s, index), AE.paired(measured, emulated_eval, c, s, index)
            same(ve_s['emulated']['lambda_X'], e1c[c]['strata'][s]['emulated'], f'Evaluation-mode stratum differs from E1: {c} {s}')
            strata[s] = dict(measured=vt_s['measured']['lambda_X'], training_mode=vt_s['emulated']['lambda_X'], evaluation_mode=ve_s['emulated']['lambda_X'])
        disp = {z: spread([emu_t[w, c]['report']['displacement_norm'][z] / emu_e[FAMILY, w, c]['report']['displacement_norm'][z] for w in WORLDS])
                for z in DISPLACED}
        s0 = [emu_t[w, c]['report']['step0'] for w in WORLDS]
        e1_s0 = [emu_e[FAMILY, w, c]['report']['step0'] for w in WORLDS]
        step0_summary = dict(aligned=sum(x['aligned'] for x in s0), worlds=len(s0), loss_ratio_train=spread([x['loss_ratio_train'] for x in s0]),
                             loss_ratio_eval=spread([x['loss_ratio_eval'] for x in s0]),
                             eval_loss_against_e1_max_rel=max(abs(x['loss_eval'] / y['loss_emulated'] - 1) for x, y in zip(s0, e1_s0)),
                             grad_norm_train_over_eval=spread([x['grad_norm_train'] / x['grad_norm_eval'] for x in s0]))
        conditions[c] = dict(reading=reading_t, attribution=att, training_mode=cmp_t,
                             evaluation_mode=dict(reading=reading_e, emulated=cmp_e['emulated'], r_tau=cmp_e['r_tau'], d_lambda=cmp_e['d_lambda'], d_G=cmp_e['d_G']),
                             log_ratio_to_eval=log_ratio, abs_log_r_tau=dict(training_mode=abs_log(cmp_t['r_tau']['point']),
                                                                             evaluation_mode=abs_log(cmp_e['r_tau']['point'])),
                             strata=strata, displacement_relative_to_e1=disp, step0=step0_summary,
                             max_identity_deviation=abs(cmp_t['d_G']['point'] + cmp_t['d_lambda']['point']))
        cells.append(dict(condition=c, reading=reading_t, attribution=att, r_tau=cmp_t['r_tau']['point'], r_tau_interval=cmp_t['r_tau']['interval'],
                          d_lambda=cmp_t['d_lambda']['point'], d_lambda_interval=cmp_t['d_lambda']['interval'],
                          r_tau_eval=cmp_e['r_tau']['point'], d_lambda_eval=cmp_e['d_lambda']['point'], reading_eval=reading_e,
                          log_ratio_to_eval=log_ratio['point'], log_ratio_to_eval_interval=log_ratio['interval'],
                          tau_measured=cmp_t['measured']['tau']['point'], tau_training_mode=cmp_t['emulated']['tau']['point'],
                          tau_evaluation_mode=cmp_e['emulated']['tau']['point'], lambda_X_measured=cmp_t['measured']['lambda_X']['point'],
                          lambda_X_training_mode=cmp_t['emulated']['lambda_X']['point'], lambda_X_evaluation_mode=cmp_e['emulated']['lambda_X']['point'],
                          step0_aligned=f"{step0_summary['aligned']}/{step0_summary['worlds']}"))
    ratio_b_lm = {k: MA.summarize_draws(MA.ratio_point(taus['B'][k][0], taus['LM'][k][0]), MA.ratio_values(taus['B'][k][1], taus['LM'][k][1]))
                  for k in ('measured', 'training_mode', 'evaluation_mode')}
    train_jobs = [v['report'] for v in emu_t.values()]
    records_summary = dict(
        equivalence_max_rel=max(r['equivalence']['max_rel'] for r in train_jobs),
        base_forecast_max_rel_within_worlds=base_rel,
        base_forecast_max_rel_against_e1=max(rel(emu_t[w, c]['arrays']['F'], emu_e[FAMILY, w, c]['arrays']['F']) for w in WORLDS for c in CONDITIONS),
        e1_shared_model_checks=shared,
        generator=dict(rng_consumption_equal_jobs=sum(v['info']['rng_consumption_equal'] is True for v in emu_t.values()), jobs=len(emu_t),
                       dropout_rates=sorted({x for v in emu_t.values() for x in v['info']['dropout_rates']}),
                       dropout_modules=spread([len(v['info']['dropout_rates']) for v in emu_t.values()]),
                       dropout_rate_config=sorted({v['info']['dropout_rate_config'] for v in emu_t.values()})),
        backward_calls_equal_to_e1=sum(emu_t[w, c]['report']['backward_calls'] == emu_e[FAMILY, w, c]['report']['backward_calls'] for w in WORLDS for c in CONDITIONS),
        replay_passes=sorted({json.dumps(r['replay_passes']) for r in train_jobs}))
    summary = dict(readings={k: [c for c in CONDITIONS if conditions[c]['reading'] == k] for k in ('accurate', 'intermediate', 'inaccurate', 'undefined')},
                   attribution={k: [c for c in CONDITIONS if conditions[c]['attribution'] == k] for k in READINGS['attribution']})
    return dict(result_id='gradpred_trainmode_result_v01', created_utc=now(), design_sha256=RT.DESIGN_SHA,
                freeze_record=dict(path=str(FREEZE.relative_to(ROOT) if FREEZE.is_relative_to(ROOT) else FREEZE), sha256=P.file_sha(FREEZE),
                                   created_utc=fr['created_utc']),
                analysis_script_sha256=P.file_sha(Path(__file__)), readings_rule=d['analysis']['readings'], primary_loss=MA.PRIMARY,
                bootstrap=dict(seed_sequence=list(MA.BOOT_KEY), draws=MA.DRAWS, interval='numpy.quantile [0.025, 0.975], linear', set='all16'),
                family=FAMILY, summary=summary, conditions=conditions, tau_ratio_B_over_LM=ratio_b_lm, cells=cells, reproduction=repro,
                records=records_summary, sessions=sessions, e1_sessions=e1_sessions, p_values=None,
                environment=dict(python=platform.python_version(), numpy=np.__version__),
                stated_before_the_runs=d['stated_before_the_runs'], what_is_known=d['what_is_known'], interpretation=d['interpretation'])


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
    print(json.dumps(result['summary'], indent=1))


if __name__ == '__main__':
    main()
