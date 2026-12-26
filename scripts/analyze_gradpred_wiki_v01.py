"""Analysis of the frozen-gradient emulation of the Wikipedia main grid (gate G0); runs once.

Design: protocol/gradpred_wiki_design_v01.json, frozen with the emulation code and this script before any emulated
forecast existed (protocol/gradpred_wiki_freeze_record_v01.json). Inputs: the export folders of the two Colab sessions
(export_index.json and its parts, as copied from Drive) and the verified main-grid sessions of every family
(evidence/tpami_main_wiki_v01).
  1. Session verification, in memory (nothing is extracted to disk): parts and archive hashes, bundle, GPU, job list,
     stages, and every job record (design, sources, GPU, status, order in time, base state, equivalence, additivity,
     file and array hashes of the saved forecasts).
  2. Measured values: the trained forecasts are reloaded through the frozen main-grid path (verify_frozen,
     session_run, verify_session) and scored by the frozen functions; the pooled values of the primary cells must
     equal RESULT.json of the family.
  3. Predicted values: the emulated forecasts are scored and pooled by the same functions (emulated policies against
     the emulated control, base forecasts of the emulation job).
  4. The primary comparison over the 16 cells (similarity stratum x family) with the two criteria of the design, and
     the descriptive comparisons listed there. No p-values.
Usage: python3 scripts/analyze_gradpred_wiki_v01.py --export fast3=DIR --export tirex=DIR --out-dir DIR
"""
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import argparse, csv, hashlib, io, json, math, platform, sys, tarfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_gradpred_wiki_v01 as R
import analyze_tpami_main_wiki_v01 as AN

M, X, S = AN.M, AN.X, AN.S
FREEZE = ROOT / 'protocol/gradpred_wiki_freeze_record_v01.json'
MANIFEST = ROOT / 'dist/gradpred_wiki_bundle_manifest_v01.json'
MAIN_EVIDENCE = ROOT / 'evidence/tpami_main_wiki_v01'
FAMILIES = ('chronos2', 'timesfm25', 'moirai2', 'tirex')
MODELS = ('F', 'C') + R.TREATED
SOURCES = dict(runner_sha256='scripts/run_gradpred_wiki_v01.py', core_sha256='scripts/gradpred_core_v01.py',
               main_runner_sha256='scripts/run_tpami_main_wiki_v01.py', execution_core_sha256='scripts/run_tpami_lr_pilot_v01b.py',
               adapters_sha256='scripts/tpami_model_adapters_v01.py')
PRIMARY_GROUP, PRIMARY_SET, STRATA = 'half_pooled', 'all16', ('stratum_0', 'stratum_1', 'stratum_2', 'stratum_3')
RANK_THRESHOLD, RATIO_RANGE, SHARE = 0.6, (0.5, 2.0), 2 / 3
OVERALL = ('lambda_sib', 'lambda_far', 'recovery_G', 'tau', 'sigma_sib', 'sigma_far')
TWIN = np.arange(64) ^ 1
require, num = AN.require, AN.num
sha = lambda b: hashlib.sha256(b).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------- freeze and session exports

def verify_frozen():
    require(R.DESIGN_SHA is not None, 'The gradient-predictor design is not frozen')
    d = R.design()
    require(d['status'].startswith('frozen'), 'Design status is not frozen')
    fr = json.loads(FREEZE.read_text())
    require(fr['design_sha256'] == R.DESIGN_SHA and fr['files']['scripts/analyze_gradpred_wiki_v01.py'] == X.file_sha(Path(__file__)),
            'Design or analysis script differs from the freeze record')
    changed = [p for p, h in fr['files'].items() if X.file_sha(ROOT / p) != h]
    require(not changed, 'Frozen files changed: ' + ', '.join(changed))
    a = d['analysis']['primary']
    require(d['analysis']['bootstrap']['draws'] == AN.DRAWS and d['analysis']['bootstrap']['seed_sequence'] == list(AN.BOOT_KEY) and a['cells'] == 16,
            'Design and analysis constants differ')
    return d, fr


def read_export(session, folder):
    """Join the parts of one session export and return (index, {member name: bytes}); nothing is written."""
    folder = Path(folder)
    idx = json.loads((folder / 'export_index.json').read_text())
    require(idx['run_id'].startswith(f'gradpred_wiki_{session}_'), 'Export belongs to another session: ' + idx['run_id'])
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


def check_job(j, session, r, files, d, sources):
    """One job record against the frozen design and sources. files: 'emulation.npz' and 'emulation_info.json' bytes of an
    emulation job. Returns (arrays, info) for an emulation job, None for a gate."""
    require(r['job'] == j and r['session'] == session and r['status'] == 'passed' and r['design_sha256'] == R.DESIGN_SHA
            and r['main_grid_design_sha256'] == M.DESIGN_SHA, 'Job record not passed or not bound to the frozen design: ' + j['id'])
    require(all(r[k] == v for k, v in sources.items()), 'Job ran other sources: ' + j['id'])
    require((r.get('environment') or {}).get('gpu') == R.REQUIRED_GPU, 'GPU differs: ' + j['id'])
    if j['kind'] == 'gate':
        require(r.get('gate_passed') is True, 'Gate did not pass: ' + j['id'])
        return None
    E = d['emulation']
    require(r['initial_state_sha256'] == d['base_state_sha256'][j['family']] and r['training_mode'] is False,
            'Base state or mode differs: ' + j['id'])
    require((j['family'] not in E['equivalence']['required_for'] or r['equivalence']['max_rel'] <= E['equivalence']['tolerance'])
            and r['additivity']['relative_gradient_difference'] <= E['additivity_tolerance'], 'Equivalence or additivity outside the tolerance: ' + j['id'])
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
    require(set(arrays) == set(MODELS), 'Unexpected emulation arrays: ' + j['id'])
    for k, v in arrays.items():
        require(v.dtype == np.float32 and v.shape == (3, 64, X.H_LEN) and np.isfinite(v).all()
                and X.array_hash(v) == r['emulation']['array_hashes'][k], 'Emulated forecasts malformed: ' + j['id'] + ' ' + k)
    info = json.loads(files['emulation_info.json'])
    require(len(info['control_steps']) == X.STEPS and len(info['pair_info']) == 32 and isinstance(r['peak_cuda_allocated_bytes'], int)
            and isinstance(r['parameter_count'], int) and isinstance(r['replay_passes'], list), 'Emulation record incomplete: ' + j['id'])
    return arrays, info


def verify_session(session, folder, d, freeze_utc):
    """Every job record of one session; returns the session summary and {(family, world): report, arrays, info}."""
    idx, files = read_export(session, folder)
    J = lambda name: json.loads(files[name])
    manifest = json.loads(MANIFEST.read_text())
    run = J('evidence/run.json')
    require(run['run_id'] == idx['run_id'] and run['zip_sha256'] == manifest['zip_sha256'] and manifest['design_sha256'] == R.DESIGN_SHA,
            'The run used another bundle or design')
    require(J('evidence/gpu.json')['name'] == R.REQUIRED_GPU and idx['gpu'] == R.REQUIRED_GPU, 'GPU differs: ' + session)
    jobs = R.job_list(session, d)
    require(J('evidence/job_list.json') == jobs, 'Job list differs from the frozen list: ' + session)
    require(all(s['returncode'] == 0 for s in J('evidence/stages.json')), 'A stage failed: ' + session)
    require(J('evidence/jobs_completed.json')['count'] == sum(j['kind'] != 'gate' for j in jobs), 'Session incomplete: ' + session)
    found = sorted({PurePosixPath(n).parts[2] for n in files if n.startswith('out/jobs/')})
    require(found == sorted(j['id'] for j in jobs), 'Job folders differ from the frozen list: ' + session)
    sources = {k: X.file_sha(ROOT / p) for k, p in SOURCES.items()}
    out, previous, seconds = {}, None, 0.0
    for j in jobs:
        base = f"out/jobs/{j['id']}/"
        r = J(base + 'result.json')
        got = check_job(j, session, r, {n[len(base):]: b for n, b in files.items() if n.startswith(base)}, d, sources)
        start, finish = AN.utc(r['started_utc']), AN.utc(r['finished_utc'])
        require(freeze_utc < start < finish and (previous is None or previous <= start), 'Jobs before the freeze, overlapping or out of order: ' + j['id'])
        previous = finish
        seconds += r['elapsed_seconds']
        if got is not None:
            out[j['family'], j['world']] = dict(report=r, arrays=got[0], info=got[1])
    summary = dict(session=session, run_id=idx['run_id'], archive_sha256=idx['archive_sha256'], bundle_zip_sha256=run['zip_sha256'],
                   jobs=len(jobs), job_seconds=seconds, first_job_started_utc=J(f"out/jobs/{jobs[0]['id']}/result.json")['started_utc'],
                   last_job_finished_utc=previous.isoformat(),
                   peak_cuda_allocated_bytes_max=max(v['report']['peak_cuda_allocated_bytes'] for v in out.values()))
    return summary, out


# ---------------------------------------------------------------- scoring and pooling (frozen main-grid functions)

def main_grid_models(family, d_main, W, freeze_main):
    """Trained forecasts and job records of one family, through the frozen verification path of the main grid."""
    preds, recs = {}, {}
    for session in (f'{family}_old', f'{family}_new'):
        run, vrec = AN.session_run(session, MAIN_EVIDENCE / 'sessions' / f'{session}_verification.json', freeze_main)
        _, rr, pr = AN.verify_session(session, run, d_main, W, AN.utc(freeze_main['created_utc']), AN.utc(vrec['jobs_completed_utc']))
        preds.update(pr); recs.update(rr)
    models = {w: {m: p for m, p in AN.world_models(family, w, preds).items() if p is not None} for w in AN.WORLDS}
    return models, recs


def score(family, W, models):
    """Losses, per-world records and their index for one family's models {world: {model: median [3, 64, 16]}}."""
    L = {w: {m: AN.losses_of(p, W[w]) for m, p in models[w].items()} for w in AN.WORLDS}
    rows = [r for w in AN.WORLDS for r in AN.world_records(family, w, W[w], L[w])]
    by_key = {(r['world'], r['metric'], r['policy'], r['scope']): r for r in rows}
    require(len(by_key) == len(rows), 'Duplicate record key')
    return L, by_key


def pooled(by_key, group, scope, index):
    res, _, draws = AN.pooled_group(by_key, group, scope, AN.PRIMARY, index)
    return res[PRIMARY_SET]['quantities'], draws[PRIMARY_SET]


def both(measured, predicted, group, scope, index, names):
    """Measured and predicted pooled quantities with intervals, and the predicted-minus-measured difference per draw."""
    qm, dm = pooled(measured, group, scope, index)
    qp, dp = pooled(predicted, group, scope, index)
    out = {}
    for name in names:
        if name not in qm:
            continue
        a, b = qm[name], qp[name]
        point = None if a['point'] is None or b['point'] is None else b['point'] - a['point']
        out[name] = dict(measured=a, predicted=b, predicted_minus_measured=AN.summarize_draws(point, dp[name] - dm[name]))
    return out


# ---------------------------------------------------------------- the criteria

def average_ranks(values):
    x = np.asarray(values, dtype=np.float64)
    order = np.argsort(x, kind='mergesort')
    ranks = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(a, b):
    ra, rb = average_ranks(a), average_ranks(b)
    require(ra.std() > 0 and rb.std() > 0, 'Rank correlation undefined: constant values')
    return float(np.corrcoef(ra, rb)[0, 1])


def criteria(cells):
    """cells: dicts with measured and predicted (point estimates) and interval (measured). Design analysis.primary. A
    cell without a defined prediction (emulated tau of 0) fails the rank criterion and counts as outside the range."""
    require(len(cells) == 16 and all(c['measured'] is not None for c in cells), 'A measured primary cell is undefined')
    undefined = sum(c['predicted'] is None for c in cells)
    rho = None if undefined else spearman([c['predicted'] for c in cells], [c['measured'] for c in cells])
    informative = 0
    inside = 0
    for c in cells:
        c['measured_interval_excludes_0'] = bool(c['interval'][0] > 0 or c['interval'][1] < 0)
        c['ratio'] = c['predicted'] / c['measured'] if c['measured_interval_excludes_0'] and c['predicted'] is not None else None
        c['within_factor_2'] = None if not c['measured_interval_excludes_0'] else bool(c['ratio'] is not None and RATIO_RANGE[0] <= c['ratio'] <= RATIO_RANGE[1])
        informative += c['measured_interval_excludes_0']
        inside += bool(c['within_factor_2'])
    rank_met = bool(rho is not None and rho >= RANK_THRESHOLD)
    calibration_met = bool(informative > 0 and inside >= SHARE * informative - 1e-12)
    return dict(spearman=rho, rank_threshold=RANK_THRESHOLD, rank_criterion_met=rank_met, undefined_predictions=int(undefined),
                informative_cells=int(informative), within_factor_2=int(inside), required_share=SHARE, ratio_range=list(RATIO_RANGE),
                calibration_criterion_met=calibration_met, passed=bool(rank_met and calibration_met))


# ---------------------------------------------------------------- descriptive comparisons

def pearson(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def unit_agreement(W, Lm, Lp, policies):
    """Emulated against measured loss changes (policy minus control, pre period, primary metric) of exposed and of
    sibling units, over all worlds and the given policies; overall and by stratum."""
    pairs = {(g, k): ([], []) for g in ('exposed', 'sibling') for k in ('all', 0, 1, 2, 3)}
    for w in AN.WORLDS:
        for pol in policies:
            mask = W[w]['masks'][pol]
            dm = Lm[w][pol][AN.PRIMARY][0] - Lm[w]['C'][AN.PRIMARY][0]
            dp = Lp[w][pol][AN.PRIMARY][0] - Lp[w]['C'][AN.PRIMARY][0]
            for g, sel in (('exposed', mask == 1), ('sibling', (mask == 0) & (mask[TWIN] == 1))):
                for k in ('all', 0, 1, 2, 3):
                    use = sel if k == 'all' else sel & (S.STRATA_LAYOUT == k)
                    pairs[g, k][0].extend(dm[use]); pairs[g, k][1].extend(dp[use])
    out = {}
    for (g, k), (a, b) in pairs.items():
        a, b = np.asarray(a), np.asarray(b)
        out.setdefault(g, {})['all' if k == 'all' else f'stratum_{k}'] = dict(
            n=int(len(a)), pearson=pearson(a, b), mean_measured=num(a.mean()), mean_predicted=num(b.mean()),
            slope_through_origin=num(float(a @ b) / float(a @ a)) if float(a @ a) > 0 else None)
    return out


def forecast_agreement(trained, emulated, policies):
    """Relative error and cosine between emulated and trained forecast changes, averaged over worlds (and policies)."""
    def pair(a, b):
        a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        return (float(np.linalg.norm(b - a)) / na if na > 0 else math.nan, float(a @ b) / (na * nb) if na > 0 and nb > 0 else math.nan, nb / na if na > 0 else math.nan)
    rows = dict(policy=[], control=[])
    base = []
    for w in AN.WORLDS:
        t, e = trained[w], emulated[w]
        rows['control'].append(pair(t['C'] - t['F'], e['C'] - e['F']))
        rows['policy'] += [pair(t[p] - t['C'], e[p] - e['C']) for p in policies]
        base.append(float(np.abs(e['F'].astype(np.float64) - t['F'].astype(np.float64)).max()))
    stat = lambda v: dict(mean_relative_error=num(np.mean([x[0] for x in v])), mean_cosine=num(np.mean([x[1] for x in v])),
                          mean_norm_ratio=num(np.mean([x[2] for x in v])), n=len(v))
    return dict(policy_minus_control=stat(rows['policy']), control_minus_base=stat(rows['control']),
                base_forecast_max_abs_difference=max(base), base_forecast_bit_identical_worlds=int(sum(x == 0.0 for x in base)))


def step0(family, recs, emu):
    """Step 0 of the control at the base parameters (evaluation mode) against the values logged by the training job
    (training mode), from the job reports; the logged values are re-read from the verified main-grid records."""
    loss, norm = [], []
    for w in AN.WORLDS:
        log, s0 = recs[f'train_{family}_{w}_C'], emu[family, w]['report']['step0']
        require(s0['loss_logged'] == log['losses'][0], 'Step-0 reference differs from the main-grid record')
        loss.append(s0['loss_emulated'] / s0['loss_logged'])
        if s0['grad_norm_logged'] is not None:
            require(s0['grad_norm_logged'] == log['grad_norms_before_clipping'][0], 'Step-0 reference differs from the main-grid record')
            norm.append(s0['grad_norm_emulated'] / s0['grad_norm_logged'])
    stat = lambda v: None if not v else dict(min=min(v), mean=AN.fmean(v), max=max(v))
    return dict(loss_ratio_emulated_over_logged=stat(loss), grad_norm_ratio_emulated_over_logged=stat(norm),
                note='Chronos-2 trains with dropout 0.1 and logs only the clipped norm; its loss ratio is not gated')


def alignment(family, emu):
    """Cosines of the unit gradient differences: sibling pairs and units of different pairs, by stratum (8 pairs each)."""
    out = {}
    for k in range(4):
        sib, other, true = [], [], []
        for w in AN.WORLDS:
            for p in emu[family, w]['info']['pair_info'][8 * k:8 * k + 8]:
                for store, key in ((sib, 'cos_delta'), (true, 'cos_true'), (other, 'cos_delta_other_pair')):
                    if p[key] is not None:
                        store.append(p[key])
        mean = lambda v: AN.fmean(v) if v else None
        out[f'stratum_{k}'] = dict(sibling_cos_delta_mean=mean(sib), sibling_cos_true_mean=mean(true),
                                   other_pair_cos_delta_mean=mean(other), pairs=len(sib))
    return out


# ---------------------------------------------------------------- main analysis

def analyze(exports):
    d, fr = verify_frozen()
    freeze_utc = AN.utc(fr['created_utc'])
    require(sorted(exports) == sorted(R.SESSIONS), 'Both session exports are required: ' + ', '.join(sorted(R.SESSIONS)))
    sessions, emu = {}, {}
    for session in sorted(R.SESSIONS):
        sessions[session], got = verify_session(session, exports[session], d, freeze_utc)
        emu.update(got)
    require(sorted(emu) == sorted((f, w) for f in FAMILIES for w in AN.WORLDS), 'Emulations missing')
    _, freeze_main = AN.verify_frozen()
    d_main = M.design()
    W = {w: AN.world_inputs(w, d_main) for w in AN.WORLDS}
    index = AN.bootstrap_index()
    cells, families = [], {}
    for family in FAMILIES:
        for w in AN.WORLDS:
            require(emu[family, w]['report']['evaluation_sha256'] == M.resolve(w, d_main)['evaluation'][1], 'Emulation used other evaluation arrays')
        trained, recs = main_grid_models(family, d_main, W, freeze_main)
        require(all(set(MODELS) <= set(trained[w]) for w in AN.WORLDS), 'A trained model of the family is missing (non-finite job)')
        emulated = {w: emu[family, w]['arrays'] for w in AN.WORLDS}
        Lm, measured = score(family, W, trained)
        Lp, predicted = score(family, W, emulated)
        stored = json.loads((MAIN_EVIDENCE / family / 'RESULT.json').read_text())['pooled'][AN.PRIMARY]
        primary = {}
        for scope in STRATA:
            cmp = both(measured, predicted, PRIMARY_GROUP, scope, index, ('lambda_sib', 'tau', 'sigma_sib', 'recovery_G'))
            ref = stored[PRIMARY_GROUP][scope][PRIMARY_SET]['quantities']['lambda_sib']
            got = cmp['lambda_sib']['measured']
            require(all(math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12) for a, b in zip([got['point']] + got['interval'], [ref['point']] + ref['interval'])),
                    f'Measured value differs from RESULT.json: {family} {scope}')
            primary[scope] = cmp
            cells.append(dict(family=family, stratum=scope, measured=got['point'], interval=got['interval'],
                              predicted=cmp['lambda_sib']['predicted']['point'], predicted_interval=cmp['lambda_sib']['predicted']['interval'],
                              tau_measured=cmp['tau']['measured']['point'], tau_predicted=cmp['tau']['predicted']['point'],
                              sigma_sib_measured=cmp['sigma_sib']['measured']['point'], sigma_sib_predicted=cmp['sigma_sib']['predicted']['point']))
        overall = {g: both(measured, predicted, g, 'overall', index, OVERALL) for g in AN.GROUPS}
        families[family] = dict(
            learning_rate=d['learning_rates'][family], primary=primary, overall=overall,
            unit_level=dict(half_saturation=unit_agreement(W, Lm, Lp, AN.HALF), sparse={p: unit_agreement(W, Lm, Lp, (p,)) for p in ('Q', 'L', 'S', 'T')}),
            forecast_level=dict(half_saturation=forecast_agreement(trained, emulated, AN.HALF),
                                **{p: forecast_agreement(trained, emulated, (p,)) for p in ('Q', 'L', 'S', 'T')}),
            control_step_0=step0(family, recs, emu), gradient_alignment=alignment(family, emu),
            engineering=dict(seconds_per_world=AN.fmean([emu[family, w]['report']['elapsed_seconds'] for w in AN.WORLDS]),
                             replay_passes=emu[family, AN.WORLDS[0]]['report']['replay_passes'], delta_cache=emu[family, AN.WORLDS[0]]['report']['delta_cache'],
                             parameter_count=emu[family, AN.WORLDS[0]]['report']['parameter_count'],
                             additivity_max=max(emu[family, w]['report']['additivity']['relative_gradient_difference'] for w in AN.WORLDS),
                             equivalence_max_rel=max(emu[family, w]['report']['equivalence']['max_rel'] for w in AN.WORLDS),
                             control_clip_min=min(s['clip'] for w in AN.WORLDS for s in emu[family, w]['info']['control_steps']),
                             control_clip_max=max(s['clip'] for w in AN.WORLDS for s in emu[family, w]['info']['control_steps'])))
    g0 = criteria(cells)
    result = dict(
        status='g0_passed' if g0['passed'] else 'g0_not_passed', created_utc=now(), design_sha256=R.DESIGN_SHA,
        freeze_record=dict(path=AN.rel(FREEZE), sha256=X.file_sha(FREEZE), created_utc=fr['created_utc']),
        analysis_script_sha256=X.file_sha(Path(__file__)), main_grid_design_sha256=M.DESIGN_SHA,
        role=d['role'], primary_definition=d['analysis']['primary'], g0=g0, cells=cells, families=families, sessions=sessions,
        bootstrap=dict(seed_sequence=list(AN.BOOT_KEY), draws=AN.DRAWS, interval='numpy.quantile [0.025, 0.975], linear', batch_set=PRIMARY_SET),
        environment=dict(python=platform.python_version(), numpy=np.__version__), p_values=None,
        consequences=d['consequences'], limits=d['limits'])
    return result


def cells_csv(cells):
    fields = ['family', 'stratum', 'measured', 'interval_low', 'interval_high', 'predicted', 'predicted_interval_low', 'predicted_interval_high',
              'measured_interval_excludes_0', 'ratio', 'within_factor_2', 'tau_measured', 'tau_predicted', 'sigma_sib_measured', 'sigma_sib_predicted']
    buf = io.StringIO()
    wr = csv.DictWriter(buf, fieldnames=fields, lineterminator='\n')
    wr.writeheader()
    for c in cells:
        row = dict(c, interval_low=c['interval'][0], interval_high=c['interval'][1],
                   predicted_interval_low=(c['predicted_interval'] or [None, None])[0], predicted_interval_high=(c['predicted_interval'] or [None, None])[1])
        wr.writerow({k: ('' if row.get(k) is None else row[k]) for k in fields})
    return buf.getvalue()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--export', action='append', required=True, help='SESSION=FOLDER (twice: fast3 and tirex)')
    ap.add_argument('--out-dir', type=Path, required=True)
    a = ap.parse_args(argv)
    require(not a.out_dir.exists(), 'The analysis runs once; output folder exists')
    exports = dict(item.split('=', 1) for item in a.export)
    result = analyze(exports)
    a.out_dir.mkdir(parents=True)
    (a.out_dir / 'RESULT.json').write_text(json.dumps(result, indent=1, allow_nan=False) + '\n')
    (a.out_dir / 'CELLS.csv').write_text(cells_csv(result['cells']))
    print(json.dumps(dict(status=result['status'], g0=result['g0'], out=str(a.out_dir)), indent=1))


if __name__ == '__main__':
    main()
