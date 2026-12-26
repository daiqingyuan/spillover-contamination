"""Analysis of the pilot of the language-model module (protocol/llm_module_pilot_design_v01.json: g1). Exploratory.

Per family (run once, after the session passed scripts/verify_llm_module_pilot_session_v01.py):
  stage A   the table of the learning-rate rule (from the verified selection)
  stage B   policy Q against the control C in every world: tau, sigma_sib, sigma_far and the other quantities of the first
            period of the frozen scorer (scripts/score_tpami_wiki_v01.py record; the pilot has one evaluation period, which
            is passed in the place of all three; only first-period quantities are read), for the whole world and per stratum
  pooling   the mean over the worlds of every quantity; ratios of the pooled means: lambda_sib = sigma_sib / tau,
            lambda_far = sigma_far / tau, (sigma_sib - sigma_far) / tau
  interval  world bootstrap: default_rng(SeedSequence([master_seed, 40])).integers(0, W, size=(10000, W)); numpy.quantile
            [0.025, 0.975] over the draws in which the ratio is defined
  losses    primary: mean negative log-likelihood of the target tokens; also the two sensitivity losses of the design
G1 (--g1, after the three families): passes when the interval of lambda_sib at Q (primary loss, whole world) lies above 0 for
at least two families; a family without an admissible learning rate, or flagged no_detectable_effect, does not count.
Usage: python3 scripts/analyze_llm_module_pilot_v01.py --family F --record evidence/llm_module_v01/pilot/sessions/F_pilot_verification.json
       python3 scripts/analyze_llm_module_pilot_v01.py --g1
"""
from pathlib import Path
import argparse, csv, json

import numpy as np

import run_llm_module_pilot_v01 as R
import score_tpami_wiki_v01 as S

ROOT = R.ROOT
FREEZE_RECORD = ROOT / 'protocol/llm_module_pilot_freeze_record_v01.json'
RUN_COPIES = ROOT / 'evidence/llm_module_v01/pilot/run_copies'
OUT_ROOT = ROOT / 'evidence/llm_module_v01/pilot/analysis'
LOSSES = ('loss_target', 'loss_all', 'loss_target_per_char')
PRIMARY = 'loss_target'
SCOPES = ('overall', 'stratum_0', 'stratum_1', 'stratum_2', 'stratum_3')
MEANS = ('tau', 'sigma_X', 'sigma_sib', 'sigma_far', 'I')
RATIOS = dict(lambda_sib=('sigma_sib', 'tau'), lambda_far=('sigma_far', 'tau'), lambda_X=('sigma_X', 'tau'))
DRAWS, BOOT_KEY = 10000, 40
POLICY, CONTROL = 'Q', 'C'
require = R.require


def num(x):
    return None if x is None or not np.isfinite(x) else float(x)


def bootstrap_index(master, n_worlds):
    return np.random.default_rng(np.random.SeedSequence([master, BOOT_KEY])).integers(0, n_worlds, size=(DRAWS, n_worlds))


def summarize(point, draws):
    ok = np.isfinite(draws)
    return dict(point=num(point), interval=[float(x) for x in np.quantile(draws[ok], [0.025, 0.975])] if ok.any() else None, draws_dropped=int((~ok).sum()))


def ratio(a, b):
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(b != 0, a / np.where(b != 0, b, 1.0), np.nan)


def read_losses(folder, job_id):
    with np.load(Path(folder) / 'out/jobs' / job_id / 'evaluation.npz', allow_pickle=False) as z:
        return {k: z[k].astype(np.float64) for k in LOSSES}


def world_record(loss_q, loss_c, loss_f, mask, w, scope):
    """The first-period quantities of the frozen scorer for policy Q against C in one world."""
    three = lambda x: np.stack([x, x, x])
    rec = S.record({POLICY: three(loss_q), CONTROL: three(loss_c), 'F': three(loss_f)}, POLICY, CONTROL, np.asarray(mask, dtype=np.int64), w, scope)
    return {k: rec[k] for k in MEANS + ('n_exposed', 'n_sib', 'n_far', 'max_identity_residual')}


def pooled(values, index):
    """values: {quantity: array over worlds}. Point and interval of every mean, of the ratios and of (sigma_sib - sigma_far) / tau."""
    out, draws = {}, {}
    for q in MEANS:
        draws[q] = values[q][index].mean(axis=1)
        out[q] = summarize(values[q].mean(), draws[q])
    for name, (a, b) in RATIOS.items():
        out[name] = summarize(ratio(values[a].mean(), values[b].mean()), ratio(draws[a], draws[b]))
    out['sib_minus_far_over_tau'] = summarize(ratio(values['sigma_sib'].mean() - values['sigma_far'].mean(), values['tau'].mean()),
                                              ratio(draws['sigma_sib'] - draws['sigma_far'], draws['tau']))
    return out


def stage_b(folder, family, d, man):
    """World records and pooled results of stage B: {loss: {scope: pooled}}, rows."""
    worlds = man['world_keys']
    index = bootstrap_index(int(d['master_seed']), len(worlds))
    data, rows = {}, []
    for w, world in enumerate(worlds):
        meta, arrays = R.load_world(world)
        require(meta['local_index'] == w, 'World order differs')
        q, c, f = (read_losses(folder, job) for job in (f'train_{family}_{world}_{POLICY}_sel', f'train_{family}_{world}_{CONTROL}_sel', f'f_eval_{family}_{world}'))
        for loss in LOSSES:
            for scope in SCOPES:
                rec = world_record(q[loss], c[loss], f[loss], arrays[f'mask_{POLICY}'], w, scope)
                data[(loss, scope, world)] = rec
                rows.append(dict(family=family, world=world, loss=loss, scope=scope, **rec))
    result = {}
    for loss in LOSSES:
        result[loss] = {}
        for scope in SCOPES:
            values = {q: np.array([data[(loss, scope, world)][q] for world in worlds], dtype=np.float64) for q in MEANS}
            result[loss][scope] = pooled(values, index)
    return result, rows


def analyze(family, record_path, worlds_dir=None):
    d = R.design()
    man = R.open_worlds(d, worlds_dir)                 # worlds_dir: test mode only
    fr = json.loads(FREEZE_RECORD.read_text())
    require(fr['design']['sha256'] == R.DESIGN_SHA and fr['analysis_sha256'] == R.file_sha(__file__) and fr['scorer_sha256'] == R.file_sha(S.__file__),
            'Design, analysis script or scorer differ from the freeze record')
    rec = json.loads(Path(record_path).read_text())
    require(rec['status'] == 'passed' and rec['family'] == family and rec['design_sha256'] == R.DESIGN_SHA and rec['verifier_sha256'] == fr['verifier_sha256'],
            'The session is not verified with the frozen verifier and design')
    folder = RUN_COPIES / rec['run_id']
    for job_id, digest in rec['result_sha256'].items():
        require(R.file_sha(folder / 'out/jobs' / job_id / 'result.json') == digest, 'A job record changed after the verification: ' + job_id)
    sel = rec['selection']
    result = dict(result_id='llm_module_pilot_family_result_v01', status='exploratory pilot', family=family, session=rec['session'], run_id=rec['run_id'],
                  design_sha256=R.DESIGN_SHA, worlds_manifest_sha256=rec['worlds_manifest_sha256'], verification_record_sha256=R.file_sha(record_path),
                  analysis_sha256=R.file_sha(__file__), scorer_sha256=R.file_sha(S.__file__), created_utc=R.now(), worlds=man['world_keys'],
                  selection=sel, nonfinite_jobs=rec['nonfinite_jobs'], gpu=rec['gpu'], train_seconds_median=rec['train_seconds_median'],
                  peak_cuda_allocated_bytes_max=rec['peak_cuda_allocated_bytes_max'], policy=POLICY, control=CONTROL,
                  bootstrap=dict(draws=DRAWS, key=[int(d['master_seed']), BOOT_KEY], unit='world'), stage_b=None, g1=None)
    rows = []
    if sel is not None and sel['selected_lr'] is not None:
        result['stage_b'], rows = stage_b(folder, family, d, man)
        lam = result['stage_b'][PRIMARY]['overall']['lambda_sib']
        counts = sel['flag'] is None
        result['g1'] = dict(lambda_sib=lam, counts_for_g1=counts, interval_above_zero=bool(counts and lam['interval'] is not None and lam['interval'][0] > 0))
    else:
        result['g1'] = dict(lambda_sib=None, counts_for_g1=False, interval_above_zero=False)
    return result, rows


def write_family(result, rows, out_root=None):
    out = Path(out_root or OUT_ROOT) / result['family']
    require(not out.exists(), 'The family was analysed before: ' + str(out))
    out.mkdir(parents=True)
    R.write_json(out / 'RESULT.json', result)
    if rows:
        with open(out / 'RECORDS.csv', 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return out


def g1(d, out_root=None):
    """The decision of the gate from the three family results."""
    out_root = Path(out_root or OUT_ROOT)
    families, rows = list(d['families']), {}
    for f in families:
        path = out_root / f / 'RESULT.json'
        require(path.is_file(), 'No result of the family: ' + f)
        res = json.loads(path.read_text())
        require(res['design_sha256'] == R.file_sha(R.DESIGN) and res['family'] == f, 'A family result belongs to another design')
        rows[f] = dict(res['g1'], selected_lr=None if res['selection'] is None else res['selection']['selected_lr'],
                       flag=None if res['selection'] is None else res['selection']['flag'], result_sha256=R.file_sha(path))
    passing = [f for f in families if rows[f]['interval_above_zero']]
    return dict(result_id='llm_module_pilot_g1_v01', status='exploratory pilot', design_sha256=R.file_sha(R.DESIGN), created_utc=R.now(),
                criterion='the 95% world-bootstrap interval of lambda_sib at Q lies above 0 for at least two of the three families',
                families=rows, families_passing=passing, g1_passed=len(passing) >= 2)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--family')
    ap.add_argument('--record')
    ap.add_argument('--g1', action='store_true')
    a = ap.parse_args(argv)
    require(not R.TEST_MODE and not R.REHEARSAL, 'The analysis has no test mode')
    d = R.design()
    if a.g1:
        path = OUT_ROOT / 'G1_RESULT.json'
        require(not path.exists(), 'The G1 result exists')
        res = g1(d)
        R.write_json(path, res)
        print(json.dumps(dict(g1_passed=res['g1_passed'], families_passing=res['families_passing'],
                              lambda_sib={f: r['lambda_sib'] for f, r in res['families'].items()}), indent=1))
        return
    require(a.family in d['families'] and a.record, '--family and --record are required')
    result, rows = analyze(a.family, a.record)
    write_family(result, rows)
    print(json.dumps(dict(family=a.family, selection=result['selection'], g1=result['g1']), indent=1))


if __name__ == '__main__':
    main()
