"""Analysis of the calculation without training of the language-model variants study (E9;
protocol/llm_variants_precheck_design_v01.json). Draft; frozen with that design. Exploratory: no interval, no reading of the
paper; it decides whether a formal experiment is designed for a cell.

Inputs: the verified runs of the three sessions <family>_precheck, found through their verification records
(scripts/verify_llm_variants_precheck_session_v01.py). Per family, cell (a, b, c, d) and displacement scale (1: the
learning rate of the family; 10: ten times the displacement), from the emulated models, the control of the same world and
the released weights F:

  per world and policy (Z, Z_complement, Q)   the record of the frozen scorer (scripts/score_tpami_wiki_v01.py, record;
                                              primary loss = mean negative log-likelihood of the target tokens)
  half saturation   Z and Z_complement of the three worlds pooled as ratios of sums: lambda_X = sum sigma_X / sum tau,
                    Ghat/tau, DE/tau, and the mean tau
  quarter saturation   Q of the three worlds: lambda_sib, lambda_far, (sigma_sib - sigma_far)/tau, lambda_X, mean tau

Rule of the design, read at scale 1. A family supports a cell when (1) tau < 0 in every record of the cell (three worlds,
policies Z, Z_complement and Q), (2) |lambda_X| at half saturation is at least 0.20 and (3) |(sigma_sib - sigma_far)/tau|
at Q is at least 0.15. A cell is worth a formal experiment when at least two of the three families support it. A family whose jobs of a cell
do not all have finite losses does not support the cell (reported as not evaluated).

Usage: python3 scripts/analyze_llm_variants_precheck_v01.py --out FILE
FILE is written once. In the CPU test mode of the runner (tests and the rehearsal of this chain; not evidence) the run
folders are given instead: --run FAMILY=DIR for every family (DIR holding jobs/<job>/result.json) and --worlds DIR.
"""
from pathlib import Path
import argparse, json, math, sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_llm_variants_precheck_v01 as X
import score_tpami_wiki_v01 as S
import verify_llm_variants_precheck_session_v01 as Y

R = X.R
PRIMARY = 'loss_target'
HALF, QUARTER = ('Z', 'Z_complement'), 'Q'
SCALES = {1: 'evaluation.npz', X.SCALE: X.SCALED_FILE}
QUANTITIES = ('tau', 'sigma_X', 'sigma_sib', 'sigma_far', 'DE', 'Ghat', 'bG')
LAMBDA_X_MIN, CONTRAST_MIN, FAMILIES_MIN = 0.20, 0.15, 2
require = R.require


def unit_losses(run, job_id, key, name):
    """The 64 unit losses of one evaluation file of a job, checked against the hash of its record; None when the job ended
    non-finite or the losses of the file are not finite."""
    rec = R.read_result(run, job_id)
    require(rec is not None and rec['status'] in ('passed', 'nonfinite'), 'Job missing or not finished: ' + job_id)
    if rec['status'] == 'nonfinite' or not rec[key]['finite']:
        return None
    path = Path(run) / 'jobs' / job_id / name
    require(R.file_sha(path) == rec[key]['sha256'], 'Evaluation file differs from its record: ' + job_id)
    with np.load(path, allow_pickle=False) as z:
        return z[PRIMARY].astype(np.float64)


def world_records(run, family, world, masks, w):
    """Per scale: {policy: record} of one world, or None when a job that the scale needs has no finite losses."""
    three = lambda v: np.stack([v, v, v])
    F = unit_losses(run, f'f_eval_{family}_{world}', 'evaluation', 'evaluation.npz')
    require(F is not None, 'The released weights have no finite losses: ' + world)
    out = {}
    for scale, name in SCALES.items():
        key = 'evaluation' if scale == 1 else 'evaluation_scaled'
        losses = {pol: unit_losses(run, f'emu_{family}_{world}_{pol}', key, name) for pol in ('C',) + HALF + (QUARTER,)}
        if any(v is None for v in losses.values()):
            out[scale] = None
            continue
        out[scale] = {}
        for pol in HALF + (QUARTER,):
            rec = S.record({'F': three(F), 'C': three(losses['C']), pol: three(losses[pol])}, pol, 'C', np.asarray(masks[pol], dtype=np.int64), w, 'overall')
            out[scale][pol] = dict({q: rec[q] for q in QUANTITIES}, max_identity_residual=rec['max_identity_residual'])
    return out, float(F.mean())


def ratio(rows, numer, denom='tau'):
    d = math.fsum(r[denom] for r in rows)
    return None if d == 0 else math.fsum(r[numer] for r in rows) / d


def pooled(records, scale):
    """records: {world: {scale: {policy: record} or None}} of one cell. None when a world has no records at the scale."""
    if any(records[w][scale] is None for w in records):
        return None
    half = [records[w][scale][p] for w in records for p in HALF]
    quarter = [records[w][scale][QUARTER] for w in records]
    for r in quarter:
        r['sib_minus_far'] = r['sigma_sib'] - r['sigma_far']
    return dict(half=dict(tau=math.fsum(r['tau'] for r in half) / len(half), lambda_X=ratio(half, 'sigma_X'), recovery_G=ratio(half, 'Ghat'),
                          direct_share=ratio(half, 'DE'), bG_over_tau=ratio(half, 'bG')),
                quarter=dict(tau=math.fsum(r['tau'] for r in quarter) / len(quarter), lambda_X=ratio(quarter, 'sigma_X'), lambda_sib=ratio(quarter, 'sigma_sib'),
                             lambda_far=ratio(quarter, 'sigma_far'), sib_minus_far_over_tau=ratio(quarter, 'sib_minus_far')),
                tau_negative_in_every_record=bool(all(r['tau'] < 0 for r in half + quarter)),
                tau_by_world={w: {p: records[w][scale][p]['tau'] for p in HALF + (QUARTER,)} for w in records})


def supports(p):
    """The three conditions of the rule for one family and cell; a cell without finite losses in every job does not support."""
    if p is None:
        return dict(not_evaluated='a job of the cell has no finite losses', supports=False)
    lam, contrast = p['half']['lambda_X'], p['quarter']['sib_minus_far_over_tau']
    checks = dict(tau_negative_in_every_record=p['tau_negative_in_every_record'],
                  lambda_X_half_large=bool(lam is not None and abs(lam) >= LAMBDA_X_MIN),
                  sibling_contrast_large=bool(contrast is not None and abs(contrast) >= CONTRAST_MIN))
    return dict(checks, supports=bool(all(checks.values())))


def analyze(runs=None, worlds_dir=None):
    d = X.design()
    man = X.open_worlds(d, worlds_dir)
    require(runs is None or R.TEST_MODE, 'Run folders are given in the test mode only; otherwise the verified runs are read')
    verified = None
    if runs is None:
        runs = Y.verified_runs(d)
        verified = {f: R.file_sha(Y.record_path(f + X.SUFFIX)) for f in runs}
    rule = d['decision_rule']
    require(rule['lambda_X_half_min_abs'] == LAMBDA_X_MIN and rule['sibling_contrast_min_abs'] == CONTRAST_MIN and rule['families_min'] == FAMILIES_MIN
            and tuple(d['policies']) == ('C',) + HALF + (QUARTER,), 'The rule of this script differs from the design')
    require(set(runs) == set(d['families']), 'One run folder per family is required')
    cells = {c: [k for k in man['world_keys'] if k.startswith(c + '_')] for c in d['cells']}
    families, residual = {}, 0.0
    for family, run in runs.items():
        out = {}
        for cell, keys in cells.items():
            records, base = {}, {}
            for world in keys:
                meta, arrays = R.load_world(world)
                masks = S.validate_masks({p: arrays[f'mask_{p}'].astype(np.int8) for p in d['policies']}, meta['local_index'])
                records[world], base[world] = world_records(run, family, world, masks, meta['local_index'])
                residual = max([residual] + [r['max_identity_residual'] for by_policy in records[world].values() if by_policy is not None for r in by_policy.values()])
            by_scale = {str(scale): pooled(records, scale) for scale in SCALES}
            out[cell] = dict(worlds=keys, mean_loss_released_weights=base, scales=by_scale, rule=supports(by_scale['1']))
        ten = R.read_result(run, f'emu10_{family}_{man["world_keys"][0]}_Z')
        require(ten is not None and ten['status'] in ('passed', 'nonfinite'), 'The comparison job at ten times the learning rate is missing: ' + family)
        nonfinite = [j['id'] for j in X.job_list(family + X.SUFFIX, d, man) if (R.read_result(run, j['id']) or {}).get('status') == 'nonfinite']
        families[family] = dict(learning_rate=d['families'][family]['learning_rate'], cells=out, scaled_comparison=ten.get('scaled_comparison'), nonfinite_jobs=nonfinite)
    decision = {}
    for cell in cells:
        yes = [f for f in families if families[f]['cells'][cell]['rule']['supports']]
        decision[cell] = dict(families_supporting=yes, worth_a_formal_experiment=bool(len(yes) >= FAMILIES_MIN))
    return dict(result_id='llm_variants_precheck_result_v01', created_utc=R.now(), role='exploratory calculation without training; no interval; not evidence',
                design_sha256=R.file_sha(X.DESIGN), design_frozen=X.DESIGN_SHA is not None, worlds_manifest_sha256=R.file_sha(R.STATE['worlds_dir'] / 'manifest.json'),
                test_mode=R.TEST_MODE, verification_records_sha256=verified, verifier_sha256=R.file_sha(Y.__file__),
                analysis_sha256=R.file_sha(__file__), scorer_sha256=R.file_sha(S.__file__), primary_loss=PRIMARY,
                rule=dict(read_at_scale=1, lambda_X_half_min_abs=LAMBDA_X_MIN, sibling_contrast_min_abs=CONTRAST_MIN, families_min=FAMILIES_MIN),
                decision=decision, any_cell_worth_a_formal_experiment=bool(any(v['worth_a_formal_experiment'] for v in decision.values())),
                max_identity_residual=residual, families=families)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', action='append', help='FAMILY=DIR (test mode only)')
    ap.add_argument('--worlds')
    ap.add_argument('--out', required=True, type=Path)
    a = ap.parse_args(argv)
    require(not a.out.exists(), 'Output exists: ' + str(a.out))
    runs = None if a.run is None else {f: Path(p) for f, p in (x.split('=', 1) for x in a.run)}
    result = analyze(runs, a.worlds)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1) + '\n')
    print(json.dumps(dict(decision=result['decision'], lambda_X_half={f: {c: (v['scales']['1'] or dict(half=dict(lambda_X=None)))['half']['lambda_X'] for c, v in fam['cells'].items()}
                                                                      for f, fam in result['families'].items()}), indent=1))


if __name__ == '__main__':
    main()
