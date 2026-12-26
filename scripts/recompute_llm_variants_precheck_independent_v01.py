"""Independent recomputation of the calculation without training of the language-model variants study (E9).

Plain numpy from the exported evaluation files and the masks of the worlds; the frozen scorer and the frozen analysis script
are not imported. Not part of the frozen analysis; it checks its numbers and adds the values by world.

  unit loss     mean of the token losses of the target part of a unit, recomputed from token_nll, token_offsets and
                target_start, and compared with the stored loss_target
  per world     tau, sigma_X (Z, Z_complement, Q), sigma_sib and sigma_far (Q): means within the four strata of 16 units,
                the strata weighted equally; exposed units against the same units under the control C of the world
  per cell      half saturation: Z and Z_complement of the three worlds as ratios of sums; Q of the three worlds
  rule          tau < 0 in the nine records, |lambda_X| >= 0.20 at half saturation, |(sigma_sib - sigma_far)/tau| >= 0.15
                at Q; evaluated at the displacement of the design (the reading of the design) and at ten times the
                displacement (reported only)

Usage: python3 scripts/recompute_llm_variants_precheck_independent_v01.py
The record evidence/llm_variants_v01/precheck/independent_recomputation_v01.json is written once.
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, math

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / 'evidence/llm_variants_v01/precheck'
WORLDS = ROOT / 'data/llm_variants_v01/precheck/worlds'
RESULT = EV / 'analysis/RESULT.json'
OUT = EV / 'independent_recomputation_v01.json'
FAMILIES = ('qwen3_17b', 'eurollm_17b', 'granite4_1b')
CELLS = ('a', 'b', 'c', 'd')
INDEX = ('01', '02', '03')
POLICIES = ('Z', 'Z_complement', 'Q')
FILES = {1: 'evaluation.npz', 10: 'evaluation_x10.npz'}
STRATUM = np.repeat(np.arange(4), 16)
TWIN = np.arange(64) ^ 1
LAMBDA_X_MIN, CONTRAST_MIN, FAMILIES_MIN = 0.20, 0.15, 2
TOLERANCE = 1e-9


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_jobs(family):
    rec = json.loads((EV / 'sessions' / f'{family}_precheck_verification.json').read_text())
    if not (rec['status'] == 'passed' and rec['complete'] is True and rec['test_mode'] is False):
        raise SystemExit('No passed verification record: ' + family)
    return EV / 'run_copies' / rec['run_id'] / 'out' / 'jobs'


def unit_loss(path):
    """64 unit losses from the token losses: token_nll holds the predicted tokens 1 .. n-1 of every fragment, the target
    part starts at token target_start of the fragment."""
    with np.load(path, allow_pickle=False) as z:
        nll, off, start, stored = z['token_nll'].astype(np.float64), z['token_offsets'], z['target_start'], z['loss_target']
    out = np.array([nll[off[u]:off[u + 1]][start[u] - 1:].mean() for u in range(64)])
    return out, float(np.max(np.abs(out - stored)))


def stratified(values, select):
    return float(np.mean([values[(STRATUM == k) & select].mean() for k in range(4)]))


def record(Y, C, mask):
    d = Y - C
    exposed, unexposed = mask == 1, mask == 0
    sib, far = unexposed & (mask[TWIN] == 1), unexposed & (mask[TWIN] == 0)
    out = dict(tau=stratified(d, exposed), sigma_X=stratified(d, unexposed))
    if far.any():
        out.update(sigma_sib=stratified(d, sib), sigma_far=stratified(d, far))
    return out


def cell_values(rows):
    half = [r[p] for r in rows for p in ('Z', 'Z_complement')]
    q = [r['Q'] for r in rows]
    total = lambda rs, k: math.fsum(r[k] for r in rs)
    every = [r[p]['tau'] for r in rows for p in POLICIES]
    out = dict(tau_half=total(half, 'tau') / len(half), lambda_X_half=total(half, 'sigma_X') / total(half, 'tau'),
               tau_Q=total(q, 'tau') / len(q), lambda_X_Q=total(q, 'sigma_X') / total(q, 'tau'),
               lambda_sib=total(q, 'sigma_sib') / total(q, 'tau'), lambda_far=total(q, 'sigma_far') / total(q, 'tau'),
               sib_minus_far_over_tau=(total(q, 'sigma_sib') - total(q, 'sigma_far')) / total(q, 'tau'),
               records_with_negative_tau=int(sum(t < 0 for t in every)), records=len(every),
               by_world=[dict(tau={p: r[p]['tau'] for p in POLICIES},
                              lambda_X_half=(r['Z']['sigma_X'] + r['Z_complement']['sigma_X']) / (r['Z']['tau'] + r['Z_complement']['tau']),
                              sib_minus_far_over_tau=(r['Q']['sigma_sib'] - r['Q']['sigma_far']) / r['Q']['tau']) for r in rows])
    out['conditions'] = dict(tau_negative_in_every_record=bool(all(t < 0 for t in every)),
                             lambda_X_half_large=bool(abs(out['lambda_X_half']) >= LAMBDA_X_MIN),
                             sibling_contrast_large=bool(abs(out['sib_minus_far_over_tau']) >= CONTRAST_MIN))
    out['supports'] = bool(all(out['conditions'].values()))
    return out


def main():
    if OUT.exists():
        raise SystemExit('The record exists: ' + str(OUT))
    result = json.loads(RESULT.read_text())
    loss_gap, table = 0.0, {}
    for family in FAMILIES:
        jobs = run_jobs(family)
        table[family] = {}
        for cell in CELLS:
            rows = {scale: [] for scale in FILES}
            for w in INDEX:
                world = f'{cell}_{w}'
                with np.load(WORLDS / world / 'arrays.npz', allow_pickle=False) as z:
                    masks = {p: z['mask_' + p].astype(int) for p in POLICIES}
                    if z['mask_C'].any() or not np.array_equal(masks['Z'] + masks['Z_complement'], np.ones(64, dtype=int)):
                        raise SystemExit('Unexpected masks: ' + world)
                for scale, name in FILES.items():
                    C, gap = unit_loss(jobs / f'emu_{family}_{world}_C' / name)
                    loss_gap, row = max(loss_gap, gap), {}
                    for p in POLICIES:
                        Y, gap = unit_loss(jobs / f'emu_{family}_{world}_{p}' / name)
                        loss_gap, row[p] = max(loss_gap, gap), record(Y, C, masks[p])
                    rows[scale].append(row)
            table[family][cell] = {str(scale): cell_values(rows[scale]) for scale in FILES}
    decision = {scale: {c: [f for f in FAMILIES if table[f][c][scale]['supports']] for c in CELLS} for scale in ('1', '10')}
    compared, worst = 0, 0.0
    for family in FAMILIES:
        for cell in CELLS:
            for scale in ('1', '10'):
                theirs, mine = result['families'][family]['cells'][cell]['scales'][scale], table[family][cell][scale]
                pairs = [(theirs['half']['tau'], mine['tau_half']), (theirs['half']['lambda_X'], mine['lambda_X_half']),
                         (theirs['quarter']['tau'], mine['tau_Q']), (theirs['quarter']['lambda_X'], mine['lambda_X_Q']),
                         (theirs['quarter']['lambda_sib'], mine['lambda_sib']), (theirs['quarter']['lambda_far'], mine['lambda_far']),
                         (theirs['quarter']['sib_minus_far_over_tau'], mine['sib_minus_far_over_tau'])]
                for i, w in enumerate(INDEX):
                    pairs += [(theirs['tau_by_world'][f'{cell}_{w}'][p], mine['by_world'][i]['tau'][p]) for p in POLICIES]
                for a, b in pairs:
                    compared, worst = compared + 1, max(worst, abs(a - b) / max(1.0, abs(a)))
                if theirs['tau_negative_in_every_record'] != mine['conditions']['tau_negative_in_every_record']:
                    raise SystemExit(f'Sign condition differs: {family} {cell} {scale}')
            if result['families'][family]['cells'][cell]['rule']['supports'] != table[family][cell]['1']['supports']:
                raise SystemExit(f'Rule differs: {family} {cell}')
    same_decision = all(result['decision'][c]['families_supporting'] == decision['1'][c] for c in CELLS)
    if worst > TOLERANCE or loss_gap > TOLERANCE or not same_decision:
        raise SystemExit(f'The recomputation differs from the result: {worst} {loss_gap} {same_decision}')
    out = dict(record_id='llm_variants_precheck_independent_recomputation_v01', created_utc=datetime.now(timezone.utc).isoformat(),
               role='independent recomputation of an exploratory calculation; not part of the frozen analysis; not evidence',
               script_sha256=sha(__file__), result_sha256=sha(RESULT),
               verification_records_sha256={f: sha(EV / 'sessions' / f'{f}_precheck_verification.json') for f in FAMILIES},
               values_compared=compared, tolerance=TOLERANCE, max_relative_difference=worst,
               max_abs_difference_of_a_unit_loss_from_its_token_losses=loss_gap, decision_reproduced=same_decision,
               rule=dict(lambda_X_half_min_abs=LAMBDA_X_MIN, sibling_contrast_min_abs=CONTRAST_MIN, families_min=FAMILIES_MIN),
               families_supporting=dict(displacement_of_the_design=decision['1'], ten_times_the_displacement_reported_only=decision['10']),
               cells_worth_a_formal_experiment=[c for c in CELLS if len(decision['1'][c]) >= FAMILIES_MIN],
               values=table)
    OUT.write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps({k: out[k] for k in ('values_compared', 'max_relative_difference', 'max_abs_difference_of_a_unit_loss_from_its_token_losses',
                                          'decision_reproduced', 'families_supporting', 'cells_worth_a_formal_experiment')}, indent=1))


if __name__ == '__main__':
    main()
