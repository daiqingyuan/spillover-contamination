"""Independent recomputation of the pilot with training of the language-model variants study (E9), written after the frozen
pilot analysis ran; not part of the frozen analysis and no input of any rule.

Plain numpy and the standard library from the exported evaluation files of the six verified sessions, the masks of the worlds
and the evaluation files of the verified runs of the calculation without training; the frozen scorer, the frozen analysis
script and the runner are not imported. It recomputes what the four rules read (primary loss) and compares it with the frozen
result.

  unit loss     mean of the token losses of the target part of a unit, recomputed from token_nll, token_offsets and
                target_start, and compared with the stored loss_target
  per world     tau and sigma_X (Z, Q), sigma_sib and sigma_far (Q): means within the four strata of 16 units, the strata
                weighted equally; policy against the control C of the same world and learning rate
  per cell      the three worlds as ratios of sums: lambda_X of Z; lambda_sib, lambda_far and (sigma_sib - sigma_far)/tau
                of Q; tau_rel; the mean control loss and the control ratio
  rules         1 the strong learning rate among the indices 1 to 4; 2 the support at index 0 and at the strong learning
                rate; 3 the cells that enter the confirmatory experiment; 4 the predicted lambda_X of the calculation
                without training (Z, displacement times 1) against the measured one in cell a at index 0
Reported beside it and descriptive: lambda_X of Z and the sibling contrast of Q by world, and the number of units with a lower
loss under Q than under the control.

Usage: python3 scripts/recompute_llm_variants_pilot_independent_v01.py
The record evidence/llm_variants_v01/pilot/analysis/independent_recomputation_v01.json is written once.
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, math

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / 'evidence/llm_variants_v01/pilot'
BEFORE = ROOT / 'evidence/llm_variants_v01/precheck'
WORLDS = ROOT / 'data/llm_variants_v01/precheck/worlds'
DESIGN = ROOT / 'protocol/llm_variants_pilot_design_v01.json'
RESULT = EV / 'analysis/RESULT.json'
OUT = EV / 'analysis/independent_recomputation_v01.json'
FAMILIES = ('qwen3_17b', 'eurollm_17b', 'granite4_1b')
CELLS = ('a', 'b')
INDEX = ('01', '02', '03')
RATES = 5
STRATUM = np.repeat(np.arange(4), 16)
TWIN = np.arange(64) ^ 1
TAU_REF, CONTROL_MAX, CANDIDATES = -0.30, 1.10, (1, 2, 3, 4)
LAMBDA_X_MIN, CONTRAST_MIN, FAMILIES_MIN = 0.20, 0.15, 2
RATIO_MIN, RATIO_MAX = 0.5, 2.0
TOLERANCE = 1e-9


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def jobs_of(folder, name):
    rec = json.loads((folder / 'sessions' / f'{name}_verification.json').read_text())
    if not (rec['status'] == 'passed' and rec['complete'] is True and rec['test_mode'] is False):
        raise SystemExit('No passed verification record: ' + name)
    return folder / 'run_copies' / rec['run_id'] / 'out' / 'jobs'


def unit_loss(job, name='evaluation.npz'):
    if json.loads((job / 'result.json').read_text())['status'] != 'passed':
        raise SystemExit('A job did not pass: ' + job.name)
    with np.load(job / name, allow_pickle=False) as z:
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
        out.update(sigma_sib=stratified(d, sib), sigma_far=stratified(d, far), lower=[int((d[g] < 0).sum()) for g in (exposed, sib, far)])
    return out


def total(rows, key):
    return math.fsum(r[key] for r in rows)


def strong_rate(rows):
    """Rule 1 on the rows of the indices 1 to 4 (lr_index, lr, tau_rel, control_ratio); every training of the pilot passed."""
    usable = [(abs(math.log(r['tau_rel'] / TAU_REF)), r['lr'], r['lr_index']) for r in rows if r['control_ratio'] <= CONTROL_MAX and r['tau_rel'] < 0]
    if usable:
        return min(usable)[2], None
    admissible = [(r['lr'], r['lr_index']) for r in rows if r['control_ratio'] <= CONTROL_MAX]
    return (max(admissible)[1], 'no_detectable_effect') if admissible else (None, 'no_admissible_learning_rate')


def main():
    if OUT.exists():
        raise SystemExit('The record exists: ' + str(OUT))
    design, result = json.loads(DESIGN.read_text()), json.loads(RESULT.read_text())
    masks = {}
    for cell in CELLS:
        for w in INDEX:
            with np.load(WORLDS / f'{cell}_{w}' / 'arrays.npz', allow_pickle=False) as z:
                masks[f'{cell}_{w}'] = {p: z['mask_' + p].astype(int) for p in ('Z', 'Q')}
                if z['mask_C'].any() or masks[f'{cell}_{w}']['Z'].sum() != 32 or masks[f'{cell}_{w}']['Q'].sum() != 16:
                    raise SystemExit('Unexpected masks: ' + cell + '_' + w)
    loss_gap, table, compared, worst = 0.0, {}, 0, 0.0
    for family in FAMILIES:
        table[family] = {}
        for cell in CELLS:
            jobs, rates, control_mean = jobs_of(EV, f'{family}_variants_pilot_{cell}'), [], []
            for i in range(RATES):
                z_rows, q_rows, num, den, control = [], [], 0.0, 0.0, []
                for w in INDEX:
                    world, loss = f'{cell}_{w}', {}
                    for p in ('C', 'Z', 'Q'):
                        loss[p], gap = unit_loss(jobs / f'train_{family}_{world}_{p}_lr{i}')
                        loss_gap = max(loss_gap, gap)
                    z_rows.append(record(loss['Z'], loss['C'], masks[world]['Z']))
                    q_rows.append(record(loss['Q'], loss['C'], masks[world]['Q']))
                    m = masks[world]['Z'] == 1
                    num, den = num + float((loss['Z'][m] - loss['C'][m]).sum()), den + float(loss['C'][m].sum())
                    control.append(loss['C'])
                control_mean.append(float(np.concatenate(control).mean()))
                row = dict(lr_index=i, lr=design['learning_rates'][family][i], tau_half=total(z_rows, 'tau') / 3, lambda_X_half=total(z_rows, 'sigma_X') / total(z_rows, 'tau'),
                           tau_Q=total(q_rows, 'tau') / 3, lambda_sib=total(q_rows, 'sigma_sib') / total(q_rows, 'tau'), lambda_far=total(q_rows, 'sigma_far') / total(q_rows, 'tau'),
                           sib_minus_far_over_tau=(total(q_rows, 'sigma_sib') - total(q_rows, 'sigma_far')) / total(q_rows, 'tau'),
                           tau_rel=num / den, mean_control_loss=control_mean[i], control_ratio=control_mean[i] / min(control_mean),
                           tau_negative_in_every_record=bool(all(r['tau'] < 0 for r in z_rows + q_rows)),
                           by_world=dict(lambda_X_half=[r['sigma_X'] / r['tau'] for r in z_rows], sib_minus_far_over_tau=[(r['sigma_sib'] - r['sigma_far']) / r['tau'] for r in q_rows]),
                           units_with_a_lower_loss_under_Q=dict(exposed_of_48=sum(r['lower'][0] for r in q_rows), siblings_of_48=sum(r['lower'][1] for r in q_rows),
                                                                far_of_96=sum(r['lower'][2] for r in q_rows)))
                row['supports'] = bool(row['tau_negative_in_every_record'] and abs(row['lambda_X_half']) >= LAMBDA_X_MIN and abs(row['sib_minus_far_over_tau']) >= CONTRAST_MIN)
                rates.append(row)
                theirs = result['families'][family]['cells'][cell]['rates'][i]
                p = theirs['loss']['primary']
                pairs = [(p['half']['tau'], row['tau_half']), (p['half']['lambda_X'], row['lambda_X_half']), (p['quarter']['tau'], row['tau_Q']), (p['quarter']['lambda_sib'], row['lambda_sib']),
                         (p['quarter']['lambda_far'], row['lambda_far']), (p['quarter']['sib_minus_far_over_tau'], row['sib_minus_far_over_tau']), (p['tau_rel'], row['tau_rel']),
                         (theirs['mean_control_loss'], row['mean_control_loss']), (theirs['control_ratio'], row['control_ratio'])]
                for a, b in pairs:
                    compared, worst = compared + 1, max(worst, abs(a - b) / max(1.0, abs(a)))
                if theirs['support']['supports'] != row['supports'] or theirs['complete'] is not True:
                    raise SystemExit(f'Rule 2 differs: {family} {cell} r{i}')
            index, flag = strong_rate([rates[i] for i in CANDIDATES])
            theirs = result['families'][family]['cells'][cell]
            if (theirs['strong_learning_rate']['selected_index'], theirs['strong_learning_rate']['flag']) != (index, flag):
                raise SystemExit(f'Rule 1 differs: {family} {cell}')
            table[family][cell] = dict(strong_index=index, strong_lr=None if index is None else rates[index]['lr'], flag=flag, supports_at_r0=rates[0]['supports'],
                                       supports_at_strong=bool(index is not None and rates[index]['supports']), rates=rates)
    decision = {}
    for cell in CELLS:
        r0, strong = [f for f in FAMILIES if table[f][cell]['supports_at_r0']], [f for f in FAMILIES if table[f][cell]['supports_at_strong']]
        decision[cell] = dict(families_supporting_at_r0=r0, families_supporting_at_strong=strong, enters_the_confirmatory_experiment=bool(len(r0) >= FAMILIES_MIN or len(strong) >= FAMILIES_MIN))
    prediction = {}
    for family in FAMILIES:
        jobs, rows = jobs_of(BEFORE, f'{family}_precheck'), []
        for w in INDEX:
            C, gap_c = unit_loss(jobs / f'emu_{family}_a_{w}_C')
            Z, gap_z = unit_loss(jobs / f'emu_{family}_a_{w}_Z')
            loss_gap = max(loss_gap, gap_c, gap_z)
            rows.append(record(Z, C, masks[f'a_{w}']['Z']))
        predicted, measured = total(rows, 'sigma_X') / total(rows, 'tau'), table[family]['a']['rates'][0]['lambda_X_half']
        prediction[family] = dict(predicted=predicted, measured=measured, predicted_over_measured=predicted / measured)
        a = result['predictions']['lambda_X_predicted_over_measured'][family]
        compared, worst = compared + 1, max(worst, abs(a - predicted / measured) / max(1.0, abs(a)))
    within = [f for f in FAMILIES if RATIO_MIN <= prediction[f]['predicted_over_measured'] <= RATIO_MAX]
    registered = bool(len(within) >= FAMILIES_MIN)
    same = bool(all(result['decision'][c][k] == decision[c][k] for c in CELLS for k in decision[c]) and result['predictions']['families_within_the_range'] == within
                and result['predictions']['predictions_are_registered'] == registered)
    if worst > TOLERANCE or loss_gap > TOLERANCE or not same:
        raise SystemExit(f'The recomputation differs from the result: {worst} {loss_gap} {same}')
    out = dict(record_id='llm_variants_pilot_independent_recomputation_v01', created_utc=datetime.now(timezone.utc).isoformat(),
               role='independent recomputation of an exploratory pilot; written after the frozen analysis; not part of it; no input of any rule',
               script_sha256=sha(__file__), result_sha256=sha(RESULT), design_sha256=sha(DESIGN),
               verification_records_sha256={f'{f}_variants_pilot_{c}': sha(EV / 'sessions' / f'{f}_variants_pilot_{c}_verification.json') for f in FAMILIES for c in CELLS},
               values_compared=compared, tolerance=TOLERANCE, max_relative_difference=worst, max_abs_difference_of_a_unit_loss_from_its_token_losses=loss_gap,
               rules_reproduced=same, decision=decision, predictions=dict(lambda_X=prediction, families_within_the_range=within, predictions_are_registered=registered), values=table)
    OUT.write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps({k: out[k] for k in ('values_compared', 'max_relative_difference', 'max_abs_difference_of_a_unit_loss_from_its_token_losses', 'rules_reproduced', 'decision', 'predictions')}, indent=1))
    for f in FAMILIES:
        for c in CELLS:
            t = table[f][c]
            print(f, c, 'strong index', t['strong_index'], [(r['lr_index'], [round(x, 2) for x in r['by_world']['lambda_X_half']], [round(x, 2) for x in r['by_world']['sib_minus_far_over_tau']],
                                                           r['units_with_a_lower_loss_under_Q']) for r in t['rates'] if r['lr_index'] in (0, t['strong_index'])])


if __name__ == '__main__':
    main()
