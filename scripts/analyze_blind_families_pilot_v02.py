"""Analysis of the learning-rate pilot of the station blind test (protocol/blind_families_design_v02.json, pilot).

Runs once on the verified copy of the pilot run (the copy named by the passed verification record of the pilot session). For each candidate family it checks every job record, computes the
per-unit scaled MAE of the median forecasts on the two pilot worlds, and applies the rule of the first pilot, unchanged
(scripts/analyze_tpami_lr_pilot_v01b.py: scaled_mae, the statistic tau_rel, admissibility, choose), with the reference
tau_ref of the first pilot read from its stored result. A family is eligible when its gate passed on the GPU, every one
of its pilot jobs ran (passed, or a training recorded as nonfinite), its repeat is identical, and the rule selects a
learning rate without a flag. The eligible candidates in the order of the design, at most four, are the families of the
blind test; with fewer than three no selection record is written.

Writes evidence/blind_families_v02/PILOT_RESULT_v02.json and, when at least three families are eligible,
protocol/blind_families_selection_v02.json. Only the pilot worlds (Wikipedia reserve pages) are scored; no station data.
Usage: python3 -I -B scripts/analyze_blind_families_pilot_v02.py --run RUN_DIR
Test mode (TPAMI_PILOT_TEST=1): reads a test-mode run and writes to --out DIR only; its output is not a result.
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, json, math, sys

sys.dont_write_bytecode = True

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_blind_families_v02 as RB
import run_tpami_lr_pilot_v01b as R
import analyze_tpami_lr_pilot_v01b as LA      # the rule of the first pilot: load_eval, scaled_mae, choose

RESULT = ROOT / 'evidence/blind_families_v02/PILOT_RESULT_v02.json'
VERIFICATION = 'evidence/blind_families_v02/sessions/pilot_verification.json'
MAX_FAMILIES, MIN_FAMILIES = 4, 3
FLAG_MEANINGS = {   # the flags of the rule of the first pilot (scripts/analyze_tpami_lr_pilot_v01b.py, choose), in words
    'no_admissible_learning_rate': 'at no learning rate are all trainings finite with the control loss within 1.10 of the base loss',
    'no_detectable_effect': ('no admissible learning rate has tau_rel < 0: a condition on the sign of the point estimate; the name is that of the first pilot, '
                             'and no significance test is made'),
    'inconclusive_reference': 'the reference effect of the first pilot is not negative'}
require = R.require


def now():
    return datetime.now(timezone.utc).isoformat()


def job_record(run, job, pins):
    """The record and predictions of one job; (None, None) when the job never started."""
    d = Path(run) / 'out/jobs' / job['id']
    if not (d / 'result.json').is_file():
        return None, None
    r = json.loads((d / 'result.json').read_text())
    require(r['job'] == job and r['session'] == RB.PILOT_SESSION, 'Job record differs from the job list: ' + job['id'])
    require(all(r.get(k) == v for k, v in pins.items()), 'Job record is not bound to the design and code of the pilot: ' + job['id'])
    require(r.get('test_mode', R.TEST_MODE) is R.TEST_MODE, 'Test-mode flag differs: ' + job['id'])
    pred = None
    if r['status'] == 'passed' and job['kind'] != 'gate':
        require(R.file_sha(d / 'predictions.npz') == r['predictions']['file_sha256'], 'Predictions changed: ' + job['id'])
        with np.load(d / 'predictions.npz', allow_pickle=False) as z:
            pred = z['median']
        require(R.array_hash(pred) == r['predictions']['median_array_hash'], 'Median hash differs: ' + job['id'])
    if r['status'] == 'nonfinite':
        require(job['kind'] == 'train' and not (d / 'predictions.npz').exists(), 'Inconsistent nonfinite record: ' + job['id'])
    return r, pred


def family_table(f, worlds, lrs, s, ev, statuses):
    """tau_rel and admissibility of each learning rate, pooled over the given worlds (the first pilot's build_table for one family)."""
    table = {}
    for lr in lrs:
        ids = [f'train_{f}_{w}_{p}_lr{lr:.0e}' for w in worlds for p in ('C', 'Z')]
        st = {k: statuses.get(k, 'missing') for k in ids}
        row = dict(training_status=st, finite_training=all(v == 'passed' for v in st.values()))
        if row['finite_training']:
            num = den = 0.0
            sc, sf = [], []
            for w in worlds:
                E = np.flatnonzero(ev[w][2]['Z'])
                z, c, fz = s[(f, w, f'Z@{lr:.0e}')][0], s[(f, w, f'C@{lr:.0e}')][0], s[(f, w, 'F')][0]
                num += math.fsum((z[E] - c[E]).tolist()); den += math.fsum(c[E].tolist())
                sc += c.tolist(); sf += fz.tolist()
            mean_c, mean_f = math.fsum(sc) / len(sc), math.fsum(sf) / len(sf)
            row.update(tau_rel=num / den, exposed_units=int(sum(ev[w][2]['Z'].sum() for w in worlds)),
                       mean_scaled_mae_C_pre=mean_c, mean_scaled_mae_F_pre=mean_f, harm_ratio_C_over_F=mean_c / mean_f,
                       admissible=bool(mean_c <= 1.10 * mean_f))
        else:
            row.update(tau_rel=None, admissible=False)
        table[f'{lr:.0e}'] = row
    return table


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--out', type=Path, help='test mode only: a folder for the result and the selection record')
    a = ap.parse_args(argv)
    d = RB.design()
    require((a.out is not None) == R.TEST_MODE, '--out is for the test mode, and required there')
    result_path = (a.out / 'PILOT_RESULT_v02.json') if R.TEST_MODE else RESULT
    selection_path = (a.out / RB.SELECTION.name) if R.TEST_MODE else RB.SELECTION
    require(not result_path.exists() and not selection_path.exists(), 'The pilot analysis runs once; its output exists')
    verification = None
    if not R.TEST_MODE:      # the frozen files, and the run must be the copy that the session verification extracted and passed
        RB.check_frozen_files()
        ver = ROOT / VERIFICATION
        require(ver.is_file(), 'The pilot session has no verification record: ' + VERIFICATION)
        v = json.loads(ver.read_text())
        require(v.get('status') == 'passed_session_export_verification' and v.get('session') == RB.PILOT_SESSION and v.get('run_id') == a.run.name
                and v.get('design_sha256') == RB.DESIGN_SHA and (ROOT / v['run_copy']).resolve() == a.run.resolve(),
                'The run is not the verified copy of the pilot session')
        verification = dict(path=VERIFICATION, sha256=R.file_sha(ver))
    p = d['pilot']
    src = ROOT / p['tau_ref_source']['path']
    require(R.file_sha(src) == p['tau_ref_source']['sha256'], 'The stored result of the first pilot changed')
    tau_ref = json.loads(src.read_text())['tau_ref']
    require(tau_ref == p['tau_ref'] and tau_ref < 0, 'tau_ref differs from the design')
    require(R.file_sha(R.PILOT / 'manifest.json') == p['worlds_manifest_sha256'], 'The pilot worlds changed')
    worlds, lrs = list(p['worlds']), sorted(p['learning_rates'])
    pins = dict(design_sha256=RB.DESIGN_SHA, design_file_sha256=R.file_sha(RB.DESIGN), runner_sha256=R.file_sha(ROOT / 'scripts/run_blind_families_v02.py'),
                execution_core_sha256=R.file_sha(ROOT / 'scripts/run_tpami_lr_pilot_v01b.py'),
                adapters_sha256=R.file_sha(ROOT / 'scripts/tpami_model_adapters_v01.py'), blind_adapters_sha256=R.file_sha(RB.ADAPTERS),
                pilot_worlds_manifest_sha256=p['worlds_manifest_sha256'])
    jobs = RB.pilot_jobs(d)
    recs, preds = {}, {}
    for j in jobs:
        recs[j['id']], preds[j['id']] = job_record(a.run, j, pins)
    statuses = {k: (r['status'] if r is not None else 'missing') for k, r in recs.items()}
    gpus = sorted({r['environment']['gpu'] for r in recs.values() if r is not None and r.get('environment')}, key=str)
    require(R.TEST_MODE or (len(gpus) == 1 and gpus[0] in d['gpus']), f'The pilot must run on one admitted GPU model; got {gpus}')
    ev = {w: LA.load_eval(w) for w in worlds}
    s, families = {}, {}
    for f in d['candidates']:
        mine = [j for j in jobs if j['family'] == f]
        gate = recs[f'gate_{f}']
        fam = dict(job_statuses={j['id']: statuses[j['id']] for j in mine},
                   gate=None if gate is None else dict(status=gate['status'], passed=bool(gate.get('gate_passed')),
                                                       equivalence=(gate.get('selftest') or {}).get('equivalence'),
                                                       bitwise_repeat=(gate.get('selftest') or {}).get('bitwise_repeat'),
                                                       extra=gate.get('gate_extra'), forecast_check=gate.get('forecast_check'),
                                                       packages=gate.get('family_packages'), torch=(gate.get('environment') or {}).get('packages', {}).get('torch')))
        gate_ok = gate is not None and gate['status'] == 'passed' and gate.get('gate_passed') is True
        all_ran = all(statuses[j['id']] == 'passed' or (statuses[j['id']] == 'nonfinite' and j['kind'] == 'train') for j in mine)
        reasons = []
        if not gate_ok:
            reasons.append('gate_failed_or_not_run')
        if not all_ran:
            reasons.append('jobs_not_all_run')
        if gate_ok and all(statuses[f'F_{f}_{w}'] == 'passed' for w in worlds):
            for w in worlds:
                s[(f, w, 'F')] = LA.scaled_mae(preds[f'F_{f}_{w}'], *ev[w][:2])
                for lr in lrs:
                    for pol in ('C', 'Z'):
                        k = f'train_{f}_{w}_{pol}_lr{lr:.0e}'
                        if statuses[k] == 'passed':
                            s[(f, w, f'{pol}@{lr:.0e}')] = LA.scaled_mae(preds[k], *ev[w][:2])
            fam['table'] = family_table(f, worlds, lrs, s, ev, statuses)
            fam['choice'] = LA.choose(fam['table'], lrs, tau_ref)
            fam['by_world'] = {}
            for w in worlds:
                tw = family_table(f, (w,), lrs, s, ev, statuses)
                fam['by_world'][w] = dict(tau_rel={k: v['tau_rel'] for k, v in tw.items()})
            if fam['choice']['flag'] is not None:
                reasons.append(fam['choice']['flag'])
            first = f'train_{f}_{worlds[0]}_Z_lr{lrs[0]:.0e}'
            r1, r2 = recs[first], recs['repeat_' + first[len('train_'):]]
            if r1 is not None and r2 is not None:
                rep = dict(status_original=r1['status'], status_repeat=r2['status'], status_identical=r1['status'] == r2['status'],
                           final_state_identical=r1.get('final_state_sha256') == r2.get('final_state_sha256'),
                           losses_identical=r1.get('losses') == r2.get('losses'))
                if r1['status'] == r2['status'] == 'passed':
                    rep['predictions_identical'] = r1['predictions']['median_array_hash'] == r2['predictions']['median_array_hash']
                rep['determinism_failure'] = not (rep['status_identical'] and rep['final_state_identical'] and rep['losses_identical']
                                                  and rep.get('predictions_identical', True))
                fam['repeat'] = rep
                if rep['determinism_failure']:
                    reasons.append('repeat_differs')
            timed = [recs[j['id']]['train_seconds'] for j in mine if recs[j['id']] is not None and 'train_seconds' in recs[j['id']]]
            fam['timing'] = dict(mean_train_seconds=float(np.mean(timed)) if timed else None,
                                 max_peak_cuda_allocated_bytes=max([recs[j['id']].get('peak_cuda_allocated_bytes') or 0 for j in mine if recs[j['id']] is not None]))
        fam.update(eligible=not reasons, not_eligible_because=reasons)
        families[f] = fam
    eligible = [f for f in d['candidates'] if families[f]['eligible']]
    selected = eligible[:MAX_FAMILIES]
    started = len(selected) >= MIN_FAMILIES
    out = dict(id='blind_families_pilot_result_v02', status=('test_mode_not_a_result' if R.TEST_MODE else 'pilot_analysis_complete'),
               created_utc=now(), design_sha256=RB.DESIGN_SHA, design_file_sha256=pins['design_file_sha256'],
               analysis_sha256=R.file_sha(Path(__file__)), rule_module_sha256=R.file_sha(ROOT / 'scripts/analyze_tpami_lr_pilot_v01b.py'),
               run=a.run.name, session_verification=verification, gpu=gpus, jobs=len(jobs), job_status_counts={v: list(statuses.values()).count(v) for v in sorted(set(statuses.values()))},
               tau_ref=tau_ref, learning_rates=lrs, families=families, eligible=eligible, selected=selected,
               blind_test_starts=started, flag_meanings=FLAG_MEANINGS, descriptive_only=True)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(out, indent=1, allow_nan=False) + '\n')
    if started:
        sel = dict(record_id='blind_families_selection_v02', status='selected', created_utc=now(), design_sha256=RB.DESIGN_SHA,
                   pilot_result=dict(path=str(result_path.relative_to(ROOT)) if result_path.is_relative_to(ROOT) else result_path.name,
                                     sha256=R.file_sha(result_path)),
                   selected=[dict(family=f, learning_rate=families[f]['choice']['learning_rate'],
                                  tau_rel=families[f]['table'][f"{families[f]['choice']['learning_rate']:.0e}"]['tau_rel']) for f in selected],
                   not_selected={f: (families[f]['not_eligible_because'] or ['eligible_beyond_the_fourth']) for f in d['candidates'] if f not in selected})
        selection_path.write_text(json.dumps(sel, indent=1, allow_nan=False) + '\n')
    print(json.dumps(dict(tau_ref=tau_ref, eligible=eligible, selected=selected, blind_test_starts=started,
                          choices={f: families[f].get('choice') for f in d['candidates']},
                          not_eligible={f: families[f]['not_eligible_because'] for f in d['candidates'] if not families[f]['eligible']}), indent=1))


if __name__ == '__main__':
    main()
