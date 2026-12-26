"""Exploratory: the between-group comparison at policy Q in the verified pilot sessions of the language-model module.

Not part of the frozen pilot analysis and not a criterion of anything. It was computed after G1 was decided, to gauge the
precision that the reading rule on Ghat / tau can have in the formal run. Per world the frozen scorer gives tau, sigma_X,
Ghat and bG (the same contrast under the control); pooled as ratios of means over the 8 pilot worlds with a world
bootstrap (10,000 draws, numpy default_rng(20261112); this seed is not the seed of any registered analysis).
Usage: python3 scripts/explore_llm_module_pilot_recovery_v01.py   (writes evidence/llm_module_v01/pilot/exploratory/recovery_at_Q_v01.json once)
"""
import json

import numpy as np

import analyze_llm_module_pilot_v01 as A

R, S = A.R, A.S
OUT = R.ROOT / 'evidence/llm_module_v01/pilot/exploratory/recovery_at_Q_v01.json'


def main():
    R.require(not OUT.exists(), 'The output exists')
    d = R.design()
    man = R.open_worlds(d)
    pilot = R.ROOT / 'evidence/llm_module_v01/pilot'
    idx = np.random.default_rng(20261112).integers(0, len(man['world_keys']), size=(10000, len(man['world_keys'])))
    families = {}
    for family in d['families']:
        rec = json.loads((pilot / f'sessions/{family}_pilot_verification.json').read_text())
        folder = pilot / 'run_copies' / rec['run_id']
        rows = []
        for w, world in enumerate(man['world_keys']):
            arrays = R.load_world(world)[1]
            q, c, f = (A.read_losses(folder, job)['loss_target'] for job in (f'train_{family}_{world}_Q_sel', f'train_{family}_{world}_C_sel', f'f_eval_{family}_{world}'))
            three = lambda v: np.stack([v, v, v])
            r = S.record({'Q': three(q), 'C': three(c), 'F': three(f)}, 'Q', 'C', np.asarray(arrays['mask_Q'], dtype=np.int64), w, 'overall')
            rows.append(dict(world=world, tau=r['tau'], sigma_X=r['sigma_X'], Ghat=r['Ghat'], bG=r['bG'], sd_units_control_minus_released=float(np.std(c - f))))
        tau = np.array([r['tau'] for r in rows])

        def ratio(key):
            num = np.array([r[key] for r in rows])
            draws = num[idx].mean(1) / tau[idx].mean(1)
            return dict(point=float(num.mean() / tau.mean()), interval=[float(v) for v in np.quantile(draws, [0.025, 0.975])])
        families[family] = dict(run_id=rec['run_id'], learning_rate=rec['selection']['selected_lr'], Ghat_over_tau=ratio('Ghat'), sigma_X_over_tau=ratio('sigma_X'),
                                bG_over_tau=ratio('bG'), per_world_bG_over_tau=[r['bG'] / r['tau'] for r in rows], worlds=rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    R.write_json(OUT, dict(result_id='llm_module_pilot_recovery_at_Q_exploratory_v01', status='exploratory; not a criterion', policy='Q', control='C', loss='loss_target',
                           script_sha256=R.file_sha(__file__), created_utc=R.now(), families=families))
    print(json.dumps({f: {k: v[k] for k in ('Ghat_over_tau', 'sigma_X_over_tau', 'bG_over_tau')} for f, v in families.items()}, indent=1))


if __name__ == '__main__':
    main()
