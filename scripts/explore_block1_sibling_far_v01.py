"""EXPLORATORY (not preregistered): split Block-1 cross-series spillover into sibling and far components.

sigma_sib: unexposed units whose sibling is exposed; sigma_far: unexposed units whose sibling is also unexposed.
Same unit loss as the frozen Block-1 analysis (scaled MAE of the native median at pre, unit scale before averaging),
stratum means with equal stratum weights, contrasts against policy C of the same world; worlds pooled as ratio of means.
Reads only frozen Block-1 inputs and the verified run copies. Writes evidence/BLOCK1_SIBLING_FAR_EXPLORATORY_v01.json.
"""
from pathlib import Path
import glob, hashlib, json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'evidence/BLOCK1_SIBLING_FAR_EXPLORATORY_v01.json'


def main():
    pred = {}
    for p in glob.glob(str(ROOT / 'evidence/real_exposure_v01_run_copies/*/scientific/world_*/evaluation/*/predictions.npz')):
        parts = Path(p).parts
        pred[(parts[-4], parts[-2])] = p
    rows = []
    for w in range(1, 9):
        wk = f'world_{w:02d}'; d = ROOT / 'data/controlled/real_exposure_v01' / wk
        with np.load(d / 'evaluation.npz') as ev:
            T = ev['pre_target'].astype(np.float64); scale = ev['scale_lag7_fixed_pre_context'].astype(np.float64)
        with np.load(d / 'assignments.npz') as a:
            asg = {k: a[k].astype(int) for k in a.files}
        strata = np.array([u['stratum'] for u in json.loads((d / 'world_metadata.json').read_text())['units']])
        s = {}
        for pol in ('C', 'Z', 'Z_complement', 'R', 'L'):
            with np.load(pred[(wk, pol)]) as z:
                s[pol] = np.abs(z['median'][0].astype(np.float64) - T).mean(axis=1) / scale
        twin = np.arange(64) ^ 1
        for pol in ('Z', 'Z_complement', 'R', 'L'):
            z = asg[pol]; diff = s[pol] - s['C']

            def smean(mask):
                parts = [diff[(strata == k) & mask] for k in range(4)]
                return float(np.mean([p.mean() for p in parts])) if all(len(p) for p in parts) else None
            rows.append(dict(world=wk, policy=pol, tau=smean(z == 1), sigma_sib=smean((z == 0) & (z[twin] == 1)),
                             sigma_far=smean((z == 0) & (z[twin] == 0)),
                             sibling_share_of_unexposed=float(((z == 0) & (z[twin] == 1)).sum() / (z == 0).sum())))
    summary = {}
    for pol in ('Z', 'Z_complement', 'R', 'L'):
        r = [x for x in rows if x['policy'] == pol]
        tau = float(np.mean([x['tau'] for x in r]))
        sib = [x['sigma_sib'] for x in r if x['sigma_sib'] is not None]
        far = [x['sigma_far'] for x in r if x['sigma_far'] is not None]
        summary[pol] = dict(tau_mean=tau, sigma_sib_mean=float(np.mean(sib)) if sib else None,
                            lambda_sib=float(np.mean(sib) / tau) if sib else None,
                            sigma_far_mean=float(np.mean(far)) if far else None,
                            lambda_far=float(np.mean(far) / tau) if far else None,
                            sibling_share_of_unexposed=r[0]['sibling_share_of_unexposed'], worlds=len(r))
    out = dict(status='exploratory_not_preregistered', script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               metric='scaled MAE at pre, equal stratum weights, ratio of means over 8 worlds',
               note='Post hoc split suggested by the TPAMI domain-design review; used to motivate the preregistered sigma_sib/sigma_far estimands of the expansion, not as confirmatory evidence.',
               summary=summary, rows=rows)
    OUT.write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
