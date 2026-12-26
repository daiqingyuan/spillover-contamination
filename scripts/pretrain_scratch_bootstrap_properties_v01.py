"""Operating characteristics of the percentile bootstrap over eight worlds as the readings use it (simulation; no data of the study).

World-level quantities are drawn from stated distributions and passed through the bootstrap rows of the readings
(pretrain_scratch_v01.bootstrap_rows: 10,000 draws, key (20261118, 7)). Reported: how often the 95% interval lies entirely below
or above 0 when the mean is 0, the coverage of the interval, the rate of the double condition of R1 without any effect, and how
often every bootstrap draw of the pooled tau is below 0 when one of the eight worlds has the opposite sign.
Usage: python3 scripts/pretrain_scratch_bootstrap_properties_v01.py     (writes evidence/pretrain_scratch_v01/BOOTSTRAP_PROPERTIES_v01.json)
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pretrain_scratch_v01 as S

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'evidence/pretrain_scratch_v01/BOOTSTRAP_PROPERTIES_v01.json'
N, DATASETS, SEED = 8, 20000, [20261121, 77]


def intervals(x, rows):
    """Percentile 95% intervals of the mean for data sets x [k, 8], with the rows of the readings."""
    means = x[:, rows].mean(axis=2)                                   # [k, draws]
    return np.quantile(means, [0.025, 0.975], axis=1)


def main():
    rows = S.bootstrap_rows(N)
    rng = np.random.default_rng(np.random.SeedSequence(SEED))
    out = dict(note='simulation of the percentile bootstrap over eight worlds; world-level values are simulated, not data of the study',
               worlds=N, data_sets=DATASETS, bootstrap=dict(draws=int(len(rows)), key=list(S.BOOTSTRAP_KEY)), seed=SEED, distributions={})
    lognormal = lambda size: -(rng.lognormal(0.0, 1.0, size) - np.exp(0.5))                  # skewed to the negative side, mean 0
    for name, draw in (('normal', lambda size: rng.normal(0.0, 1.0, size)), ('t3', lambda size: rng.standard_t(3, size)), ('negative_lognormal', lognormal)):
        chunks = [intervals(draw((1000, N)), rows) for _ in range(DATASETS // 1000)]
        lo, hi = np.concatenate([c[0] for c in chunks]), np.concatenate([c[1] for c in chunks])
        out['distributions'][name] = dict(interval_entirely_below_0=float((hi < 0).mean()), interval_entirely_above_0=float((lo > 0).mean()),
                                          coverage_of_0=float(((lo <= 0) & (hi >= 0)).mean()))
    both = 0
    for _ in range(DATASETS // 1000):                                # R1 without any effect: tau = q - c and tau - tau_P = q - p, independent normal noise
        c, q, p = (rng.normal(0.0, 1.0, (1000, N)) for _ in range(3))
        both += int(((intervals(q - c, rows)[1] < 0) & (intervals(q - p, rows)[1] < 0)).sum())
    out['R1_double_condition_without_effect'] = both / DATASETS
    one_opposite = np.abs(rng.normal(1.0, 0.5, (DATASETS, N)))       # seven worlds negative, one positive, magnitudes |N(1, 0.5)|
    one_opposite[:, 1:] *= -1
    every = np.concatenate([(one_opposite[i:i + 1000][:, rows].mean(axis=2) < 0).all(axis=1) for i in range(0, DATASETS, 1000)])
    out['every_draw_below_0_with_seven_negative_worlds_and_one_positive'] = float(every.mean())
    out['smallest_two_sided_p_of_the_sign_flip_test'] = 2 / 2 ** N
    out['script_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    OUT.write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
