"""Independent recomputation of the results of the same-date control in every station world (USGS daily discharge, GHCN-Daily
TMAX; registration bmzn6). Not frozen and not part of the registered analysis; written after the results were known, as a
check of the arithmetic.

The world files (evaluation arrays, exposure masks, metadata), the same-date inputs (masks, replaced slots), the station
coordinates and the exported forecasts are read directly; no scorer, analysis or verification script of the project is
imported. With plain numpy the script recomputes, for every family of both domains and the three sets of worlds (primary, new
worlds, sensitivity), with the primary loss (scaled MAE, lag-7 scale):
  per world   tau, sigma_sib, sigma_far of Q against C and of Q_sd against C_sd; tau, sigma_X, DE, Ghat, bG of Z against C and
              of Z_sd against C_sd
  pooled      at 1/4 saturation tau, lambda_sib, lambda_far, (sigma_sib - sigma_far)/tau; at half saturation tau, lambda_X,
              DE/tau, Ghat/tau, bG/tau; each policy alone, with the world bootstrap; the paired differences and ratios between
              the two controls from the same resampled worlds
  world x cluster   the intervals of the 1/4-saturation quantities and of their differences (HUC2; 5-degree cells)
  readings    near spillover under the same-date control and far spillover against the previous-year control, and the domain
              statement
World draws: the registered matrix SeedSequence([master, 40]) when the set is the registered set of worlds of the domain,
otherwise SeedSequence([master, 60, s]); world x cluster draws: SeedSequence([master, 41]) or SeedSequence([master, 61, s])
(s: 0 primary, 1 new worlds, 2 sensitivity). Every value is compared with RESULT.json of the registered analysis
(evidence/station_same_date_v01/analysis/<domain>/<family>/) and with DOMAIN_STATEMENT.json.

Not covered: the three other losses, the far units by distance, the comparisons of the reproduction and repeat jobs.

Usage: python3 scripts/recompute_station_same_date_independent_v01.py   (writes
evidence/station_same_date_v01/independent_recomputation_v01.json once; with --dry-run it compares and writes nothing)
"""
from pathlib import Path
import glob, hashlib, json, math, sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'evidence/station_same_date_v01'
OUT = EVIDENCE / 'independent_recomputation_v01.json'
FAMILIES = ('chronos2', 'timesfm25', 'moirai2', 'tirex')
SEED = {'usgs': 527245142, 'ghcn': 1475126061}                    # master seeds of the frozen domain designs
CANDIDATES = {'usgs': 'data/domains_v01/usgs/acquisition/candidates.json', 'ghcn': 'data/domains_v02/ghcn/acquisition/candidates.json'}
SETS = dict(primary=0, new_worlds=1, sensitivity=2)
STRATUM, SIBLING = np.arange(64) // 16, np.arange(64) ^ 1
DRAWS, MAX_REPLACED, TOL = 10000, 16, 1e-9
QUARTER = ('tau', 'lambda_sib', 'lambda_far', 'sib_minus_far_over_tau')
HALF = ('tau', 'lambda_X', 'DE_over_tau', 'recovery_G', 'bG_over_tau')
CHECKS = []


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compare(label, mine, theirs, tol=TOL):
    mine, theirs = np.asarray(mine, dtype=np.float64), np.asarray(theirs, dtype=np.float64)
    diff = float(np.max(np.abs(mine - theirs))) if mine.size else 0.0
    CHECKS.append((label, diff, bool(diff <= tol)))
    return diff


def compare_summary(label, mine, theirs):
    compare(label + '/point', mine['point'], theirs['point'])
    compare(label + '/interval', mine['interval'], theirs['interval'])
    compare(label + '/draws_dropped', mine['draws_dropped'], theirs['draws_dropped'], tol=0)


# ---------------------------------------------------------------- inputs

def worlds_of(domain):
    """The registered worlds of the domain in key order; the worlds with the same-date control carry its masks."""
    base = ROOT / f'data/domains_v02/{domain}'
    keys = sorted(p.name for p in (base / 'worlds').iterdir() if p.is_dir())
    assert keys == json.loads((ROOT / f'protocol/station_second_attempt_admission_{domain}_v01.json').read_text())['world_keys']
    design = json.loads((ROOT / 'protocol/tpami_domain_runs_design_v01.json').read_text())
    assert design['domains'][domain]['acquisition'] + '/candidates.json' == CANDIDATES[domain] and sha(ROOT / CANDIDATES[domain]) == design['input_pins'][domain]['candidates_sha256']
    stations = {s['id']: s for s in json.loads((ROOT / CANDIDATES[domain]).read_text())['stations']}
    same_date = json.loads((base / 'same_date_v01/manifest.json').read_text())
    out = {}
    for key in keys:
        folder = base / 'worlds' / key
        meta = json.loads((folder / 'world_metadata.json').read_text())
        assert sha(folder / 'evaluation.npz') == meta['evaluation_sha256'] and sha(folder / 'assignments.npz') == meta['assignments_sha256'], key
        with np.load(folder / 'evaluation.npz') as z:
            targets = [z[k].astype(np.float64) for k in ('pre_target', 'post_near_target', 'post_far_target')]
            scale = z['scale_lag7_fixed_pre_context'].astype(np.float64)
        with np.load(folder / 'assignments.npz') as z:
            masks = {k: z[k] == 1 for k in z.files}
        assert [u['unit_id'] for u in meta['units']] == list(range(64)) and [u['stratum'] for u in meta['units']] == list(STRATUM), key
        assert not masks['C'].any() and masks['Z'].sum() == 32 and masks['Q'].sum() == 16, key
        bridge, replaced = bool(meta['bridge']), 0
        if key in same_date['world_keys']:
            assert not bridge, key
            sd = base / 'same_date_v01' / key
            sd_meta = json.loads((sd / 'world_metadata.json').read_text())
            assert sha(sd / 'evaluation.npz') == meta['evaluation_sha256'] == sd_meta['evaluation_sha256'] and sha(sd / 'assignments.npz') == sd_meta['assignments_sha256'], key
            with np.load(sd / 'assignments.npz') as z:
                sd_masks = {k: z[k] == 1 for k in z.files}
            assert all(np.array_equal(sd_masks[k], masks[k]) for k in masks), key
            masks, replaced = sd_masks, int(sd_meta['replaced_slots'])
        has_control = bridge or key in same_date['world_keys']
        if has_control:
            assert not masks['C_sd'].any() and np.array_equal(masks['Z_sd'], masks['Z']) and np.array_equal(masks['Q_sd'], masks['Q']), key
        st = [stations[u['station']] for u in meta['units']]
        if domain == 'usgs':
            cluster = [str(s['huc8'])[:2] for s in st]
            assert all(len(str(s['huc8'])) == 8 for s in st)
        else:
            cluster = [(math.floor(float(s['lat']) / 5), math.floor(float(s['lon']) / 5)) for s in st]
        out[key] = dict(targets=targets, scale=scale, masks=masks, bridge=bridge, new=key in same_date['world_keys'], has_control=has_control,
                        replaced=replaced, cluster=cluster)
    return out


def forecast(domain, family, job, registered_only=False):
    """The median forecasts of one job: from the run copies of the registered domain sessions or of the sessions of this study."""
    found = glob.glob(str(ROOT / f'evidence/tpami_domain_v01/run_copies/tpami_domain_{family}_{domain}_*/out/jobs/{job}/predictions.npz'))
    if not registered_only:
        found += glob.glob(str(EVIDENCE / f'run_copies/station_same_date_{family}_{domain}_sd_*/out/jobs/{job}/predictions.npz'))
    assert len(found) == 1, (job, found)
    with np.load(found[0]) as z:
        return z['median']


def loss(median, world):
    """Scaled MAE of every unit in the three periods, shape (3, 64)."""
    median = median.astype(np.float64)
    assert median.shape == (3, 64, 16) and np.isfinite(median).all()
    return np.stack([np.abs(median[t] - world['targets'][t]).mean(axis=1) / world['scale'] for t in range(3)])


# ---------------------------------------------------------------- per world

def smean(v, select):
    """Within-stratum means of v over the selected units, the four strata weighted equally."""
    return float(np.mean([v[(STRATUM == k) & select].mean() for k in range(4)]))


def selections(mask):
    return dict(tau=mask, sigma_X=~mask, sigma_sib=~mask & mask[SIBLING], sigma_far=~mask & ~mask[SIBLING])


def world_record(L, world, policy, control):
    """The quantities of one world for a policy against its control (Q, Q_sd: 1/4 saturation; Z, Z_sd: half saturation)."""
    mask = world['masks'][policy]
    d, D = L[policy][0] - L[control][0], L[policy][0] - L['F'][0]
    sel = selections(mask)
    r = {name: smean(d, sel[name]) for name in ('tau', 'sigma_X', 'sigma_sib', 'sigma_far')}
    r['DE'] = r['tau'] - r['sigma_X']
    r['Ghat'] = smean(D, mask) - smean(D, ~mask)
    r['bG'] = r['Ghat'] - r['DE']
    return r


# ---------------------------------------------------------------- pooling and world bootstrap

def summary(point, values):
    values = np.asarray(values, dtype=np.float64)
    keep = np.isfinite(values)
    lo, hi = np.quantile(values[keep], [0.025, 0.975])
    return dict(point=float(point), interval=[float(lo), float(hi)], draws_dropped=int((~keep).sum()))


def pooled(rows, index, half):
    """Point and draws of the pooled quantities of one policy: means over worlds and ratios of sums over worlds."""
    col = lambda name: np.array([r[name] for r in rows], dtype=np.float64)
    total = lambda name: (col(name).sum(), col(name)[index].sum(axis=1))
    tau = total('tau')
    ratios = dict(lambda_X='sigma_X', DE_over_tau='DE', recovery_G='Ghat', bG_over_tau='bG') if half else dict(lambda_sib='sigma_sib', lambda_far='sigma_far')
    out = dict(tau=(tau[0] / len(rows), tau[1] / len(rows)))
    for name, numer in ratios.items():
        n = total(numer)
        out[name] = (n[0] / tau[0], n[1] / tau[1])
    if not half:
        s, f = total('sigma_sib'), total('sigma_far')
        out['sib_minus_far_over_tau'] = ((s[0] - f[0]) / tau[0], (s[1] - f[1]) / tau[1])
    return out


def block(same_date, previous_year, index, half):
    names = HALF if half else QUARTER
    a, b = pooled(same_date, index, half), pooled(previous_year, index, half)
    diff = dict(tau_ratio=summary(a['tau'][0] / b['tau'][0], a['tau'][1] / b['tau'][1]))
    diff.update({q: summary(a[q][0] - b[q][0], a[q][1] - b[q][1]) for q in names if q != 'tau'})
    if not half:
        diff['lambda_far_ratio'] = summary(a['lambda_far'][0] / b['lambda_far'][0], a['lambda_far'][1] / b['lambda_far'][1])
    return dict(same_date={q: summary(*a[q]) for q in names}, previous_year={q: summary(*b[q]) for q in names}, same_date_minus_previous_year=diff)


def world_index(master, n, registered, s):
    key = [master, 40] if registered else [master, 60, s]
    return np.random.default_rng(np.random.SeedSequence(key)).integers(0, n, size=(DRAWS, n)), key


# ---------------------------------------------------------------- world x cluster bootstrap

def cluster_multiplicities(master, n, K, registered, s):
    key = [master, 41] if registered else [master, 61, s]
    rng = np.random.default_rng(np.random.SeedSequence(key))
    wm, cm = np.zeros((DRAWS, n)), np.zeros((DRAWS, K))
    for b in range(DRAWS):
        wm[b] = np.bincount(rng.integers(0, n, size=n), minlength=n)
        cm[b] = np.bincount(rng.integers(0, K, size=K), minlength=K)
    return wm, cm, key


def cluster_draws(deltas, masks, cidx, wm, cm):
    """Per draw the pooled tau, sigma_sib and sigma_far of one policy: every within-stratum mean weighted by the multiplicity of
    the unit's cluster (a stratum whose units all have weight 0 is left out), the worlds pooled with the world multiplicities."""
    K = cm.shape[1]
    out = {}
    for name in ('tau', 'sigma_sib', 'sigma_far'):
        vals = np.full((DRAWS, len(deltas)), np.nan)
        for i, (delta, mask, c) in enumerate(zip(deltas, masks, cidx)):
            sel = selections(mask)[name]
            total, count = np.zeros(DRAWS), np.zeros(DRAWS)
            for k in range(4):
                m = (STRATUM == k) & sel
                num, den = cm @ np.bincount(c[m], weights=delta[m], minlength=K), cm @ np.bincount(c[m], minlength=K).astype(np.float64)
                ok = den > 0
                total += np.where(ok, num / np.where(ok, den, 1.0), 0.0)
                count += ok
            vals[:, i] = np.where(count > 0, total / np.where(count > 0, count, 1.0), np.nan)
        defined = np.isfinite(vals)
        ss, cc = (wm * np.where(defined, vals, 0.0)).sum(axis=1), (wm * defined).sum(axis=1)
        out[name] = np.where(cc > 0, ss / np.where(cc > 0, cc, 1.0), np.nan)
    ratio = lambda a, b: np.where(np.isfinite(a) & np.isfinite(b) & (b != 0), a / np.where(b != 0, b, 1.0), np.nan)
    return dict(tau=out['tau'], lambda_sib=ratio(out['sigma_sib'], out['tau']), lambda_far=ratio(out['sigma_far'], out['tau']),
                sib_minus_far_over_tau=ratio(out['sigma_sib'] - out['sigma_far'], out['tau']))


# ---------------------------------------------------------------- one family

def includes_zero(x):
    return x['interval'][0] <= 0 <= x['interval'][1]


def family_result(domain, family, worlds, cache):
    registered = list(worlds)
    primary = [w for w in registered if worlds[w]['has_control']]
    sets = dict(primary=primary, new_worlds=[w for w in primary if worlds[w]['new']], sensitivity=[w for w in primary if worlds[w]['replaced'] <= MAX_REPLACED])
    L, rec = {}, {}
    for w in primary:
        models = dict(F=forecast(domain, family, f'F_{family}_{domain}_{w}', registered_only=True))
        for p in ('C', 'Z', 'Q', 'C_sd', 'Z_sd', 'Q_sd'):
            models[p] = forecast(domain, family, f'train_{family}_{domain}_{w}_{p}')
        L[w] = {m: loss(v, worlds[w]) for m, v in models.items()}
        rec[w] = {p: world_record(L[w], worlds[w], p, c) for p, c in (('Q', 'C'), ('Z', 'C'), ('Q_sd', 'C_sd'), ('Z_sd', 'C_sd'))}
    result = json.loads((EVIDENCE / f'analysis/{domain}/{family}/RESULT.json').read_text())
    assert result['status'] == 'passed_station_same_date_analysis' and result['primary_loss'] == 'scaled_mae'
    before, out = len(CHECKS), {}
    for name, ws in sets.items():
        theirs = result['sets'][name]
        assert theirs['worlds'] == ws, (name, ws)
        is_registered = ws == registered
        index, key = world_index(SEED[domain], len(ws), is_registered, SETS[name])
        assert theirs['world_draws']['seed_sequence'] == key
        for row in theirs['per_world']:                                                    # per-world values
            mine = rec[row['world']]
            assert row['replaced_slots'] == worlds[row['world']]['replaced']
            for field, value in row.items():
                if '.' in field:
                    pol, q = field.split('.')
                    compare(f'{domain}/{family}/{name}/per_world/{row["world"]}/{field}', mine[pol][q], value)
        rows = lambda pol: [rec[w][pol] for w in ws]
        quarter, half = block(rows('Q_sd'), rows('Q'), index, half=False), block(rows('Z_sd'), rows('Z'), index, half=True)
        for label, mine_block, their_block in (('quarter', quarter, theirs['metrics']['scaled_mae']['quarter_saturation']), ('half', half, theirs['metrics']['scaled_mae']['half_saturation'])):
            for side in ('same_date', 'previous_year'):
                for q, v in mine_block[side].items():
                    compare_summary(f'{domain}/{family}/{name}/{label}/{side}/{q}', v, their_block[side]['quantities'][q])
            for q, v in mine_block['same_date_minus_previous_year'].items():
                compare_summary(f'{domain}/{family}/{name}/{label}/difference/{q}', v, their_block['same_date_minus_previous_year'][q])
        labels = sorted({c for w in ws for c in worlds[w]['cluster']})                     # world x cluster intervals
        position = {c: i for i, c in enumerate(labels)}
        cidx = [np.array([position[c] for c in worlds[w]['cluster']], dtype=np.int64) for w in ws]
        if (domain, name) not in cache:
            cache[(domain, name)] = cluster_multiplicities(SEED[domain], len(ws), len(labels), is_registered, SETS[name])
        wm, cm, ckey = cache[(domain, name)]
        wc = theirs['world_and_cluster']
        assert wc['clusters']['K'] == len(labels) == cm.shape[1] and wc['draws']['seed_sequence'] == ckey
        draws = {side: cluster_draws([L[w][pol][0] - L[w][ctl][0] for w in ws], [worlds[w]['masks'][pol] for w in ws], cidx, wm, cm)
                 for side, pol, ctl in (('same_date', 'Q_sd', 'C_sd'), ('previous_year', 'Q', 'C'))}
        cluster = {side: {q: summary(quarter[side][q]['point'], draws[side][q]) for q in QUARTER} for side in draws}
        cluster['same_date_minus_previous_year'] = {q: summary(quarter['same_date_minus_previous_year'][q]['point'], draws['same_date'][q] - draws['previous_year'][q])
                                                    for q in QUARTER if q != 'tau'}
        for side, block_ in cluster.items():
            for q, v in block_.items():
                compare_summary(f'{domain}/{family}/{name}/world_and_cluster/{side}/{q}', v, wc[side][q])
        out[name] = dict(worlds=len(ws), quarter=quarter, half=half, world_and_cluster=cluster, clusters=len(labels))
    q = out['primary']['quarter']                                                          # readings (primary set)
    near, cl = q['same_date']['sib_minus_far_over_tau'], out['primary']['world_and_cluster']['same_date']['sib_minus_far_over_tau']
    tau_sd, tau_py, far = q['same_date']['tau'], q['previous_year']['tau'], q['same_date_minus_previous_year']['lambda_far']
    near_reading = ('not_read_no_detectable_exposure_effect' if includes_zero(tau_sd) else
                    ('present' if cl['interval'][0] > 0 else 'present_under_world_resampling_only') if near['point'] > 0 and near['interval'][0] > 0 else 'not_present')
    far_reading = 'not_read_no_detectable_exposure_effect' if includes_zero(tau_sd) or includes_zero(tau_py) else 'lower' if far['interval'][1] < 0 else 'not_lower'
    theirs = result['readings']
    assert near_reading == theirs['near_spillover']['reading'] and far_reading == theirs['far_spillover']['reading'], (domain, family, near_reading, far_reading)
    h = out['primary']['half']
    return dict(values_compared=len(CHECKS) - before, max_abs_difference=max(c[1] for c in CHECKS[before:]), result_sha256=sha(EVIDENCE / f'analysis/{domain}/{family}/RESULT.json'),
                worlds={name: v['worlds'] for name, v in out.items()}, readings=dict(near_spillover=near_reading, far_spillover=far_reading),
                recomputed=dict(quarter_same_date=q['same_date'], quarter_previous_year=q['previous_year'], quarter_difference=q['same_date_minus_previous_year'],
                                near_spillover_world_and_cluster=cl, half_same_date=h['same_date'], half_previous_year=h['previous_year'],
                                half_difference=h['same_date_minus_previous_year']))


def domain(name):
    worlds, cache = worlds_of(name), {}
    families = {family: family_result(name, family, worlds, cache) for family in FAMILIES}
    present = [f for f in FAMILIES if families[f]['readings']['near_spillover'].startswith('present')]
    k = len(present)
    statement = 'present in all four families' if k == 4 else 'not present' if k == 0 else f'present in {k} of four families'
    theirs = json.loads((EVIDENCE / f'analysis/{name}/DOMAIN_STATEMENT.json').read_text())
    lower = [f for f in FAMILIES if families[f]['readings']['far_spillover'] == 'lower']
    assert theirs['near_spillover_under_the_same_date_control'] == statement and theirs['families_present'] == present and theirs['far_spillover_lower_in'] == lower
    return dict(worlds=len(worlds), worlds_with_the_same_date_control=sum(w['has_control'] for w in worlds.values()), new_worlds=sum(w['new'] for w in worlds.values()),
                statement=statement, far_spillover_lower_in=lower, families=families)


if __name__ == '__main__':
    assert not OUT.exists(), f'{OUT.name} exists'
    domains = {name: domain(name) for name in ('usgs', 'ghcn')}
    worst = sorted(CHECKS, key=lambda c: -c[1])[:5]
    failed = [c for c in CHECKS if not c[2]]
    out = dict(record='independent recomputation of the same-date control in every station world; not frozen, not part of the registered analysis',
               script_sha256=sha(__file__), tolerance=TOL, values_compared=len(CHECKS), values_outside_tolerance=len(failed),
               largest_differences=[dict(value=c[0], abs_difference=c[1]) for c in worst], outside_tolerance=[dict(value=c[0], abs_difference=c[1]) for c in failed],
               all_agree=not failed, environment=dict(python=sys.version.split()[0], numpy=np.__version__), domains=domains)
    print('values compared', len(CHECKS), '| outside tolerance', len(failed), '| largest', [(c[0], c[1]) for c in worst[:3]])
    print({name: (d['statement'], d['far_spillover_lower_in']) for name, d in domains.items()})
    if '--dry-run' not in sys.argv:
        OUT.write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8')
        print('written', OUT.name, sha(OUT))
