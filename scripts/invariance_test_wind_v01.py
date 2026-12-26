"""Invariance test of the wind-domain selection (design 'invariance_test'): draft for review.

Offline, on the response cache of the one-year-shifted rehearsal (no request reaches the network: an uncached URL stops
the test). Acquisition (rehearsal mode) and world construction are re-run from the raw monthly files three times, each with
its own parse cache under --work:
  base      unperturbed;
  perturbed the SCADAVALUE of every row dated after the shifted cutoff day (day of the interval under values.day) and of
            every row of a file of an archive month after the cutoff month is replaced by a finite number (key [97, 1]);
            every row's presence is kept: identical repeated rows stay identical, conflicting rows stay conflicting and
            unparseable or non-finite values stay as they are (missing). Only rows of candidate DUIDs are read by the
            pipeline, so only they are rewritten;
  negative  the same perturbation with key [97, 2], and the rows of every DUID of member 0 of the first selected pair
            removed on one pre-cutoff day (the first day of the shared screening window), which makes that day invalid.
  negative_values  (review S3) the values of the tenth day of the shared window of the same station changed (key [97, 3]),
            presence kept: the first-difference correlation r of every station pair with that station must change.
Compared between base and perturbed: screening decisions, degenerate pairs, formed pairs, A results, passed pairs, strata,
worlds, layout, wind and solar sequences and the accepted fragment of every slot, and (review S3) the statistics behind the
decisions: per station the positive days, lag-7 MAE and longest identical run of S2-S4; r, identical share and lagged run of
every station pair; the completeness and statistics of every candidate reserve or solar fragment; the stored scales. Base must
equal the stored rehearsal (selection, statistics, daily values and every world file byte for byte); the negative control
must change the selection. Fragment level: the
perturbation may change only evaluation arrays, the internal-context fragments (block 2) of worlds w >= 1 and the exposed
probe windows of each policy.
Usage: python3 invariance_test_wind_v01.py --acq DIR --worlds DIR --cache RAW --work DIR --out REPORT.json [--workers N]
       [--max-seconds S]   (exit code 3: time budget used, rerun to continue from the parse caches)
"""
from datetime import date, datetime, timezone
from pathlib import Path
import argparse, hashlib, io, json, sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import tpami_domain_common_v01 as C
import tpami_policies_v01 as TP
import acquire_wind_v01 as A
import prepare_wind_worlds_v01 as PW

PERTURB_KEY = 97   # not one of the design keys
SCRIPT_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


class NotCached(RuntimeError):
    pass


def offline(url):
    raise NotCached(url)


def salt(master, sub):
    return C.rng(master, PERTURB_KEY, sub).bytes(32)


def run(design, cache, work, name, perturb=None, drop=None, bump=None, workers=1, budget=None):
    """Acquisition and world construction on the cached responses; returns the selection record, the statistics behind the
    decisions and the world blobs."""
    client = A.WindClient(cache, opener=offline)
    acq = A.acquire(client, design, 'rehearsal', workers, Path(work) / f'parsed_{name}', budget, perturb, drop, bump, check_layout=False)
    try:
        built = PW.construct(design, acq)
    except A.DomainStop as e:
        return dict(acq=acq, stopped=str(e)[:500], selection=selection(acq, None), statistics=statistics(acq, None, {}), blobs={})
    blobs = {}
    for w in range(8):
        blobs.update(PW.world_blobs(built, w))
    return dict(acq=acq, built=built, stopped=None, selection=selection(acq, built), statistics=statistics(acq, built, blobs), blobs=blobs)


def selection(acq, built):
    """The decisions: S1-S4 per station, degenerate pairs, formed pairs with A, passed pairs, strata, worlds, layout, wind and
    solar sequences and the fragment of every slot."""
    log = acq['log']
    sel = dict(stations={s: {k: r[k] for k in ('passed', 'S1', 'S2', 'S3', 'S4')} for s, r in log['stations'].items()},
               degenerate_pairs=[d['pair'] for d in log['degenerate_pairs']],
               formed_pairs=[{k: p.get(k) for k in ('order', 'pair', 'A', 'passed')} for p in log['formed_pairs']],
               unpaired=log['unpaired'], passed=[(p['order'], p['pair']) for p in acq['passed']])
    if built is not None:
        s = PW.summary(built)
        sel.update(strata=s['strata'], layout=s['layout'], layout_history=s['history'], worlds=s['worlds'], wind_sequence=s['wind_sequence'],
                   solar_sequence=s['solar_sequence'], fragments=s['fragments'])
    return sel


def statistics(acq, built, blobs):
    """The values behind the decisions (review S3), as the pipeline computed them: per station the statistics of S2-S4
    (positive days, lag-7 MAE, longest identical run over the shared window); for every station pair r, identical non-zero
    share and longest lagged run; per candidate reserve or solar fragment its completeness and the statistics of its
    context; and the stored lag-7 and lag-1 scales of every world."""
    log = acq['log']
    out = dict(stations={s: r.get('statistics') for s, r in log['stations'].items()}, pair_statistics=log.get('pair_statistics'),
               formed_pair_statistics=[{k: p.get(k) for k in ('pair', 'r', 'identical_nonzero_share', 'longest_lagged_identical_run',
                                                             'level_correlation', 'weekday_removed_r', 'lag_correlations')} for p in log['formed_pairs']])
    if built is not None:
        out['fragment_statistics'] = built['fragment_statistics']
    if built is not None and blobs:
        scales = {}
        for w in range(8):
            ev = load_npz(blobs[f'world_{w + 1:02d}/evaluation.npz'])
            scales[w] = [ev['scale_lag7_fixed_pre_context'].tolist(), ev['scale_lag1_fixed_pre_context'].tolist()]
        out['scales'] = scales
    return json.loads(json.dumps(out))


def compare(a, b):
    keys = sorted(set(a) | set(b))
    return {k: json.dumps(a.get(k), sort_keys=True) == json.dumps(b.get(k), sort_keys=True) for k in keys}


def verdict(a, b):
    """Selection and statistics compared between two runs; invariant only when both are identical (review S3)."""
    same, stats = compare(a['selection'], b['selection']), compare(a['statistics'], b['statistics'])
    return same, stats, all(same.values()) and all(stats.values())


def load_npz(b):
    with np.load(io.BytesIO(b)) as z:
        return {k: z[k] for k in z.files}


def fragment_level(base, pert):
    """Rows of train.npz that differ per world and policy, against the rows the perturbation may change."""
    out, ok = [], True
    for w in range(8):
        key = f'world_{w + 1:02d}'
        masks = TP.masks(base['built']['master'], w)
        real = np.zeros(64, dtype=bool)
        real[base['built']['fills'][w]['real_units']] = True
        rec = dict(w=w, policies={})
        for pol in TP.POLICIES:
            f1 = load_npz(base['blobs'][f'{key}/{pol}/train.npz'])['fragments']
            f2 = load_npz(pert['blobs'][f'{key}/{pol}/train.npz'])['fragments']
            rows = sorted(int(r) for r in np.flatnonzero((f1 != f2).any(axis=1)))
            exposed = {192 + int(i) for i in np.flatnonzero(masks[pol] * real)}
            allowed = exposed | (set(range(128, 192)) if w >= 1 else set())
            bad = [r for r in rows if r not in allowed]
            ok &= not bad
            rec['policies'][pol] = dict(changed_rows=len(rows), changed_internal_context=sum(128 <= r < 192 for r in rows),
                                        changed_exposed_probe=sum(r in exposed for r in rows), not_allowed=bad[:10])
        same = {}
        for rel in ('assignments.npz', 'target_flags.npz'):
            same[rel] = base['blobs'][f'{key}/{rel}'] == pert['blobs'][f'{key}/{rel}']
        m1 = json.loads(base['blobs'][f'{key}/world_metadata.json'])
        m2 = json.loads(pert['blobs'][f'{key}/world_metadata.json'])
        def strip(m):   # fields that read the evaluation targets or (w >= 1) the internal-context fragments, which may change
            out = {k: v for k, v in m.items() if k not in ('evaluation_sha256', 'policies', 'leak_checks', 'low_information_target_windows',
                                                           'low_information_targets', 'probe_label_max_abs_diff_corr', 'units')}
            out['units'] = [{k: v for k, v in u.items() if k != 'zero_day_share'} for u in m['units']]
            return out
        same['world_metadata_without_hashes_and_leak_counts'] = strip(m1) == strip(m2)
        ev1, ev2 = load_npz(base['blobs'][f'{key}/evaluation.npz']), load_npz(pert['blobs'][f'{key}/evaluation.npz'])
        rec['evaluation_arrays_changed'] = sorted(k for k in ev1 if not np.array_equal(ev1[k], ev2[k]))
        rec['scales_unchanged'] = all(np.array_equal(ev1[k], ev2[k]) for k in ('scale_lag7_fixed_pre_context', 'scale_lag1_fixed_pre_context'))
        rec['same_files'] = same
        ok &= all(same.values()) and rec['scales_unchanged']
        out.append(rec)
    return ok, out


def stored_selection(acq_dir, worlds_dir):
    """Selection and statistics of the stored rehearsal (acquisition outputs checked against their manifest)."""
    acq = A.load(acq_dir, 'rehearsal')
    s = json.loads((Path(worlds_dir) / 'selection_summary.json').read_text())
    sel = selection(acq, None)
    sel.update(strata=s['strata'], layout=s['layout'], layout_history=s['history'], worlds=s['worlds'], wind_sequence=s['wind_sequence'],
               solar_sequence=s['solar_sequence'], fragments=s['fragments'])
    blobs = {f'world_{w + 1:02d}/evaluation.npz': (Path(worlds_dir) / f'world_{w + 1:02d}' / 'evaluation.npz').read_bytes() for w in range(8)}
    st = statistics(acq, dict(fragment_statistics=s['fragment_statistics']), blobs)   # stored scales read from the world files
    return json.loads(json.dumps(sel)), json.loads(json.dumps(st))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--acq', type=Path, required=True)
    ap.add_argument('--worlds', type=Path, required=True)
    ap.add_argument('--cache', type=Path, required=True)
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--max-seconds', type=float)
    a = ap.parse_args(argv)
    design_bytes = A.DESIGN.read_bytes()
    design = json.loads(design_bytes)
    master = A.master_seed(design)
    cal = A.calendar('rehearsal')
    budget = A.Budget(a.max_seconds)
    stored_report = json.loads((a.acq / 'acquisition_report.json').read_text())
    try:
        base = run(design, a.cache, a.work, 'base', workers=a.workers, budget=budget)
        pert = run(design, a.cache, a.work, 'perturbed', perturb=salt(master, 1), workers=a.workers, budget=budget)
        first = base['acq']['passed'][0]['pair'][0]
        duids = set(base['acq']['candidates']['wind'][first]['duids'])
        drop_day = cal['shared_window'][0]   # inside the S1 union and the shared screening window
        neg = run(design, a.cache, a.work, 'negative', perturb=salt(master, 2), drop=(duids, date.fromisoformat(drop_day)), workers=a.workers, budget=budget)
        bump_day = C.shift_date(cal['shared_window'][0], -9)   # the 10th day of the shared window: values changed, presence kept
        negv = run(design, a.cache, a.work, 'negative_values', bump=(duids, date.fromisoformat(bump_day), salt(master, 3)), workers=a.workers, budget=budget)
    except A.Interrupted as e:
        print(json.dumps(dict(status='interrupted', note=str(e))))
        sys.exit(3)
    stored, stored_stats = stored_selection(a.acq, a.worlds)
    base_sel = json.loads(json.dumps(base['selection']))
    v_sel, v_stats = compare(base['selection'], negv['selection']), compare(base['statistics'], negv['statistics'])
    with_first = sorted(k for k in (base['statistics']['pair_statistics'] or {}) if first in k.split('|'))
    r_changed = [k for k in with_first if (negv['statistics']['pair_statistics'] or {}).get(k, [None])[0] != base['statistics']['pair_statistics'][k][0]]
    stored_manifest = json.loads((a.worlds / 'manifest.json').read_text())
    base_files = {rel: hashlib.sha256(b).hexdigest() for rel, b in base['blobs'].items()}
    same, same_stats, invariant = verdict(base, pert)
    neg_same = compare(base['selection'], neg['selection'])
    frag_ok, frag = fragment_level(base, pert) if pert['stopped'] is None and base['stopped'] is None else (False, None)
    pert_issues, base_issues = pert['acq']['report']['data_issues'], base['acq']['report']['data_issues']
    report = dict(test='wind selection invariance (one-year-shifted rehearsal)', created_utc=datetime.now(timezone.utc).isoformat(),
                  cutoff=cal['cutoff'], cutoff_month=list(cal['cutoff_month']),
                  perturbed=('SCADAVALUE of every candidate-DUID row dated after the cutoff day (values.day) and of every row of the archive '
                             'months after the cutoff month, replaced by a finite number (key [97, 1]); presence of every row kept'),
                  perturbed_rows=pert_issues['perturbed_rows'], base_data_issues=base_issues, perturbed_data_issues=pert_issues,
                  identical=same, statistics_identical=same_stats, invariant=invariant,
                  base_matches_stored_rehearsal=dict(selection=base_sel == stored, statistics=base['statistics'] == stored_stats,
                                                     world_files=base_files == stored_manifest['files'],
                                                     daily_values=bool(np.array_equal(base['acq']['daily'].count, A.Daily.load(a.acq / 'daily.npz').count)
                                                                       and np.array_equal(base['acq']['daily'].mean, A.Daily.load(a.acq / 'daily.npz').mean, equal_nan=True)),
                                                     report_counts=all(base['acq']['report'][k] == stored_report[k] for k in ('rule_pass', 'n', 'P_greedy', 'P'))),
                  fragment_level=dict(only_allowed_changes=frag_ok, per_world=frag),
                  negative_control=dict(station=first, duids=sorted(duids), invalid_day=drop_day, dropped_rows=neg['acq']['report']['data_issues']['dropped_rows'],
                                        identical=neg_same, selection_changed=not all(neg_same.values()), stopped=neg['stopped'],
                                        station_screening=neg['acq']['log']['stations'].get(first)),
                  value_negative_control=dict(station=first, duids=sorted(duids), day=bump_day, bumped_rows=negv['acq']['report']['data_issues']['bumped_rows'],
                                              note='values of one shared-window day changed, presence kept; r of every station pair with the station must change (review S3)',
                                              pairs_with_station=len(with_first), pairs_with_changed_r=len(r_changed),
                                              r_changed=bool(with_first) and len(r_changed) == len(with_first), statistics_identical=v_stats,
                                              selection_changed=not all(v_sel.values()), stopped=negv['stopped']),
                  P=len(base['acq']['passed']), layout=base['selection'].get('layout'),
                  control_class_by_stratum=(PW.class_totals([f['control_class_by_stratum'] for f in base['built']['fills']])
                                            if base['stopped'] is None else None),
                  script_sha256=SCRIPT_SHA, design_sha256=hashlib.sha256(design_bytes).hexdigest(), acquisition_code_sha256=A.CODE_SHA,
                  builder_sha256=hashlib.sha256(Path(PW.__file__).read_bytes()).hexdigest(), numpy_version=np.__version__)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps({k: report[k] for k in ('invariant', 'base_matches_stored_rehearsal', 'perturbed_rows')}, indent=1))
    print(json.dumps(dict(fragment_level_only_allowed=frag_ok, negative_selection_changed=report['negative_control']['selection_changed'],
                          value_control_r_changed=report['value_negative_control']['r_changed'], statistics_identical=same_stats), indent=1))


if __name__ == '__main__':
    main()
