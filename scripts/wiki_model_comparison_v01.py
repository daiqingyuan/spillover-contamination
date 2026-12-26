#!/usr/bin/env python3
"""Model comparisons under deletion on the Wikipedia main grid (design protocol/HUBBLE_COMPARISON_EVAL_DESIGN_v03_en.md,
section 12).

The station code of phase A generalised to the layout of the Wikipedia grid: the per-world quantities and the pair
tables of scripts/model_comparison_v03.py and the margin-rule curves of scripts/model_comparison_summaries_v03.py.
Grid: 64 units in 4 strata of 16, twins (2p, 2p + 1), the policies of scripts/tpami_policies_v01.py, the same-date sham
control C on worlds 01..16, and the previous-year control C_py with Z_py and Q_py on worlds 09..12 (the control
bridge). Losses at the exposure period (scaled MAE with the frozen lag-7 scale, primary; MAE, secondary) come from the
stored predictions through the frozen per-world reading of scripts/analyze_tpami_main_wiki_v01.py, which checks the
frozen inputs and both session records of each family before any prediction is decoded.

Per world and family, the quantities of phase A: losses of the control and of the design on all units of the design's
scope, on its retained (unexposed) units, on its far units (retained units whose twin is retained too) and on its
exposed units, with the strata weighted equally; Z+Zc takes each unit from the half of Z and Z_complement that leaves
it unexposed. Comparisons: the six pairs of the four families in each design Z+Zc, R, Q, L, S and T (36 with both
models exposed, 72 with one), with gaps oriented so that a positive gap means that A has the higher loss; 95% t
intervals over the worlds (primary) and 95% percentile intervals of 10,000 world draws (generator
numpy.random.default_rng([20261218, number of worlds])). Margins fixed from the stations of phase A (GHCN, t intervals,
the smallest margin from which every clean estimate is covered): main 0.005 with both models exposed and 0.025 with one,
from the same-date reference; conservative 0.035 and 0.08, from both references together. Curves over 0 to 0.12 in
steps of 0.005. The control bridge is reported descriptively.

    python3 -I -B scripts/wiki_model_comparison_v01.py [--out <new directory>]
"""
import argparse
import csv
import hashlib
import io
import itertools
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import model_comparison_v03 as V3  # noqa: E402  (phase A: t975, t_interval, interval, smean, category, sign_change)

FAMILIES = ('chronos2', 'moirai2', 'timesfm25', 'tirex')
METRICS = ('scaled_mae', 'mae')
PRIMARY = 'scaled_mae'
DESIGNS = ('Z', 'Z_complement', 'R', 'Q', 'L', 'S', 'T')
BRIDGE_DESIGNS = ('Z_py', 'Q_py')
PAIRED = 'Z+Zc'
COMPARED = (PAIRED, 'R', 'Q', 'L', 'S', 'T')
SATURATION = {'Z': '1/2', 'Z_complement': '1/2', PAIRED: '1/2', 'R': '1/2', 'Q': '1/4', 'L': '1/8', 'S': '1/16',
              'T': '1/16 in scope', 'Z_py': '1/2', 'Q_py': '1/4'}
QUANT = V3.QUANT
MARGINS = {'main': dict(both_exposed=0.005, one_exposed=0.025, source='GHCN, same-date reference, t intervals'),
           'conservative': dict(both_exposed=0.035, one_exposed=0.08, source='GHCN, both references, t intervals')}
CURVE_B = [x / 200 for x in range(0, 25)]  # 0 to 0.12 in steps of 0.005
DRAWS, SEED = V3.DRAWS, V3.SEED
UNITS = 64
STRATA_LAYOUT = np.repeat(np.arange(4), 16)
PAIR_OF = np.arange(UNITS) // 2
KINDS = (('t', '_t_interval'), ('bootstrap', '_interval'))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------- per-world values
def design_values(loss, masks, pol, ctrl, strata, pair):
    """The per-world quantities of phase A (model_comparison_v03.station_values) of one family and metric: loss[name] is
    the loss vector of each model over the units, masks[name] the boolean exposure mask of each design."""
    n = len(strata)
    idx, ones = np.arange(n), np.ones(n, bool)
    scope_sel = np.isin(strata, np.unique(strata[masks['T']])) if pol == 'T' else ones
    if pol == PAIRED:
        mz = masks['Z']
        assert (mz ^ masks['Z_complement']).all()
        src = [masks['Z_complement'] if mz[i] else mz for i in range(n)]  # the half each unit comes from
        ret_sel, ins_sel = ones, ones
    else:
        src = [masks[pol]] * n
        ret_sel, ins_sel = ~masks[pol] & scope_sel, masks[pol]
    far_sel = ret_sel & np.array([not src[i][(pair == pair[i]) & (idx != i)].any() for i in range(n)])
    c = loss[ctrl]
    if pol == PAIRED:
        lz, lc = loss['Z'], loss['Z_complement']
        e_ret, e_ins, e_all = np.where(mz, lc, lz), np.where(mz, lz, lc), 0.5 * (lz + lc)
    else:
        e_ret = e_ins = e_all = loss[pol]
    sm = V3.smean
    return dict(clean_all=sm(c, scope_sel, strata), exposed_all=sm(e_all, scope_sel, strata),
                clean_retained=sm(c, ret_sel, strata), exposed_retained=sm(e_ret, ret_sel, strata),
                clean_far=sm(c, far_sel, strata), exposed_far=sm(e_ret, far_sel, strata),
                clean_exposed_units=sm(c, ins_sel, strata), exposed_exposed_units=sm(e_ins, ins_sel, strata),
                n_retained=int(ret_sel.sum()), n_far=int(far_sel.sum()))


def wiki_values(W, L):
    """Per-world values of every family, design and metric on the Wikipedia grid. W[world]: the frozen world inputs
    (masks, strata); L[family][world][model][metric]: losses (period, unit) of each model; period 0 is the exposure
    period."""
    vals = []
    for world in sorted(W):
        wi = W[world]
        masks = {k: np.asarray(v).astype(bool) for k, v in wi['masks'].items()}
        strata = np.asarray(wi['strata'])
        assert strata.shape == (UNITS,) and (strata == STRATA_LAYOUT).all(), world
        for fam in FAMILIES:
            losses = L[fam][world]
            for ctrl, pols in (('C', DESIGNS), ('C_py', BRIDGE_DESIGNS)):
                if ctrl not in masks or ctrl not in losses:
                    continue
                todo = [p for p in pols if p in losses]
                if ctrl == 'C' and 'Z' in losses and 'Z_complement' in losses:
                    todo.append(PAIRED)
                for pol in todo:
                    for metric in METRICS:
                        loss = {m: np.asarray(v[metric], dtype=np.float64)[0] for m, v in losses.items()}
                        vals.append(dict(domain='wiki', world=world, family=fam, control=ctrl, policy=pol,
                                         metric=metric, **design_values(loss, masks, pol, ctrl, strata, PAIR_OF)))
    return vals


# ------------------------------------------------------------------------------------------------------ pair tables
def boot_idx(n):
    return np.random.default_rng([SEED, n]).integers(0, n, size=(DRAWS, n))


def pair_tables(vals, families=FAMILIES, saturation=SATURATION):
    """model_comparison_v03.station_tables for any list of families: one row per family and one per pair of families
    for every (domain, control, policy, metric). A world missing for one family is left out for all families of the
    key; the rows list the missing worlds by family (worlds_missing)."""
    interval, t_interval, excludes_zero = V3.interval, V3.t_interval, V3.excludes_zero
    category, sign_change = V3.category, V3.sign_change
    models, pairs = [], []
    for key in sorted({(v['domain'], v['control'], v['policy'], v['metric']) for v in vals}):
        dom, ctrl, pol, metric = key
        sub = [v for v in vals if (v['domain'], v['control'], v['policy'], v['metric']) == key]
        W = {f: {v['world']: v for v in sub if v['family'] == f} for f in families}
        worlds = sorted(set.intersection(*(set(W[f]) for f in families)))
        if len(worlds) < 2:     # listed by keys_without_worlds, not compared
            continue
        every = set().union(*(set(W[f]) for f in families))
        missing = {f: sorted(every - set(W[f])) for f in families if every - set(W[f])}
        idx = boot_idx(len(worlds))

        def arr(f, k):
            return np.array([W[f][w][k] for w in worlds])
        base = dict(domain=dom, control=ctrl, policy=pol, saturation=saturation[pol], metric=metric, worlds=len(worlds),
                    world_range=f'{worlds[0]}..{worlds[-1]}', n_retained=W[families[0]][worlds[0]]['n_retained'],
                    n_far=W[families[0]][worlds[0]]['n_far'])
        if missing:
            base['worlds_missing'] = missing
        fam_rows = []
        for f in families:
            row = dict(base, family=f, **{k: float(arr(f, k).mean()) for k in QUANT})
            s = arr(f, 'exposed_retained') - arr(f, 'clean_retained')
            t = arr(f, 'exposed_exposed_units') - arr(f, 'clean_exposed_units')
            row.update(spillover=float(s.mean()), spillover_interval=interval(s, idx), spillover_t_interval=t_interval(s),
                       tau=float(t.mean()), tau_interval=interval(t, idx), tau_t_interval=t_interval(t))
            row['lambda'] = row['spillover'] / row['tau'] if row['tau'] else float('nan')
            fam_rows.append(row)
        for k in ('clean_retained', 'exposed_retained', 'clean_all', 'exposed_all'):  # 1 = lowest loss
            for r_, row in enumerate(sorted(fam_rows, key=lambda r: r[k]), 1):
                row['rank_' + k] = r_
        models += fam_rows
        for a, b in itertools.combinations(families, 2):
            d0 = arr(a, 'clean_retained') - arr(b, 'clean_retained')
            dd = arr(a, 'exposed_retained') - arr(b, 'exposed_retained')
            fa, ca = arr(a, 'exposed_all') - arr(b, 'exposed_all'), arr(a, 'clean_all') - arr(b, 'clean_all')
            ax = arr(a, 'exposed_retained') - arr(b, 'clean_retained')
            xb = arr(a, 'clean_retained') - arr(b, 'exposed_retained')
            row = dict(base, A=a, B=b, clean_gap=float(d0.mean()), clean_gap_interval=interval(d0, idx),
                       gap_after_deletion=float(dd.mean()), gap_after_deletion_interval=interval(dd, idx),
                       differential_spillover=float((dd - d0).mean()),
                       differential_spillover_interval=interval(dd - d0, idx),
                       clean_gap_all=float(ca.mean()), exposed_gap_all=float(fa.mean()),
                       exposed_gap_all_interval=interval(fa, idx),
                       A_exposed_B_clean=float(ax.mean()), A_exposed_B_clean_interval=interval(ax, idx),
                       A_clean_B_exposed=float(xb.mean()), A_clean_B_exposed_interval=interval(xb, idx))
            row['reversal_after_deletion'] = sign_change(row['clean_gap'], row['gap_after_deletion'])
            row['clear_reversal_after_deletion'] = row['reversal_after_deletion'] and excludes_zero(
                row['clean_gap_interval']) and excludes_zero(row['gap_after_deletion_interval'])
            row['clean_gap_clear'] = excludes_zero(row['clean_gap_interval'])
            row['gap_after_deletion_clear'] = excludes_zero(row['gap_after_deletion_interval'])
            row['category'] = category(row['clean_gap'], row['gap_after_deletion'], row['clean_gap_clear'],
                                       row['gap_after_deletion_clear'])
            row['deletion_changes_order'] = sign_change(row['exposed_gap_all'], row['gap_after_deletion'])
            row['contaminated_full_order_reversed'] = sign_change(row['clean_gap_all'], row['exposed_gap_all'])
            for name in ('A_exposed_B_clean', 'A_clean_B_exposed'):
                row[name + '_reversal'] = sign_change(row['clean_gap'], row[name])
                row[name + '_clear_reversal'] = row[name + '_reversal'] and excludes_zero(
                    row['clean_gap_interval']) and excludes_zero(row[name + '_interval'])
            for name, x in (('clean_gap', d0), ('gap_after_deletion', dd), ('differential_spillover', dd - d0),
                            ('exposed_gap_all', fa), ('A_exposed_B_clean', ax), ('A_clean_B_exposed', xb)):
                row[name + '_t_interval'] = t_interval(x)
            row['clean_gap_clear_t'] = excludes_zero(row['clean_gap_t_interval'])
            row['gap_after_deletion_clear_t'] = excludes_zero(row['gap_after_deletion_t_interval'])
            row['category_t'] = category(row['clean_gap'], row['gap_after_deletion'], row['clean_gap_clear_t'],
                                         row['gap_after_deletion_clear_t'])
            row['category_differs_by_interval'] = row['category'] != row['category_t']
            for name in ('A_exposed_B_clean', 'A_clean_B_exposed'):
                row[name + '_clear_reversal_t'] = row[name + '_reversal'] and excludes_zero(
                    row['clean_gap_t_interval']) and excludes_zero(row[name + '_t_interval'])
            if not np.isnan(arr(a, 'clean_far')).any():
                d0f, ddf = arr(a, 'clean_far') - arr(b, 'clean_far'), arr(a, 'exposed_far') - arr(b, 'exposed_far')
                row.update(clean_gap_far=float(d0f.mean()), clean_gap_far_interval=interval(d0f, idx),
                           gap_after_deleting_relatives=float(ddf.mean()),
                           gap_after_deleting_relatives_interval=interval(ddf, idx),
                           gap_after_deleting_relatives_t_interval=t_interval(ddf),
                           differential_spillover_far=float((ddf - d0f).mean()))
                row['reversal_after_deleting_relatives'] = sign_change(row['clean_gap_far'],
                                                                       row['gap_after_deleting_relatives'])
            dd_mean = row['gap_after_deletion']
            row['share_of_gap_after_deletion_from_spillover'] = (row['differential_spillover'] / dd_mean if dd_mean
                                                                 else float('nan'))
            pairs.append(row)
    return models, pairs


# ------------------------------------------------------------------------------------------------------ margin rules
def station_curve(rows, Bs):
    """model_comparison_summaries_v03.station_curve. rows: (clean gap, clean interval, observed gap, observed interval);
    an order is declared when the observed interval widened by B on each side excludes zero."""
    out = []
    for B in Bs:
        dec = [t for t in rows if t[3][0] - B > 0 or t[3][1] + B < 0]
        wrong = [t for t in dec if t[0] * t[2] < 0]
        clear0 = [t for t in rows if t[1][0] > 0 or t[1][1] < 0]
        rec = [t for t in dec if t[0] * t[2] > 0 and (t[1][0] > 0 or t[1][1] < 0)]
        out.append(dict(B=B, comparisons=len(rows), declared=len(dec), opposite=len(wrong),
                        declared_rate=len(dec) / len(rows), error_rate=len(wrong) / len(dec) if dec else None,
                        clear_clean=len(clear0), clear_clean_recovered=len(rec),
                        coverage_evaluator=float(np.mean([t[3][0] - B <= t[0] <= t[3][1] + B for t in rows]))))
    return out


def first_margins(curve):
    """The smallest B from which no declaration is opposite and from which coverage is complete
    (model_comparison_summaries_v03, station_first_margins)."""
    return dict(no_opposite=min((c['B'] for c in curve if all(d['opposite'] == 0 for d in curve if d['B'] >= c['B'])),
                                default=None),
                full_coverage=min((c['B'] for c in curve if all(d['coverage_evaluator'] >= 1 - 1e-12 for d in curve
                                                                if d['B'] >= c['B'])), default=None))


def comparison_rows(pairs, isuf):
    """Both exposed: (clean gap, its interval, gap after deletion, its interval); one exposed: the same for exposed(A)
    - clean(B) and clean(A) - exposed(B)."""
    both = [(r['clean_gap'], r['clean_gap' + isuf], r['gap_after_deletion'], r['gap_after_deletion' + isuf])
            for r in pairs]
    one = [(r['clean_gap'], r['clean_gap' + isuf], r[nm], r[nm + isuf]) for r in pairs
           for nm in ('A_exposed_B_clean', 'A_clean_B_exposed')]
    return dict(both_exposed=both, one_exposed=one)


def at_margin(rows, B):
    """The curve point at B, with the recovered share among clear clean orders and the lost and unsupported leads."""
    c = station_curve(rows, [B])[0]
    dec = [t for t in rows if t[3][0] - B > 0 or t[3][1] + B < 0]
    clear0 = [t for t in rows if t[1][0] > 0 or t[1][1] < 0]
    c.update(recovered_share=c['clear_clean_recovered'] / c['clear_clean'] if clear0 else None,
             lost_leads=sum(1 for t in clear0 if t not in dec),
             unsupported_leads=sum(1 for t in dec if not (t[1][0] > 0 or t[1][1] < 0)))
    return c


def margin_report(pairs, control, policies, metric):
    sel = [r for r in pairs if r['control'] == control and r['policy'] in policies and r['metric'] == metric]
    out = dict(control=control, policies=list(policies), metric=metric, pairs=len(sel))
    for kind, isuf in KINDS:
        rows = comparison_rows(sel, isuf)
        out[kind] = {}
        for which, rs in rows.items():
            curve = station_curve(rs, CURVE_B)
            out[kind][which] = dict(comparisons=len(rs), curve=curve, first_margins=first_margins(curve),
                                    margins={name: at_margin(rs, m[which]) for name, m in MARGINS.items()})
    return out


def keys_without_worlds(vals, families=FAMILIES):
    """The (domain, control, policy, metric) keys with fewer than two worlds present for every family: listed in the
    report and not compared (design section 12)."""
    out = []
    for key in sorted({(v['domain'], v['control'], v['policy'], v['metric']) for v in vals}):
        sub = [v for v in vals if (v['domain'], v['control'], v['policy'], v['metric']) == key]
        present = {f: sorted({v['world'] for v in sub if v['family'] == f}) for f in families}
        common = set.intersection(*(set(w) for w in present.values()))
        if len(common) < 2:
            out.append(dict(zip(('domain', 'control', 'policy', 'metric'), key), worlds=len(common),
                            worlds_by_family=present))
    return out


# ---------------------------------------------------------------------------------------------------- Wikipedia data
def read_losses(sessions_dir):
    """The frozen reading of scripts/analyze_tpami_main_wiki_v01.py, as its analyze() reads one family: the frozen
    files, the world inputs, every job record of a session before its predictions are decoded, the engineering record
    of each session and one initial state for both sessions of a family; then the losses of every model of every
    world."""
    import analyze_tpami_main_wiki_v01 as A
    plan, freeze = A.verify_frozen()
    freeze_utc = A.utc(freeze['created_utc'])
    d = A.M.design()
    W = {w: A.world_inputs(w, d) for w in A.WORLDS}
    L, records = {}, {}
    for fam in FAMILIES:
        preds, states = {}, set()
        for part in ('old', 'new'):
            session = f'{fam}_{part}'
            ver = Path(sessions_dir) / f'{session}_verification.json'
            run, vrec = A.session_run(session, ver, freeze)
            jobs, recs, pr = A.verify_session(session, run, d, W, freeze_utc, A.utc(vrec['jobs_completed_utc']))
            states.add(A.engineering(session, jobs, recs, pr, vrec)['initial_state_sha256'])
            preds.update(pr)
            records[session] = dict(path=A.rel(ver), sha256=sha(ver))
        A.require(len(states) == 1, fam + ': the two sessions started from different initial states')
        L[fam] = {w: {m: A.losses_of(p, W[w]) for m, p in A.world_models(fam, w, preds).items() if p is not None}
                  for w in A.WORLDS}
    missing = {fam: {w: sorted(set(A.M.world_policies(w)) - set(L[fam][w])) for w in A.WORLDS
                     if set(A.M.world_policies(w)) - set(L[fam][w])} for fam in FAMILIES}
    return W, L, dict(session_records=records, plan_sha256=A.PLAN_SHA, analysis_script_sha256=sha(A.__file__),
                      models_missing={f: m for f, m in missing.items() if m})


def analyse(W, L):
    vals = wiki_values(W, L)
    models, pairs = pair_tables(vals)
    main = {metric: margin_report(pairs, 'C', COMPARED, metric) for metric in METRICS}
    bridge = {metric: margin_report(pairs, 'C_py', BRIDGE_DESIGNS, metric) for metric in METRICS}
    return vals, models, pairs, dict(main_grid=main, control_bridge_descriptive=bridge,
                                     keys_without_worlds=keys_without_worlds(vals))


def csv_text(rows):
    """The rows as CSV text, written as model_comparison_v03.write_csv writes them."""
    cols = list(dict.fromkeys(k for r in rows for k in r))
    f = io.StringIO(newline='')
    wr = csv.DictWriter(f, fieldnames=cols)
    wr.writeheader()
    for r in rows:
        wr.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})
    return f.getvalue()


def write_csv(path, rows):
    with open(path, 'w', newline='') as f:
        f.write(csv_text(rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--sessions', default=str(ROOT / 'evidence/tpami_main_wiki_v01/sessions'))
    ap.add_argument('--out', default=str(ROOT / 'evidence/wiki_model_comparison_v01'))
    a = ap.parse_args()
    out = Path(a.out)
    assert not out.exists(), f'{out.name} exists already'
    W, L, inputs = read_losses(a.sessions)
    vals, models, pairs, report = analyse(W, L)
    out.mkdir(parents=True)
    files = {'WIKI_MODELS.csv': models, 'WIKI_PAIRS.csv': pairs}
    for name, rows in files.items():
        write_csv(out / name, rows)
    res = dict(id='wiki_model_comparison_v01', design='protocol/HUBBLE_COMPARISON_EVAL_DESIGN_v03_en.md, section 12',
               written_utc=datetime.now(timezone.utc).isoformat(), python=platform.python_version(),
               numpy=np.__version__, draws=DRAWS, seed=SEED, margins=MARGINS, curve_B=CURVE_B,
               script=Path(__file__).resolve().relative_to(ROOT).as_posix(), script_sha256=sha(__file__),
               phase_a_script_sha256=sha(V3.__file__), inputs=inputs, values=len(vals), report=report,
               files={n: sha(out / n) for n in files})
    (out / 'RESULT.json').write_text(json.dumps(res, indent=1) + '\n')
    print('written', out.name, {k: len(v) for k, v in files.items()})


if __name__ == '__main__':
    main()
