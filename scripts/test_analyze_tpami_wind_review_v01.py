# Public copy (2026-12-23); the original, SHA-256 b17b9089ead660fc09434c4fd31cafae41097125305281ac44ab3b11f7eba358, is not part of this release.
# Internal remarks are reworded; only such text is changed.
"""Checks added by the independent review of the wind analysis (protocol/TPAMI_WIND_ANALYSIS_REVIEW_v01.md).

Parts 1 to 3 come from that review, with their imports adapted: the whole result (records, pooled
table, T strata, bins, covariates, contrasts, pair-cluster bootstrap, control class, cross-domain) is compared with an
independent recomputation (scripts/tpami_wind_bruteforce_v01.py), with and without nonfinite jobs, and analyze() is run end
to end in the test mode. Part 4 uses the edits of the world files made in that review as test cases: which edits the input checks
of the analysis refuse when the hashes of the manifest are updated with the edit (pins off, test mode).
"""
import io, json, shutil
from pathlib import Path

import numpy as np
import pytest

from test_analyze_tpami_wind_v01 import (env, station_module_is_as_it_was, dom, W, analysis, synth, FAMILY, MASTER, write_session,   # noqa: F401
                                         AW, D, M, X, TP, A, REHEARSAL, sha)
import tpami_wind_bruteforce_v01 as bf

# ---------------------------------------------------------------- part 1: the whole result against the recomputation

FLAG, LOW = 'scaled_mae_flag_masked', 'scaled_mae_lowinfo_masked'
METRICS = ('scaled_mae', 'mae', 'scaled_mae_lag1', FLAG, LOW)
PERIODS = ('pre', 'post_near', 'post_far')
BINS = ('r<0.3', '0.3<=r<0.6', 'r>=0.6')
TER = ('lower_third', 'middle_third', 'upper_third')


class Inputs:
    """World inputs read straight from the files (independent of AW.world_inputs)."""
    def __init__(self, worlds_dir, acq_dir):
        self.worlds = [f'world_{i:02d}' for i in range(1, 9)]
        self.wloc = {w: i for i, w in enumerate(self.worlds)}
        with np.load(acq_dir / 'daily.npz', allow_pickle=False) as z:
            stations, first, count, mean = [str(s) for s in z['stations']], str(z['first_day']), z['count'], z['mean']
        from datetime import date, timedelta
        d0 = date.fromisoformat(first)
        row = {s: i for i, s in enumerate(stations)}
        passed = json.loads((acq_dir / 'passed_pairs.json').read_text())
        ranked = sorted(passed, key=lambda p: (p['r'], p['order']))
        P = len(ranked)
        self.sizes = [(s + 1) * P // 4 - s * P // 4 for s in range(4)]
        self.rank = {tuple(p['pair']): g for g, p in enumerate(ranked)}
        self.rank_stratum = {}
        for s in range(4):
            for g in range(s * P // 4, (s + 1) * P // 4):
                self.rank_stratum[g] = s
        self.P = P
        self.w = {}
        for w in self.worlds:
            meta = json.loads((worlds_dir / w / 'world_metadata.json').read_text())
            with np.load(worlds_dir / w / 'evaluation.npz') as z:
                ev = {k: z[k].copy() for k in z.files}
            with np.load(worlds_dir / w / 'target_flags.npz') as z:
                flags = np.stack([z[p + '_target'] for p in PERIODS])
            a, b = (date.fromisoformat(x) for x in meta['scale_window'])
            c0, c1 = (a - d0).days, (b - d0).days + 1
            units = meta['units']
            shared = np.stack([mean[row[u['station']], c0:c1] for u in units]).astype(np.float64)
            assert shared.shape == (64, 128) and np.isfinite(shared).all()
            x = shared.copy()
            pos = np.arange(128) % 7
            for k in range(7):
                x[:, pos == k] -= x[:, pos == k].mean(axis=1, keepdims=True)
            dx = np.diff(x, axis=1)
            R = np.corrcoef(dx)
            pair_rank = np.array([self.rank[(units[2 * (u // 2)]['station'], units[2 * (u // 2) + 1]['station'])] for u in range(64)])
            assert all(self.rank_stratum[int(pair_rank[u])] == units[u]['stratum'] for u in range(64))
            low = np.array([[len(set(ev[p + '_target'][u].tolist())) < 4 for u in range(64)] for p in PERIODS])
            self.w[w] = dict(ev=ev, targets=np.stack([ev[p + '_target'] for p in PERIODS]), flags=flags, R=R, pair_rank=pair_rank,
                             cls=np.array(meta['probe_control_class']), masks={p: np.asarray(v) for p, v in TP.masks(MASTER, self.wloc[w]).items()},
                             low=low, meta=meta, shared=shared, sim=[float(R[2 * p, 2 * p + 1]) for p in range(32)])

    def losses(self, drop=()):
        L = {}
        for w in self.worlds:
            x = self.w[w]
            L[w] = {}
            for m in ('F',) + TP.POLICIES:
                if (w, m) in drop:
                    continue
                med = synth(w, m, x)          # synth reads only targets and masks
                base = bf.scaled_mae(med, x['targets'], x['ev']['scale_lag7_fixed_pre_context'])
                lowm = base.copy(); lowm[x['low']] = np.nan
                L[w][m] = {'scaled_mae': base, 'mae': np.abs(med.astype(np.float64) - x['targets'].astype(np.float64)).mean(axis=2),
                           'scaled_mae_lag1': bf.scaled_mae(med, x['targets'], x['ev']['scale_lag1_fixed_pre_context']),
                           FLAG: bf.scaled_mae(med, x['targets'], x['ev']['scale_lag7_fixed_pre_context'], x['flags']), LOW: lowm}
        return L

    def keep(self, w, metric):
        if metric == FLAG:
            return ~self.w[w]['flags'].all(axis=2)
        if metric == LOW:
            return ~self.w[w]['low']
        return np.ones((3, 64), bool)


@pytest.fixture(scope='module')
def I(env):
    return Inputs(env['worlds'], env['acq'])


WORST = {}


def close(a, b, tol=1e-11):
    if a is None or b is None:
        return a is None and (b is None or not np.isfinite(b))
    rel = abs(a - b) / max(1.0, abs(b))
    key = 'slope' if tol > 1e-10 else 'other'
    WORST[key] = max(WORST.get(key, 0.0), rel)
    WORST['n_' + key] = WORST.get('n_' + key, 0) + 1
    return rel <= tol


def same(summary, point, draws, tag, tol=1e-11):
    iv, dropped = bf.interval(draws)
    assert close(summary['point'], point, tol), (tag, summary['point'], point)
    assert (summary['interval'] is None) == (iv is None), tag
    if iv is not None:
        assert all(close(x, y, tol) for x, y in zip(summary['interval'], iv)), (tag, summary['interval'], iv)
    assert summary['draws_dropped'] == dropped, (tag, summary['draws_dropped'], dropped)


def mult(idx, n=8):
    return np.stack([(idx == i).sum(axis=1) for i in range(n)], axis=1).astype(np.float64)


def check_everything(result, keep, I, drop=()):
    L = I.losses(drop)
    worlds, wloc = I.worlds, I.wloc
    idx = bf.main_index(MASTER)
    MU = mult(idx)
    n_checked = 0
    tau_T = {}
    pooled_draws, pooled_points = {}, {}
    for metric in METRICS:
        recs = bf.world_table(L, worlds, wloc, {w: I.w[w]['masks'] for w in worlds}, lambda w: I.keep(w, metric), metric)
        pooled_draws[metric], pooled_points[metric] = {}, {}
        for g in bf.GROUPS:
            pooled_draws[metric][g], pooled_points[metric][g] = {}, {}
            for q in bf.MEANS:
                if g in bf.HALF + ('half_pooled',) and q in ('sigma_far', 'sib_minus_far'):
                    continue
                vals = bf.columns(recs, worlds, wloc, g, 'overall', q)
                pooled_draws[metric][g][q] = bf.pool_draws(vals, idx)
                pooled_points[metric][g][q] = bf.pool(vals, range(8))
            for name, (a, b) in bf.RATIOS.items():
                if a in pooled_draws[metric][g]:
                    pooled_draws[metric][g][name] = bf.ratio(pooled_draws[metric][g][a], pooled_draws[metric][g][b])
                    pa, pb = pooled_points[metric][g][a], pooled_points[metric][g][b]
                    pooled_points[metric][g][name] = pa / pb if np.isfinite(pa) and np.isfinite(pb) and pb != 0 else np.nan
        # ---- T unexposed strata
        s = np.zeros((8, 4)); c = np.zeros((8, 4)); excl = []
        for i, w in enumerate(worlds):
            if 'T' not in L[w] or 'C' not in L[w]:
                excl.append(w); continue
            delta = L[w]['T'][metric][0] - L[w]['C'][metric][0]
            kp = I.keep(w, metric)[0]
            for k in range(4):
                if k not in bf.t_strata(wloc[w]):
                    m = (bf.LAYOUT == k) & kp
                    if m.any():
                        s[i, k] = delta[m].mean(); c[i, k] = 1
        with np.errstate(invalid='ignore', divide='ignore'):
            pt = (s.sum(0) / c.sum(0)).mean() if (c.sum(0) > 0).all() else np.nan
            dr = ((MU @ s) / (MU @ c))
        dr[(MU @ c) == 0] = np.nan
        dr = dr.mean(axis=1)
        t = result['T_unexposed_strata'][metric]['all']
        assert t['worlds_excluded_nonfinite'] == excl
        same(t['mean_change_unexposed_strata'], pt, dr, ('Tun', metric))
        tp = pooled_points[metric]['T']['tau']
        same(t['ratio_to_tau_T'], pt / tp if np.isfinite(pt) and np.isfinite(tp) and tp != 0 else np.nan, bf.ratio(dr, pooled_draws[metric]['T']['tau']), ('Tun ratio', metric))
        n_checked += 2
        # ---- contrasts
        con = result['saturation_contrasts'][metric]['all']
        expected = ([(f'lambda_sib[{p}]-lambda_sib[half_pooled]', ('lambda_sib', p), ('lambda_sib', 'half_pooled')) for p in ('Q', 'L', 'S', 'T')]
                    + [(f'lambda_far[{p}]-lambda_far[Q]', ('lambda_far', p), ('lambda_far', 'Q')) for p in ('L', 'S', 'T')]
                    + [(f'lambda_T_near[{g}]-lambda_T_far[{g}]', ('lambda_T_near', g), ('lambda_T_far', g)) for g in bf.GROUPS])
        assert set(con) == {e[0] for e in expected}
        for name, (qa, ga), (qb, gb) in expected:
            pa, pb = pooled_points[metric][ga][qa], pooled_points[metric][gb][qb]
            same(con[name], pa - pb, pooled_draws[metric][ga][qa] - pooled_draws[metric][gb][qb], ('contrast', metric, name))
            n_checked += 1
        # ---- bins and covariates
        for pol in bf.TREATED:
            rep = result['bins'][metric][pol]['all']
            assert 'distance_covariate' not in rep
            sim_s = np.zeros((8, 3, 3)); sim_c = np.zeros((8, 3, 3))
            fx_s = np.zeros((8, 3)); fx_c = np.zeros((8, 3)); te_s = np.zeros((8, 3)); te_c = np.zeros((8, 3))
            cov = {}
            for i, w in enumerate(worlds):
                x = I.w[w]
                z = x['masks'][pol]
                scope = bf.t_strata(wloc[w]) if pol == 'T' else (0, 1, 2, 3)
                cov[w] = []
                for u in range(64):
                    if bf.LAYOUT[u] in scope and z[u] == 0 and z[u ^ 1] == 0:
                        cov[w].append((u, max(float(x['R'][u, j]) for j in range(64) if z[j] == 1 and j != (u ^ 1))))
            allv = [r for w in worlds for _, r in cov[w]]
            edges = [float(e) for e in np.quantile(allv, [1 / 3, 2 / 3])] if allv else None
            bi = lambda r, e=(0.3, 0.6): 0 if r < e[0] else (1 if r < e[1] else 2)
            excl = []
            moments = []
            for i, w in enumerate(worlds):
                x = I.w[w]
                if not all(m in L[w] for m in ('C', pol)):
                    excl.append(w); moments.append(None); continue
                z = x['masks'][pol]
                delta = L[w][pol][metric][0] - L[w]['C'][metric][0]
                kp = I.keep(w, metric)[0]
                scope = bf.t_strata(wloc[w]) if pol == 'T' else (0, 1, 2, 3)
                for u in range(64):
                    if bf.LAYOUT[u] in scope and kp[u]:
                        b = bi(x['sim'][u // 2])
                        g = 0 if z[u] == 1 else (1 if z[u ^ 1] == 1 else 2)
                        sim_s[i, b, g] += delta[u]; sim_c[i, b, g] += 1
                rr, dd = [], []
                for u, r in cov[w]:
                    if not kp[u]:
                        continue
                    fx_s[i, bi(r)] += delta[u]; fx_c[i, bi(r)] += 1
                    if edges is not None:
                        te_s[i, bi(r, edges)] += delta[u]; te_c[i, bi(r, edges)] += 1
                    rr.append(r); dd.append(float(delta[u]))
                moments.append((np.array(rr), np.array(dd)))
            assert rep['worlds_excluded_nonfinite'] == excl
            def um(s_, c_):
                S_, C_ = s_.reshape(8, -1), c_.reshape(8, -1)
                with np.errstate(invalid='ignore', divide='ignore'):
                    p = S_.sum(0) / C_.sum(0); d = (MU @ S_) / (MU @ C_)
                return p.reshape(s_.shape[1:]), d.reshape((-1,) + s_.shape[1:]), C_.sum(0).reshape(s_.shape[1:])
            pm, dm, pc = um(sim_s, sim_c)
            for b, lab in enumerate(BINS):
                row = rep['bins'][lab]
                assert (row['n_exposed'], row['n_sib'], row['n_far']) == tuple(int(v) for v in pc[b]), (metric, pol, lab)
                same(row['tau'], pm[b, 0], dm[:, b, 0], ('bin tau', metric, pol, lab))
                same(row['sigma_sib'], pm[b, 1], dm[:, b, 1], ('bin sib', metric, pol, lab))
                same(row['lambda_sib'], pm[b, 1] / pm[b, 0] if np.isfinite(pm[b, 1]) and np.isfinite(pm[b, 0]) and pm[b, 0] != 0 else np.nan, bf.ratio(dm[:, b, 1], dm[:, b, 0]), ('bin lsib', metric, pol, lab))
                n_checked += 3
                if pol not in bf.HALF:
                    same(row['sigma_far'], pm[b, 2], dm[:, b, 2], ('bin far', metric, pol, lab))
                    same(row['lambda_far'], pm[b, 2] / pm[b, 0] if np.isfinite(pm[b, 2]) and np.isfinite(pm[b, 0]) and pm[b, 0] != 0 else np.nan, bf.ratio(dm[:, b, 2], dm[:, b, 0]), ('bin lfar', metric, pol, lab))
                    same(row['sib_minus_far'], pm[b, 1] - pm[b, 2], dm[:, b, 1] - dm[:, b, 2], ('bin smf', metric, pol, lab))
                    n_checked += 3
                else:
                    assert 'sigma_far' not in row
            if pol in bf.HALF:
                assert 'exposure_mapping_covariate' not in rep
                continue
            cv = rep['exposure_mapping_covariate']
            assert (cv['tertile_edges'] is None) == (edges is None) and (edges is None or np.allclose(cv['tertile_edges'], edges, rtol=0, atol=1e-13))
            tpt, tdr = pooled_points[metric][pol]['tau'], pooled_draws[metric][pol]['tau']
            for kind, s_, c_, labs in (('fixed_bins', fx_s, fx_c, BINS), ('tertiles', te_s, te_c, TER)):
                p, d, cnt = um(s_, c_)
                for b, lab in enumerate(labs):
                    e = cv[kind][lab]
                    assert e['n_far'] == int(cnt[b]), (metric, pol, kind, lab, e['n_far'], cnt[b])
                    same(e['sigma_far'], p[b], d[:, b], ('cov', metric, pol, kind, lab))
                    same(e['sigma_far_over_pooled_tau'], p[b] / tpt if np.isfinite(p[b]) and np.isfinite(tpt) and tpt != 0 else np.nan, bf.ratio(d[:, b], tdr), ('cov/tau', metric, pol, kind, lab))
                    n_checked += 2
            sxy = np.zeros(8); sxx = np.zeros(8)
            for i, mo in enumerate(moments):
                if mo is not None and len(mo[0]):
                    r_, d_ = mo
                    sxy[i] = ((r_ - r_.mean()) * (d_ - d_.mean())).sum(); sxx[i] = ((r_ - r_.mean()) ** 2).sum()
            sp = sxy.sum() / sxx.sum() if sxx.sum() > 0 else np.nan
            with np.errstate(invalid='ignore', divide='ignore'):
                sd = np.where((MU @ sxx) > 0, (MU @ sxy) / (MU @ sxx), np.nan)
            same(cv['within_world_slope']['far_change_per_unit_covariate'], sp, sd, ('slope', metric, pol), tol=1e-8)
            same(cv['within_world_slope']['over_pooled_tau'], sp / tpt if np.isfinite(sp) and np.isfinite(tpt) and tpt != 0 else np.nan, bf.ratio(sd, tdr), ('slope/tau', metric, pol), tol=1e-8)
            n_checked += 2
    # ---- cross-domain primary and DRAWS.npz
    for g in ('Q', 'L', 'S', 'T'):
        for q in ('sib_minus_far', 'sib_minus_far_over_tau'):
            same(result['cross_domain']['primary'][g][q], pooled_points['scaled_mae'][g][q], pooled_draws['scaled_mae'][g][q], ('xd', g, q))
            n_checked += 1
    for metric in METRICS:
        for g in bf.GROUPS:
            assert np.allclose(keep[f'{metric}__{g}__all__tau'], pooled_draws[metric][g]['tau'], rtol=0, atol=1e-12, equal_nan=True)
    for g in bf.GROUPS:
        for q in ('lambda_sib', 'lambda_far', 'recovery_G', 'recovery_T_near', 'recovery_T_far', 'recovery_Theta_near', 'recovery_Theta_far'):
            if q in pooled_draws['scaled_mae'][g]:
                assert np.allclose(keep[f'scaled_mae__{g}__all__{q}'], pooled_draws['scaled_mae'][g][q], rtol=0, atol=1e-10, equal_nan=True), (g, q)
            else:
                assert f'scaled_mae__{g}__all__{q}' not in keep
    return n_checked, pooled_points, pooled_draws, L


def test_everything_main(analysis, I):
    result, rows, keep, sess, b1 = analysis
    n, *_ = check_everything(result, keep, I)
    print('CHECKED main', n, WORST)


def test_everything_nonfinite(env, dom, W, I, tmp_path):
    drop = {('world_02', 'Q'), ('world_05', 'C'), ('world_01', 'T'), ('world_07', 'Z'), ('world_03', 'S')}
    bad = tuple(f'train_{FAMILY}_wind_{w}_{p}' for w, p in drop)
    path, _ = write_session(tmp_path, FAMILY, W, env['design'], dom, nonfinite=bad)
    result, rows, b1, keep = AW.analyze(FAMILY, path)
    n, *_ = check_everything(result, keep, I, drop)
    print('CHECKED nonfinite', n, WORST)


# ---------------------------------------------------------------- part 2: pair-cluster bootstrap and control class

SPG = ('Q', 'L', 'S', 'T', 'half_pooled')


def pair_cluster_brute(I, L, n_scalar=60):
    """All 10,000 draws with an independent vectorised formulation, and n_scalar draws with scalar loops."""
    worlds, wloc = I.worlds, I.wloc
    drawn = bf.pair_draws(MASTER, I.sizes)
    B = len(drawn)
    PW = np.zeros((B, I.P))
    for b, lst in enumerate(drawn):
        for g in lst:
            PW[b, g] += 1
    out = {}
    for group in SPG:
        pols = bf.HALF if group == 'half_pooled' else (group,)
        qs = ('tau', 'sigma_sib') if group == 'half_pooled' else ('tau', 'sigma_sib', 'sigma_far')
        K = 4 if group == 'T' else 1
        num = {q: np.zeros((B, K)) for q in qs}; cnt = {q: np.zeros((B, K)) for q in qs}
        for w in worlds:
            x = I.w[w]
            UW = PW[:, x['pair_rank']]                      # (B, 64) unit weights
            for pol in pols:
                if not all(m in L[w] for m in ('F', 'C', pol)):
                    continue
                delta = L[w][pol]['scaled_mae'][0] - L[w]['C']['scaled_mae'][0]
                z = x['masks'][pol]
                sel = dict(tau=z == 1, sigma_sib=(z == 0) & (z[bf.TWIN] == 1), sigma_far=(z == 0) & (z[bf.TWIN] == 0))
                scope = bf.t_strata(wloc[w]) if pol == 'T' else (0, 1, 2, 3)
                for q in qs:
                    if any(not (sel[q] & (bf.LAYOUT == k)).any() for k in scope):
                        continue
                    sm = np.zeros(B); sc = np.zeros(B)
                    for k in scope:
                        m = sel[q] & (bf.LAYOUT == k)
                        den = UW[:, m].sum(axis=1)
                        with np.errstate(invalid='ignore', divide='ignore'):
                            mean = (UW[:, m] * delta[m][None, :]).sum(axis=1) / den
                        ok = den > 0
                        if group == 'T':
                            num[q][:, k] += np.where(ok, mean, 0.0); cnt[q][:, k] += ok
                        else:
                            sm += np.where(ok, mean, 0.0); sc += ok
                    if group != 'T':
                        ok = sc > 0
                        with np.errstate(invalid='ignore', divide='ignore'):
                            rec = sm / sc
                        num[q][:, 0] += np.where(ok, rec, 0.0); cnt[q][:, 0] += ok
        res = {}
        for q in qs:
            with np.errstate(invalid='ignore', divide='ignore'):
                col = num[q] / cnt[q]
            col[cnt[q] == 0] = np.nan
            res[q] = col.mean(axis=1)
        res['lambda_sib'] = bf.ratio(res['sigma_sib'], res['tau'])
        if 'sigma_far' in res:
            res['lambda_far'] = bf.ratio(res['sigma_far'], res['tau'])
            res['sib_minus_far_over_tau'] = bf.ratio(res['sigma_sib'] - res['sigma_far'], res['tau'])
        out[group] = res
    # scalar loops for a few draws (fully literal)
    rng = np.random.default_rng(7)
    picks = sorted(set([0, 1, 2, B - 1] + [int(v) for v in rng.integers(0, B, n_scalar)]))
    worst = 0.0
    for b in picks:
        wts = {}
        for g in drawn[b]:
            wts[g] = wts.get(g, 0) + 1
        for group in SPG:
            pols = bf.HALF if group == 'half_pooled' else (group,)
            qs = ('tau', 'sigma_sib') if group == 'half_pooled' else ('tau', 'sigma_sib', 'sigma_far')
            pooled = {}
            for q in qs:
                cols = {}
                for w in worlds:
                    x = I.w[w]
                    for pol in pols:
                        if not all(m in L[w] for m in ('F', 'C', pol)):
                            continue
                        delta = L[w][pol]['scaled_mae'][0] - L[w]['C']['scaled_mae'][0]
                        z = x['masks'][pol]
                        scope = bf.t_strata(wloc[w]) if pol == 'T' else (0, 1, 2, 3)
                        def member(u):
                            if q == 'tau':
                                return z[u] == 1
                            if q == 'sigma_sib':
                                return z[u] == 0 and z[u ^ 1] == 1
                            return z[u] == 0 and z[u ^ 1] == 0
                        if any(not any(member(u) for u in range(64) if u // 16 == k) for k in scope):
                            continue
                        parts = {}
                        for k in scope:
                            sw = sum(wts.get(int(x['pair_rank'][u]), 0) for u in range(64) if u // 16 == k and member(u))
                            if sw > 0:
                                parts[k] = sum(wts.get(int(x['pair_rank'][u]), 0) * delta[u] for u in range(64) if u // 16 == k and member(u)) / sw
                        if group == 'T':
                            for k, v in parts.items():
                                cols.setdefault(k, []).append(v)
                        elif parts:
                            cols.setdefault(0, []).append(sum(parts.values()) / len(parts))
                need = range(4) if group == 'T' else range(1)
                pooled[q] = float(np.mean([np.mean(cols[k]) for k in need])) if all(k in cols for k in need) else np.nan
            for q in qs:
                a, c = pooled[q], out[group][q][b]
                assert (np.isnan(a) and np.isnan(c)) or abs(a - c) < 1e-12, (b, group, q, a, c)
                if not np.isnan(a):
                    worst = max(worst, abs(a - c))
            if 'sigma_far' in pooled:
                a = (pooled['sigma_sib'] - pooled['sigma_far']) / pooled['tau'] if pooled['tau'] != 0 else np.nan
                c = out[group]['sib_minus_far_over_tau'][b]
                assert (np.isnan(a) and np.isnan(c)) or abs(a - c) < 1e-10, (b, group, a, c)
    return out, PW, len(picks), worst


def check_pair_cluster(result, I, L, tag):
    out, PW, n_scalar, worst = pair_cluster_brute(I, L)
    pc = result['pair_cluster_bootstrap']
    assert pc['pairs']['P'] == I.P and pc['pairs']['per_stratum'] == I.sizes
    assert pc['generator']['seed_sequence'] == [MASTER, 42]
    # the script's own draws against the literal generator
    cm = AW.pair_cluster_index(MASTER, I.sizes)
    assert np.array_equal(cm, PW)
    stats = {}
    for group in SPG:
        assert set(pc['quantities'][group]) == set(out[group]), (group, set(pc['quantities'][group]) ^ set(out[group]))
        for q, draws in out[group].items():
            main = result['pooled']['scaled_mae'][group]['overall']['all']['quantities'][q]['point']
            same(pc['quantities'][group][q], main if main is not None else np.nan, draws, ('pc', tag, group, q), tol=1e-11)
            stats[(group, q)] = int((~np.isfinite(draws)).sum())
    print('PAIR-CLUSTER', tag, 'scalar draws', n_scalar, 'worst scalar-vs-vector', worst, 'dropped', {k: v for k, v in stats.items() if v})


def check_control_class(result, I, L, tag):
    cc = result['control_class']
    worlds, wloc = I.worlds, I.wloc
    idx = bf.main_index(MASTER)
    masks = {w: I.w[w]['masks'] for w in worlds}
    recs = {c: bf.world_table(L, worlds, wloc, masks, lambda w, c=c: np.broadcast_to(I.w[w]['cls'] == c, (3, 64)), 'scaled_mae') for c in ('wind', 'solar')}
    n, worst = 0, 0.0
    # sensitivity: every quantity of the main pooled table, every group, every scope
    for group in bf.GROUPS:
        for scope in ('overall', 'stratum_0', 'stratum_1', 'stratum_2', 'stratum_3'):
            theirs = cc['sensitivity']['groups'][group][scope]['quantities']
            draws = {}
            pts = {}
            for q in bf.MEANS:
                if group in bf.HALF + ('half_pooled',) and q in ('sigma_far', 'sib_minus_far'):
                    assert q not in theirs; continue
                vals = bf.columns(recs['wind'], worlds, wloc, group, scope, q)
                pts[q] = bf.pool(vals, range(8)); draws[q] = bf.pool_draws(vals, idx)
                same(theirs[q], pts[q], draws[q], ('sens', tag, group, scope, q)); n += 1
            for name, (a, b) in bf.RATIOS.items():
                if a not in draws:
                    assert name not in theirs; continue
                pt = pts[a] / pts[b] if np.isfinite(pts[a]) and np.isfinite(pts[b]) and pts[b] != 0 else np.nan
                same(theirs[name], pt, bf.ratio(draws[a], draws[b]), ('sens', tag, group, scope, name)); n += 1
        pols = bf.HALF if group == 'half_pooled' else (group,)
        uc = cc['sensitivity']['groups'][group]['unit_counts']
        for pol in pols:
            ne = sum(int(((masks[w][pol] == 1) & (I.w[w]['cls'] == 'wind') & np.isin(bf.LAYOUT, bf.t_strata(wloc[w]) if pol == 'T' else (0, 1, 2, 3))).sum())
                     for w in worlds if all(m in L[w] for m in ('F', 'C', pol)))
            assert uc[pol]['n_exposed'] == ne, (group, pol, uc[pol], ne)
    # contrast
    CQ = ('tau', 'sigma_X', 'sigma_sib', 'sigma_far', 'sigma_T_near', 'sigma_T_far', 'sigma_XT_near', 'sigma_XT_far')
    dropped = {}
    for group in bf.GROUPS:
        theirs = cc['contrast']['groups'][group]
        qs = [q for q in CQ if not (q == 'sigma_far' and group in bf.HALF + ('half_pooled',))]
        assert set(theirs) == set(qs), (group, set(theirs) ^ set(qs))
        for q in qs:
            v = {c: bf.columns(recs[c], worlds, wloc, group, 'overall', q) for c in ('wind', 'solar')}
            p = {c: bf.pool(v[c], range(8)) for c in v}
            d = {c: bf.pool_draws(v[c], idx) for c in v}
            for c in ('wind', 'solar'):
                same(theirs[q][c], p[c], d[c], ('contrast', tag, group, q, c)); n += 1
            same(theirs[q]['wind_minus_solar'], p['wind'] - p['solar'], d['wind'] - d['solar'], ('contrast diff', tag, group, q)); n += 1
            if theirs[q]['wind_minus_solar']['draws_dropped']:
                dropped[(group, q)] = (theirs[q]['wind_minus_solar']['draws_dropped'], theirs[q]['wind']['draws_dropped'], theirs[q]['solar']['draws_dropped'], theirs[q]['wind_minus_solar']['point'])
    for w in worlds:
        units = cc['counts'][w]['units']
        for c in ('wind', 'solar'):
            assert units[c] == [int(((I.w[w]['cls'] == c) & (bf.LAYOUT == k)).sum()) for k in range(4)]
    print('CONTROL-CLASS', tag, 'checked', n, 'contrast draws dropped (diff, wind, solar, point):', dropped)


def test_pair_cluster_and_control_class_main(analysis, I):
    result, rows, keep, sess, b1 = analysis
    L = I.losses()
    check_pair_cluster(result, I, L, 'main')
    check_control_class(result, I, L, 'main')
    print('WORST main', WORST)


def test_pair_cluster_and_control_class_nonfinite(env, dom, W, I, tmp_path):
    drop = {('world_02', 'Q'), ('world_05', 'C'), ('world_01', 'T'), ('world_07', 'Z'), ('world_03', 'S')}
    bad = tuple(f'train_{FAMILY}_wind_{w}_{p}' for w, p in drop)
    path, _ = write_session(tmp_path, FAMILY, W, env['design'], dom, nonfinite=bad)
    result, rows, b1, keep = AW.analyze(FAMILY, path)
    L = I.losses(drop)
    check_pair_cluster(result, I, L, 'nonfinite')
    check_control_class(result, I, L, 'nonfinite')
    print('WORST nonfinite', WORST)


# ---------------------------------------------------------------- part 3: the test mode end to end


def test_test_mode_end_to_end(env, tmp_path, monkeypatch):
    monkeypatch.setattr(X, 'TEST_MODE', True)
    monkeypatch.setattr(AW, 'SHARED_WINDOW', ('2025-08-26', '2025-12-31'))      # the plan's window; the rehearsal uses 2024
    d = M.design()
    dom = AW.domain_inputs(d, REHEARSAL / 'worlds', REHEARSAL / 'acquisition')
    Wt = {w: AW.world_inputs(w, dom) for w in dom['worlds']}
    path, run = write_session(tmp_path, FAMILY, Wt, env['design'], dom)
    AW.domain_inputs(d, REHEARSAL / 'worlds', REHEARSAL / 'acquisition')
    result, rows, b1, keep = AW.analyze(FAMILY, path, worlds_dir=REHEARSAL / 'worlds', acquisition_dir=REHEARSAL / 'acquisition', wiki_dir=env['wiki'] / FAMILY)
    print('status', result['status'], 'test_mode', result['test_mode'], 'pinned', result['worlds']['pinned'], 'mode', result['worlds']['mode'],
          'acq pinned', {k: v['pinned'] for k, v in result['acquisition'].items()}, 'window', result['scale_checks']['shared_window'])
    assert result['status'] == AW.TEST_STATUS and result['test_mode'] is True and result['label'] == AW.LABEL
    root = tmp_path / 'results'
    D.write_outputs(root / FAMILY, result, rows, b1, keep)
    monkeypatch.setattr(X, 'TEST_MODE', False)
    with pytest.raises(RuntimeError, match='Result not usable'):
        AW.family_outputs(FAMILY, root)


# ---------------------------------------------------------------- part 4: edited world files

def save_meta(dst, world, meta, man):
    p = dst / 'worlds' / world / 'world_metadata.json'
    p.write_text(json.dumps(meta))
    man['files'][f'{world}/world_metadata.json'] = sha(p)


def save_ev(dst, world, ev, meta, man):
    p = dst / 'worlds' / world / 'evaluation.npz'
    buf = io.BytesIO(); np.savez(buf, **ev); p.write_bytes(buf.getvalue())
    meta['evaluation_sha256'] = man['files'][f'{world}/evaluation.npz'] = sha(p)


def load(dst, world):
    meta = json.loads((dst / 'worlds' / world / 'world_metadata.json').read_text())
    with np.load(dst / 'worlds' / world / 'evaluation.npz') as z:
        ev = {k: z[k].copy() for k in z.files}
    return meta, ev

def t_scale1(dst, man):
    meta, ev = load(dst, 'world_03')
    ev['scale_lag1_fixed_pre_context'][5] = np.nextafter(ev['scale_lag1_fixed_pre_context'][5], np.float32(np.inf))
    save_ev(dst, 'world_03', ev, meta, man); save_meta(dst, 'world_03', meta, man)

def t_scale7(dst, man):
    meta, ev = load(dst, 'world_06')
    ev['scale_lag7_fixed_pre_context'][0] *= np.float32(1.001)
    save_ev(dst, 'world_06', ev, meta, man); save_meta(dst, 'world_06', meta, man)

def t_prectx1(dst, man):
    meta, ev = load(dst, 'world_01')
    ev['pre_context'][3, 100] += np.float32(0.5)
    save_ev(dst, 'world_01', ev, meta, man); save_meta(dst, 'world_01', meta, man)

def t_prectx4(dst, man):
    meta, ev = load(dst, 'world_04')
    ev['pre_context'][3, 100] += np.float32(0.5)
    save_ev(dst, 'world_04', ev, meta, man); save_meta(dst, 'world_04', meta, man)

def t_target(dst, man):
    meta, ev = load(dst, 'world_04')
    ev['pre_target'][10, 3] += np.float32(0.5)
    save_ev(dst, 'world_04', ev, meta, man); save_meta(dst, 'world_04', meta, man)

def t_order(dst, man):
    meta, ev = load(dst, 'world_02')
    a, b = meta['units'][0]['formation_order'], meta['units'][2]['formation_order']
    for u in (0, 1): meta['units'][u]['formation_order'] = b
    save_meta(dst, 'world_02', meta, man)

def t_swap_pairs(dst, man):
    meta, ev = load(dst, 'world_02')
    u = meta['units']
    for f in ('station', 'region', 'similarity', 'level_correlation', 'similarity_weekday_removed', 'formation_order', 'zero_day_share'):
        for m in (0, 1):
            u[0 + m][f], u[2 + m][f] = u[2 + m][f], u[0 + m][f]
    save_meta(dst, 'world_02', meta, man)

def t_class_pair(dst, man):
    meta, ev = load(dst, 'world_02')
    c = meta['probe_control_class']
    c[8] = c[9] = 'wind' if c[8] == 'solar' else 'solar'
    save_meta(dst, 'world_02', meta, man)

def t_low_unlisted(dst, man):
    meta, ev = load(dst, 'world_05')
    ev['post_far_target'][12] = np.float32(2.0)
    save_ev(dst, 'world_05', ev, meta, man); save_meta(dst, 'world_05', meta, man)

def t_low_dup(dst, man):
    meta, ev = load(dst, 'world_04')
    meta['low_information_targets'].append(dict(meta['low_information_targets'][0]))
    save_meta(dst, 'world_04', meta, man)

def t_pairs_r(dst, man):
    p = json.loads((dst / 'acq/passed_pairs.json').read_text())
    ranked = sorted(p, key=lambda x: (x['r'], x['order']))
    a, b = ranked[1], ranked[2]            # two neighbours inside stratum 0 exchange their r
    a['r'], b['r'] = b['r'], a['r']
    (dst / 'acq/passed_pairs.json').write_text(json.dumps(p))
    man['acquisition']['files']['passed_pairs.json'] = sha(dst / 'acq/passed_pairs.json')

def t_pairs_r_cross(dst, man):
    p = json.loads((dst / 'acq/passed_pairs.json').read_text())
    ranked = sorted(p, key=lambda x: (x['r'], x['order']))
    a, b = ranked[7], ranked[8]            # across the stratum 0 / 1 boundary
    a['r'], b['r'] = b['r'], a['r']
    (dst / 'acq/passed_pairs.json').write_text(json.dumps(p))
    man['acquisition']['files']['passed_pairs.json'] = sha(dst / 'acq/passed_pairs.json')

def t_sim(dst, man):
    meta, ev = load(dst, 'world_02')
    for u in (4, 5): meta['units'][u]['similarity'] = 0.123
    save_meta(dst, 'world_02', meta, man)

def t_window(dst, man):
    for w in [f'world_{i:02d}' for i in range(1, 9)]:
        meta, ev = load(dst, w)
        meta['scale_window'] = ['2024-08-25', '2024-12-30']
        save_meta(dst, w, meta, man)

def t_zero(dst, man):
    meta, ev = load(dst, 'world_02')
    meta['units'][4]['zero_day_share']['train_early_history_eval'] = 0.9
    meta['control_class_by_stratum'][0]['wind_units'] = 16
    save_meta(dst, 'world_02', meta, man)

def t_flags(dst, man):
    p = dst / 'worlds/world_02/target_flags.npz'
    with np.load(p) as z:
        f = {k: z[k].copy() for k in z.files}
    f['pre_target'][:] = True
    buf = io.BytesIO(); np.savez(buf, **f); p.write_bytes(buf.getvalue())
    man['files']['world_02/target_flags.npz'] = sha(p)

def t_layout(dst, man):
    meta, ev = load(dst, 'world_02')
    meta['vacated_units'] = [3]
    save_meta(dst, 'world_02', meta, man)

def t_P(dst, man):
    man['P'] = 32


# edit -> the message of the check that refuses it, or None when no input check fires in the test mode (outside the test
# mode the pins of the manifest, the world metadata and the acquisition files refuse every one of these edits)
EDITS = dict(
    t_P='does not hold the P pairs', t_class_pair='Control class differs from the class of the control fragment', t_layout='another master seed or layout',
    t_low_dup='Low-information targets differ', t_low_unlisted='Low-information targets differ', t_order='not the pair of its rank',
    t_pairs_r='Stratification similarity of pair', t_pairs_r_cross='not the pair of its rank', t_prectx1='pre context of world_01 is not the shared window',
    t_scale1='Stored scales differ', t_scale7='Stored scales differ', t_sim='Stratification similarity of pair', t_swap_pairs='Stored scales differ',
    t_window='Stored scales differ', t_zero='class table of the world metadata differs',
    t_flags=None,                # a consistent edit of the flags: more target days are masked
    t_prectx4=None, t_target=None)   # the context of worlds 02 to 08 and the targets rest on the pins of the manifest and the metadata


@pytest.mark.parametrize('name', sorted(EDITS))
def test_edited_world_files(name, env, tmp_path, monkeypatch):
    monkeypatch.setattr(X, 'TEST_MODE', True)
    dst = tmp_path / 'copy'
    shutil.copytree(REHEARSAL / 'worlds', dst / 'worlds')
    (dst / 'acq').mkdir()
    for n in ('daily.npz', 'passed_pairs.json'):
        shutil.copyfile(REHEARSAL / 'acquisition' / n, dst / 'acq' / n)
    man = json.loads((dst / 'worlds/manifest.json').read_text())
    globals()[name](dst, man)
    (dst / 'worlds/manifest.json').write_text(json.dumps(man))

    def run():
        domain = AW.domain_inputs(M.design(), dst / 'worlds', dst / 'acq')
        return [AW.world_inputs(w, domain)['world'] for w in domain['worlds']]
    try:
        if EDITS[name] is None:
            assert len(run()) == 8
        else:
            with pytest.raises(RuntimeError, match=EDITS[name]):
                run()
    finally:
        monkeypatch.undo()
        AW.domain_inputs(M.design())                          # the loaders point at the pinned worlds of the fixture again
