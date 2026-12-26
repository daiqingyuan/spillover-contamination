"""E5, data check of the prevalence study (post hoc and descriptive; not registered): are the fev-bench Favorita store-sales
series and the SDWPF series at 30 minutes and one day aggregates of corpus series over their test windows? Applies the rules of
protocol/e5_data_check_rules_v01.json (SHA-256 pinned below) to the pinned input files (SHA-256 checked), with fev_windows of
scripts/prevalence_rules_v01.py, the frozen function of the prevalence study. Changes no registered classification.

Usage: python3 scripts/e5_data_check_v01.py   (writes evidence/e5_data_check_v01/RESULT.json once)
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, sys

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import prevalence_rules_v01 as PR  # noqa: E402

RULES = ROOT / 'protocol/e5_data_check_rules_v01.json'
RULES_SHA = 'e445e5f52d791999db2bf0b8c41cfc6d0c7cf6a7dc990a809dd8559ddde931de'
OUT = ROOT / 'evidence/e5_data_check_v01/RESULT.json'
TASKS = {'favorita_stores_1D': (28, 10), 'favorita_stores_1W': (13, 10), 'favorita_stores_1M': (12, 2),
         'kdd_cup_2022_30T': (96, 10), 'kdd_cup_2022_1D': (14, 10)}
DAY = np.timedelta64(1, 'D')
TEN = np.timedelta64(10, 'm')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def agree(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return np.abs(a - b) <= 1e-5 * np.maximum(np.abs(a), np.abs(b)) + 1e-3


def reading(agree_share, covered_share):
    if agree_share is None:
        return 'no covered value'
    if agree_share >= 0.99:
        return 'aggregate over the test windows' if covered_share >= 0.99 else 'aggregate where covered'
    return 'partly' if agree_share >= 0.5 else 'not an aggregate'


def share(k, n):
    return None if n == 0 else k / n


def fev_table(path, target):
    t = pq.read_table(path, columns=['id', 'timestamp', target])
    out = {}
    for i, ts, y in zip(t.column('id').to_pylist(), t.column('timestamp').to_numpy(zero_copy_only=False),
                        t.column(target).to_numpy(zero_copy_only=False)):
        out[i] = (np.asarray(ts, dtype='datetime64[ms]'), np.asarray(y, dtype=np.float64))
    return out


def test_positions(ts, task):
    h, w = TASKS[task]
    return [k for a, b in PR.fev_windows(list(range(len(ts))), h, w) for k in range(a, b + 1)]


def arrow_batches(path):
    with pa.memory_map(str(path)) as src:
        for batch in ipc.open_stream(src):
            yield batch


# ---------------------------------------------------------------- Favorita
def favorita(paths):
    d1 = fev_table(paths['fev-bench favorita_stores 1D'], 'sales')
    stores = pq.read_table(paths['fev-bench favorita_stores 1D'], columns=['id', 'store_nbr'])
    store_of = {i: int(s) for i, s in zip(stores.column('id').to_pylist(), stores.column('store_nbr').to_pylist())}
    test_days = {}
    for i, (ts, _) in d1.items():
        days = ts.astype('datetime64[D]')
        test_days.setdefault(store_of[i], set()).update(days[test_positions(ts, 'favorita_stores_1D')].tolist())
    d0 = min(min(v) for v in test_days.values())
    d_end = max(max(v) for v in test_days.values())
    n = int((np.datetime64(d_end) - np.datetime64(d0)) / DAY) + 1
    A = {s: np.zeros(n) for s in test_days}
    for i, (ts, y) in d1.items():
        idx = ((ts.astype('datetime64[D]') - np.datetime64(d0)) / DAY).astype(int)
        ok = (idx >= 0) & (idx < n) & np.isfinite(y)
        np.add.at(A[store_of[i]], idx[ok], y[ok])
    B = {s: np.zeros(n) for s in test_days}
    C = {s: np.zeros(n, dtype=np.int64) for s in test_days}
    corpus_series = corpus_series_used = 0
    freqs = set()
    for key in ('corpus favorita_sales, shard 1 of 2', 'corpus favorita_sales, shard 2 of 2'):
        for batch in arrow_batches(paths[key]):
            ids = batch.column('item_id').to_pylist()
            starts = batch.column('start').to_numpy(zero_copy_only=False).astype('datetime64[D]')
            freqs.update(batch.column('freq').to_pylist())
            col = batch.column('target')
            offs = col.offsets.to_numpy()
            vals = col.values.to_numpy(zero_copy_only=False).astype(np.float64)
            first = ((starts - np.datetime64(d0)) / DAY).astype(int)
            for r, item in enumerate(ids):
                corpus_series += 1
                s = int(item.split('_')[0])
                if s not in B:
                    continue
                y = vals[offs[r]:offs[r + 1]]
                lo, hi = max(0, -first[r]), min(len(y), n - first[r])
                if lo >= hi:
                    continue
                corpus_series_used += 1
                seg = y[lo:hi]
                pos = np.arange(first[r] + lo, first[r] + hi)
                ok = np.isfinite(seg)
                B[s][pos[ok]] += seg[ok]
                C[s][pos[ok]] += 1
    rows_a, rows_b, covered_total, n_total = [], [], 0, 0
    per_store_r = []
    for s, days in sorted(test_days.items()):
        idx = np.array(sorted(int((np.datetime64(d) - np.datetime64(d0)) / DAY) for d in days))
        n_total += len(idx)
        cov = idx[C[s][idx] > 0]
        covered_total += len(cov)
        rows_a.append(A[s][cov])
        rows_b.append(B[s][cov])
        if len(cov) >= 3 and np.std(A[s][cov]) > 0 and np.std(B[s][cov]) > 0:
            per_store_r.append(float(np.corrcoef(A[s][cov], B[s][cov])[0, 1]))
    a, b = np.concatenate(rows_a), np.concatenate(rows_b)
    ok = agree(a, b)
    ratio = a[b != 0] / b[b != 0]
    ag, cv = share(int(ok.sum()), len(a)), share(covered_total, n_total)
    store_totals = dict(stores=len(test_days), store_days=n_total, covered=covered_total, covered_share=cv, agreeing=int(ok.sum()),
                        agreement_share=ag, ratio_A_over_B=dict(median=float(np.median(ratio)), p05=float(np.quantile(ratio, 0.05)),
                                                                p95=float(np.quantile(ratio, 0.95))) if len(ratio) else None,
                        pearson_r_median_over_stores=float(np.median(per_store_r)) if per_store_r else None,
                        stores_with_r=len(per_store_r), test_days=[str(d0), str(d_end)], corpus_series=corpus_series,
                        corpus_series_overlapping=corpus_series_used, corpus_freq=sorted(freqs), reading=reading(ag, cv))
    within = {}
    for key, task in (('fev-bench favorita_stores 1W', 'favorita_stores_1W'), ('fev-bench favorita_stores 1M', 'favorita_stores_1M')):
        tab = fev_table(paths[key], 'sales')
        counts = {}
        compared = 0
        for i, (ts, y) in tab.items():
            if i not in d1:
                continue
            ts1, y1 = d1[i]
            day1 = {d: v for d, v in zip(ts1.astype('datetime64[D]').tolist(), y1)}
            for k in test_positions(ts, task):
                if not np.isfinite(y[k]):
                    continue
                t = np.datetime64(ts[k], 'D')
                if task.endswith('1W'):
                    bins = {'seven days ending on the timestamp': [t - j * DAY for j in range(6, -1, -1)],
                            'seven days starting on the timestamp': [t + j * DAY for j in range(7)]}
                else:
                    m0 = t.astype('datetime64[M]')
                    bins = {'calendar month': list(np.arange(m0.astype('datetime64[D]'), (m0 + 1).astype('datetime64[D]'), DAY))}
                compared_here = False
                for bname, days in bins.items():
                    v = [day1.get(np.datetime64(d, 'D').tolist()) for d in days]
                    if any(x is None or not np.isfinite(x) for x in v):
                        continue
                    compared_here = True
                    for fname, val in (('sum', float(np.sum(v))), ('mean', float(np.mean(v)))):
                        c = counts.setdefault((fname, bname), [0, 0])
                        c[1] += 1
                        c[0] += bool(agree(y[k], val))
                compared += compared_here
        best = max(counts.items(), key=lambda kv: (kv[1][0], -kv[1][1])) if counts else None
        within[task] = dict(test_values_compared=compared,
                            candidates={f'{f}, {b}': dict(agreeing=v[0], compared=v[1], share=share(v[0], v[1])) for (f, b), v in counts.items()},
                            best=None if best is None else dict(candidate=f'{best[0][0]}, {best[0][1]}', share=share(*best[1])))
    return dict(series_1D=len(d1), store_totals=store_totals, weekly_monthly_within_fev=within,
                family_level='not checked: the item catalogue (item to family) is in neither the corpus copy nor the benchmark')


# ---------------------------------------------------------------- SDWPF
def sdwpf(paths):
    corpus = {}
    freqs = set()
    for batch in arrow_batches(paths['corpus kdd2022']):
        ids = batch.column('item_id').to_pylist()
        starts = batch.column('start').to_numpy(zero_copy_only=False).astype('datetime64[m]')
        freqs.update(batch.column('freq').to_pylist())
        col = batch.column('target')
        offs = col.offsets.to_numpy()
        vals = col.values.to_numpy(zero_copy_only=False).astype(np.float64)
        for r, i in enumerate(ids):
            corpus[i] = (starts[r], vals[offs[r]:offs[r + 1]])
    f10 = fev_table(paths['fev-bench kdd_cup_2022 10T'], 'Patv')
    same = common = 0
    for i, (ts, y) in f10.items():
        if i not in corpus:
            continue
        s0, v = corpus[i]
        g = ((ts.astype('datetime64[m]') - s0) / TEN)
        gi = g.astype(int)
        ok = (g == gi) & (gi >= 0) & (gi < len(v))
        both = ok.copy()
        both[ok] = np.isfinite(y[ok]) & np.isfinite(v[gi[ok]])
        common += int(both.sum())
        same += int(agree(y[both], v[gi[both]]).sum())
    identity = dict(turbines_fev=len(f10), turbines_corpus=len(corpus), matched_ids=len(set(f10) & set(corpus)), common_values=common,
                    agreeing=same, agreement_share=share(same, common), corpus_freq=sorted(freqs))
    out = dict(identity_10T=identity)
    for key, task, d in (('fev-bench kdd_cup_2022 30T', 'kdd_cup_2022_30T', 3), ('fev-bench kdd_cup_2022 1D', 'kdd_cup_2022_1D', 144)):
        tab = fev_table(paths[key], 'Patv')
        counts, total, full = {}, 0, {}
        for i, (ts, y) in tab.items():
            if i not in corpus:
                continue
            s0, v = corpus[i]
            fin = np.isfinite(v)
            cs = np.concatenate([[0.0], np.cumsum(np.where(fin, v, 0.0))])
            cn = np.concatenate([[0], np.cumsum(fin)])
            for k in test_positions(ts, task):
                if not np.isfinite(y[k]):
                    continue
                total += 1
                g = (np.datetime64(ts[k], 'm') - s0) / TEN
                if g != int(g):
                    continue
                g = int(g)
                for bname, (lo, hi) in (('[t, t + d)', (g, g + d)), ('(t - d, t]', (g - d + 1, g + 1))):
                    lo_c, hi_c = max(lo, 0), min(hi, len(v))
                    nf = int(cn[hi_c] - cn[lo_c]) if hi_c > lo_c else 0
                    if nf == 0:
                        continue
                    ssum = float(cs[hi_c] - cs[lo_c])
                    for fname, val in (('mean', ssum / nf), ('sum', ssum)):
                        c = counts.setdefault((fname, bname), [0, 0])
                        c[1] += 1
                        hit = bool(agree(y[k], val))
                        c[0] += hit
                        fl = full.setdefault((fname, bname), [0, 0])
                        fl[0] += int(nf == d and lo >= 0 and hi <= len(v))
                        fl[1] += 1
        best = max(counts.items(), key=lambda kv: (kv[1][0], -kv[1][1])) if counts else None
        bshare = share(*best[1]) if best else None
        cov = share(best[1][1], total) if best else None
        out[task] = dict(turbines=len(tab), test_values=total,
                         candidates={f'{f}, {b}': dict(agreeing=v[0], covered=v[1], share=share(v[0], v[1])) for (f, b), v in counts.items()},
                         best=None if best is None else dict(candidate=f'{best[0][0]}, {best[0][1]}', agreement_share=bshare, covered_share=cov,
                                                             complete_bins_share=share(*full[best[0]])),
                         reading=reading(bshare, cov if cov is not None else 0.0))
    return out


def main():
    assert not OUT.exists(), 'output exists'
    rules = json.loads(RULES.read_text(encoding='utf-8'))
    assert sha(RULES) == RULES_SHA, 'rules differ from the version this script was written for'
    paths = {}
    for x in rules['inputs']:
        p = ROOT / x['path']
        assert sha(p) == x['sha256'], f'input differs from its pinned SHA-256: {x["path"]}'
        paths[x['role']] = p
    fav, sd = favorita(paths), sdwpf(paths)
    rec = dict(result_id='e5_data_check_v01', role='post hoc, descriptive; changes no registered classification',
               created_utc=datetime.now(timezone.utc).isoformat(), rules=str(RULES.relative_to(ROOT)), rules_sha256=RULES_SHA,
               script_sha256=sha(Path(__file__)), inputs={x['role']: x['sha256'] for x in rules['inputs']}, favorita=fav, sdwpf=sd)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rec, indent=1) + '\n', encoding='utf-8')
    print(json.dumps({'favorita': {k: v for k, v in fav.items()}, 'sdwpf': sd}, indent=1)[:6000])


if __name__ == '__main__':
    main()
