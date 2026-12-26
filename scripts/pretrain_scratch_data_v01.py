"""Data of the from-scratch pretraining control: base corpus, world material, batch assembly, pilot rule. Draft, not frozen
(protocol/PRETRAIN_SCRATCH_DESIGN_DRAFT_v04.md).

Base corpus: the usable series of the files of the corpus plan, in plan order (real configurations by name, their files by
name, rows in file order; then the synthetic files). A series is usable when, as float32, it has at least CONTEXT + HORIZON
values and all are finite. A file digest is the SHA-256 over the usable series of a file (each: its length as int64, then its
float32 values); the corpus digest is the SHA-256 over the file digests in plan order. It identifies what a session trains on.

A base window is eligible when its context is not constant (its first CONTEXT values are not all equal): the model divides by
the standard deviation of the context and uses 1e-5 when that is zero, so a constant context followed by other values gives a
loss larger by many orders of magnitude. Ineligible windows are drawn again by the plan (pretrain_scratch_v01.slot_plan).

World material: item i of a world belongs to unit i. Its exposure window is the unit's own pre window (context and target, the
probe-slot window of the main grid); its first sham window is the probe-slot window of the world's control policy C (a reserve
page); its second sham window is the first sham window of the partner world (other reserve pages; PARTNER).

The pilot rule (design draft v04, section 4.3) is evaluated by pilot_choice.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

import pretrain_scratch_v01 as S

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / 'protocol/PRETRAIN_SCRATCH_CORPUS_PLAN_DRAFT_v01.json'
RAW = ROOT / 'data/pretrain_scratch_v01/raw'
NEED = S.CONTEXT + S.HORIZON
PILOT_WORLDS = ('world_01', 'world_02')
CONFIRMATORY_WORLDS = tuple(f'world_{i:02d}' for i in range(9, 17))
PARTNER = {'world_01': 'world_02', 'world_02': 'world_01',
           **{w: CONFIRMATORY_WORLDS[(i + 1) % 8] for i, w in enumerate(CONFIRMATORY_WORLDS)}}
PERIODS = ('pre', 'post_near', 'post_far')
PILOT_KEY, PILOT_DRAWS = (20261121, 4), 10000     # unit bootstrap of the pilot rule
STRENGTH_FACTOR = 10.0                            # exposure effect against the half-width of the placebo interval

require = S.require


# ---------------------------------------------------------------- base corpus

def corpus_files(plan):
    out = [('real', r['config'], r['columns'][0], f) for r in plan['real'] for f in r['files']]
    return out + [('synthetic', plan['synthetic']['config'], plan['synthetic']['columns'][0], f) for f in plan['synthetic']['files']]


def usable_series(path, column):
    """The usable series of one file, as float32 arrays in row order, and the number of rows read."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    out, rows = [], 0
    for batch in pq.ParquetFile(path).iter_batches(columns=[column], batch_size=512):
        col = batch.column(0)
        require(pa.types.is_list(col.type) or pa.types.is_large_list(col.type), f'{column} is not a list column')
        require(col.null_count == 0, 'A series is null')
        offsets = col.offsets.to_numpy()
        values = col.values.to_numpy(zero_copy_only=False)
        rows += len(col)
        for a, b in zip(offsets[:-1], offsets[1:]):
            if b - a >= NEED:
                with np.errstate(over='ignore'):
                    s = np.asarray(values[a:b], dtype=np.float32)
                if np.isfinite(s).all():
                    out.append(s)
    return out, rows


def load_corpus(plan_path=PLAN, raw=RAW, check_files=True):
    """dict(values, offsets, weights, counts, digest): all usable series end to end, and the sampling weight of each series
    (real series share REAL of the draws equally among them, synthetic series share the rest)."""
    plan = json.loads(Path(plan_path).read_text(encoding='utf-8'))
    parts, lengths, kinds, counts, digests = [], [], [], {}, []
    for kind, config, column, f in corpus_files(plan):
        path = Path(raw) / f['path']
        if check_files:
            require(path.stat().st_size == f['bytes'] and file_sha(path) == f['sha256'], f"{f['path']} differs from the plan")
        series, rows = usable_series(path, column)
        c = counts.setdefault(config, dict(kind=kind, series=0, usable=0))
        c['series'] += rows
        c['usable'] += len(series)
        digests.append(series_digest(series))
        lengths.extend(len(s) for s in series)
        parts.extend(series)
        kinds.extend([kind] * len(series))
    kinds = np.array(kinds)
    n_real, n_syn = int((kinds == 'real').sum()), int((kinds == 'synthetic').sum())
    require(n_real > 0 and n_syn > 0, 'The corpus needs real and synthetic series')
    weights = np.where(kinds == 'real', plan['shares']['real'] / n_real, plan['shares']['synthetic'] / n_syn)
    offsets = np.concatenate([[0], np.cumsum(np.asarray(lengths, dtype=np.int64))])
    values = np.concatenate(parts)
    del parts
    return dict(values=values, offsets=offsets, weights=weights, runs=constant_runs(values, offsets), counts=counts, real=n_real, synthetic=n_syn,
                digest=combined_digest(digests), plan_sha256=hashlib.sha256(Path(plan_path).read_bytes()).hexdigest())


def series_digest(series):
    h = hashlib.sha256()
    for s in series:
        h.update(np.int64(len(s)).tobytes())
        h.update(s.tobytes())
    return h.hexdigest()


def combined_digest(file_digests):
    return hashlib.sha256(''.join(file_digests).encode('ascii')).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 23), b''):
            h.update(block)
    return h.hexdigest()


def corpus_digest(plan_path=PLAN, raw=RAW, cache=None, seconds=None):
    """The digest and counts of load_corpus without keeping the series in memory. `cache` (a JSON-lines file) keeps the result
    of every finished file so that an interrupted run continues; `seconds` stops the run after about that long (returns None)."""
    import time
    plan = json.loads(Path(plan_path).read_text(encoding='utf-8'))
    done = {}
    if cache is not None and Path(cache).exists():
        done = {r['sha256']: r for r in map(json.loads, Path(cache).read_text().splitlines())}
    deadline = None if seconds is None else time.monotonic() + seconds
    rows = []
    for kind, config, column, f in corpus_files(plan):
        if f['sha256'] not in done:
            if deadline is not None and time.monotonic() >= deadline:
                return None
            series = usable_series(Path(raw) / f['path'], column)[0]
            done[f['sha256']] = dict(sha256=f['sha256'], path=f['path'], kind=kind, digest=series_digest(series), usable=len(series),
                                     values=int(sum(len(s) for s in series)))
            if cache is not None:
                with open(cache, 'a') as out:
                    out.write(json.dumps(done[f['sha256']]) + '\n')
        rows.append(done[f['sha256']])
    count = lambda kind, key: int(sum(r[key] for r in rows if r['kind'] == kind))
    return dict(digest=combined_digest([r['digest'] for r in rows]), real=count('real', 'usable'), synthetic=count('synthetic', 'usable'),
                values=count('real', 'values') + count('synthetic', 'values'))


def constant_runs(values, offsets, cap=255, chunk=1 << 22):
    """uint8 per position: the number of consecutive equal values starting there within its series, at most `cap`."""
    n = len(values)
    out = np.empty(n, dtype=np.uint8)
    ends = np.asarray(offsets[1:], dtype=np.int64) - 1                      # last position of every series
    none = np.int64(1) << 60
    for hi in range(n, 0, -chunk):                                         # blocks from the end, so the block after is known
        lo = max(0, hi - chunk)
        v = values[lo:hi]
        brk = np.empty(hi - lo, dtype=bool)                                  # True where a run ends at this position
        brk[:-1] = v[:-1] != v[1:]
        brk[-1] = hi == n or values[hi] != v[-1]
        brk[ends[(ends >= lo) & (ends < hi)] - lo] = True
        pos = np.arange(lo, hi, dtype=np.int64)
        nxt = np.minimum.accumulate(np.where(brk, pos, none)[::-1])[::-1]
        run = np.where(nxt < none, nxt - pos + 1, (hi - pos) + (int(out[hi]) if hi < n else 0))
        out[lo:hi] = np.minimum(run, cap)
    return out


def eligible_windows(corpus):
    """The eligibility test of the plan: the context of a base window is not constant."""
    runs, offsets = corpus['runs'], corpus['offsets']
    return lambda series, starts: runs[offsets[series] + starts] < S.CONTEXT


class SeriesView:
    """The corpus as a sequence of series (views into the value array), for the reference batch assembly."""

    def __init__(self, values, offsets):
        self.values, self.offsets = values, offsets

    def __len__(self):
        return len(self.offsets) - 1

    def __getitem__(self, i):
        return self.values[self.offsets[i]:self.offsets[i + 1]]


def fast_batch(step, plan, values, offsets, material, by_step):
    """The batch of pretrain_scratch_v01.batch_at, assembled with one indexed read."""
    base = plan['base'][step]
    first = offsets[base[:, 0]] + base[:, 1]
    require(bool((base[:, 1] >= 0).all() and (first + NEED <= offsets[base[:, 0] + 1]).all()), 'Base window out of range')
    windows = values[first[:, None] + np.arange(NEED)]
    for slot, item in by_step.get(int(step), ()):
        windows[slot] = material[item]
    return windows[:, :S.CONTEXT], windows[:, S.CONTEXT:]


def step_digest(ctx, tgt):
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(ctx, dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(tgt, dtype=np.float32).tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------- world material

def _probe(files, policy):
    import run_tpami_main_wiki_v01 as M
    for name, (path, digest) in files[policy].items():
        require(M.file_sha(path) == digest, f'{policy}/{name} changed')
    with np.load(files[policy]['train.npz'][0], allow_pickle=False) as z:
        frag = z['fragments'].astype(np.float32)
    sched = json.loads(Path(files[policy]['schedule.json'][0]).read_text())
    ids = [i for i, k in enumerate(sched['fragment_kinds']) if k == 'probe_slot']
    require(sched['policy'] == policy and len(ids) == 64 and frag.shape[1] == NEED, 'Unexpected probe slots')
    return frag[ids], np.asarray(sched['probe_slot_exposed'], dtype=np.int64)


def load_world(world):
    """Material and evaluation arrays of one main-grid world, read from the files pinned by the frozen main-grid design."""
    import run_tpami_main_wiki_v01 as M
    r = M.resolve(world)
    path, digest = r['evaluation']
    require(M.file_sha(path) == digest, 'Evaluation arrays changed: ' + world)
    with np.load(path, allow_pickle=False) as z:
        ev = {k: z[k] for k in z.files}
    sham, none = _probe(r['files'], 'C')
    q_frag, mask = _probe(r['files'], 'Q')
    exposed = np.concatenate([ev['pre_context'], ev['pre_target']], axis=1).astype(np.float32)
    require(not none.any() and set(np.unique(mask)) == {0, 1} and int(mask.sum()) == 16, 'Unexpected exposure of C or Q')
    require(all(mask[2 * p] + mask[2 * p + 1] <= 1 for p in range(32)) and [int(mask[16 * k:16 * k + 16].sum()) for k in range(4)] == [4] * 4,
            'Q exposes one member of four pairs in every stratum')
    require(np.array_equal(q_frag[mask == 1], exposed[mask == 1]) and np.array_equal(q_frag[mask == 0], sham[mask == 0]),
            'Probe slots of Q are not the own windows of its exposed units')
    out = dict(world=world, training_seed=int(r['training_seed']), mask=mask, exposed=exposed, sham=sham,
               contexts=np.stack([ev[p + '_context'] for p in PERIODS]).astype(np.float32),
               targets=np.stack([ev[p + '_target'] for p in PERIODS]).astype(np.float64),
               scale=ev['scale_lag7_fixed_pre_context'].astype(np.float64), evaluation_sha256=digest)
    require(out['contexts'].shape == (3, 64, S.CONTEXT) and out['targets'].shape == (3, 64, S.HORIZON) and out['scale'].shape == (64,), 'Evaluation arrays malformed')
    require(all(np.isfinite(out[k]).all() for k in ('exposed', 'sham', 'contexts', 'targets', 'scale')) and (out['scale'] > 0).all(), 'Non-finite world arrays')
    varies = lambda a: bool((a.max(axis=-1) > a.min(axis=-1)).all())
    require(varies(out['exposed'][:, :S.CONTEXT]) and varies(out['sham'][:, :S.CONTEXT]) and varies(out['contexts']), 'A context of the world is constant')
    return out


def world_material(world, loader=load_world):
    """load_world plus the second sham windows: the first sham windows of the partner world."""
    w, partner = loader(world), loader(PARTNER[world])
    w['sham2'], w['partner'] = partner['sham'].copy(), PARTNER[world]
    rows = lambda a: {r.tobytes() for r in a}
    require(not (rows(w['sham2']) & (rows(w['sham']) | rows(w['exposed']))), 'The second sham windows repeat windows of the world')
    return w


def unit_losses(forecasts, w):
    """Scaled MAE [3, 64] of median forecasts [3, 64, HORIZON] (periods pre, post_near, post_far), the unit loss of the main grid."""
    f = np.asarray(forecasts, dtype=np.float64)
    require(f.shape == w['targets'].shape, 'Forecast shape')
    return np.stack([S.scaled_mae(f[t], w['targets'][t], w['scale']) for t in range(3)])


# ---------------------------------------------------------------- pilot rule

def pilot_choice(worlds, draws=PILOT_DRAWS, key=PILOT_KEY):
    """The conditions of the pilot rule for one number of repeats. `worlds`: one dict per pilot world with the pre-period
    unit losses C, Q, C2 [64], the seasonal-naive losses naive [64] and the mask. Pooled effects are means over worlds of the
    mean over the world's exposed units; intervals resample the exposed units within each world."""
    require(len(worlds) >= 1, 'No pilot world')
    eff, plc, control, baseline = [], [], [], []
    for w in worlds:
        m = S.validated_mask(w['mask'], len(w['C']))
        c, q, c2, naive = (np.asarray(w[k], dtype=np.float64) for k in ('C', 'Q', 'C2', 'naive'))
        require(all(a.shape == (len(m),) and np.isfinite(a).all() for a in (c, q, c2, naive)), 'Unit losses malformed')
        eff.append((q - c)[m])
        plc.append((c2 - c)[m])
        control.append(float(c.mean()))
        baseline.append(float(naive.mean()))
    rng = np.random.default_rng(np.random.SeedSequence(list(key)))
    idx = [rng.integers(0, len(e), size=(draws, len(e))) for e in eff]
    pooled = lambda parts: float(np.mean([p.mean() for p in parts]))
    boot = lambda parts: np.mean([p[i].mean(axis=1) for p, i in zip(parts, idx)], axis=0)
    interval = lambda parts: [float(x) for x in np.quantile(boot(parts), [0.025, 0.975])]
    tau, tau_p, ci, ci_p = pooled(eff), pooled(plc), interval(eff), interval(plc)
    half = (ci_p[1] - ci_p[0]) / 2
    world_effects = [float(e.mean()) for e in eff]
    capable = [m <= (1 + S.COMPETENCE_MARGIN) * n for m, n in zip(control, baseline)]      # per world: at most the margin worse than seasonal naive
    competent = bool(all(capable) and np.mean(control) < np.mean(baseline))                # and better than seasonal naive over the pilot worlds together
    cond = dict(competent=competent, exposure=ci[1] < 0, consistent=all(e < 0 for e in world_effects), placebo=abs(tau) > abs(tau_p),
                strength=abs(tau) >= STRENGTH_FACTOR * half)
    return dict(tau=tau, tau_interval=ci, placebo=tau_p, placebo_interval=ci_p, placebo_half_width=half, competent_worlds=capable,
                control_means=control, naive_means=baseline, world_effects=world_effects, conditions=cond, passes=all(cond.values()))


# ---------------------------------------------------------------- world pack (what a session reads)

PACK_KEYS = ('mask', 'exposed', 'sham', 'sham2', 'contexts', 'targets', 'scale')


def build_pack(worlds=PILOT_WORLDS + CONFIRMATORY_WORLDS):
    """(arrays, meta) of the world pack: the material of every world of the study as D.world_material returns it."""
    arrays, meta = {}, {}
    for w in worlds:
        m = world_material(w)
        for k in PACK_KEYS:
            arrays[f'{w}/{k}'] = m[k]
        meta[w] = dict(training_seed=m['training_seed'], partner=m['partner'], evaluation_sha256=m['evaluation_sha256'])
    return arrays, meta


def load_pack(pack_dir, world):
    """The material of one world from the pack, checked against the manifest of the pack."""
    pack_dir = Path(pack_dir)
    manifest = json.loads((pack_dir / 'manifest.json').read_text(encoding='utf-8'))
    require(file_sha(pack_dir / 'worlds_v01.npz') == manifest['worlds_sha256'], 'The world pack differs from its manifest')
    require(world in manifest['worlds'], 'World is not in the pack: ' + world)
    with np.load(pack_dir / 'worlds_v01.npz', allow_pickle=False) as z:
        out = {k: z[f'{world}/{k}'] for k in PACK_KEYS}
    out.update(world=world, **manifest['worlds'][world])
    return out
