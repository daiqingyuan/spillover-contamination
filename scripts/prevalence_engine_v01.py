"""Exact reduction of the frozen pairwise rules (addendum section 7): pair states of evaluation and corpus series computed
on the quantities of the frozen identity rule with early stopping, the frozen same_by_values() for every pair that is not
ruled out, reduced corpus lists for the frozen classify(), the frozen daily similarity over many siblings, and (amendment A) the
frozen descriptive similarity over many siblings; amendment B selects the members with array operations. The frozen
script scripts/prevalence_classify_v01.py is imported and not changed."""

import ctypes
import hashlib
import json
import math
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

import prevalence_classify_v01 as F
import prevalence_rules_v01 as R

US = 1_000_000
DAY_US = 86_400 * US
EPOCH = datetime(1970, 1, 1)
ISO_MONDAY_US = -3 * DAY_US                          # 1969-12-29 00:00
CHUNK = 64
BLOCK = 64
COLUMN_CACHE_CELLS = 16_000_000                       # sorted column values kept for the probes (cells)
PROBE_MIN_ROWS = 256
DENSE_LIMIT = 40_000_000                              # cells of one in-memory layout; larger ones are memory-mapped files
LAYOUT_CHUNK_BYTES = 64 * 2 ** 20                     # rows of a memory-mapped layout written per step
WRITE_RATE = 150e6                                    # bytes per second assumed when a layout must fit before a deadline
LAYOUT_FILES = set()                                  # memory-mapped layouts used by this process (cleaned after a source)


class Pending(Exception):
    """The time budget ends before a step can finish; the step is resumed by the next run."""


# ---------------------------------------------------------------- time on numpy arrays

def to_us(timestamps):
    """Microseconds since 1970-01-01 of naive datetimes (int64)."""
    return np.array([(t - EPOCH) // timedelta(microseconds=1) for t in timestamps], dtype=np.int64)


def us(s):
    """Comparison timestamps (microseconds) of a series or row: stored, or the period starts of its indices."""
    if s.get('us') is not None:
        return s['us']
    return period_start_us(s['idx'], s['interval'])


def compact_index(idx):
    """Period indices as int32 when they fit (memory), else int64."""
    idx = np.asarray(idx)
    if idx.size and idx.min() > -2 ** 31 and idx.max() < 2 ** 31:
        return idx.astype(np.int32)
    return idx.astype(np.int64)


def us_at(s, positions):
    """Comparison timestamps of a series at the given positions."""
    positions = np.asarray(positions, dtype=np.int64)
    if s.get('us') is not None:
        return np.asarray(s['us'][positions], dtype=np.int64)
    return period_start_us(np.asarray(s['idx'][positions], dtype=np.int64), s['interval'])


def from_us(us):
    """Naive datetimes of microseconds since 1970-01-01."""
    return np.asarray(us, dtype=np.int64).astype('datetime64[us]').astype(object).tolist()


def period_index_us(us, interval):
    """Vectorised prevalence_rules_v01.period_index for int64 microseconds."""
    n, unit = R.parse_interval(interval)
    us = np.asarray(us, dtype=np.int64)
    if unit in ('M', 'Q', 'Y'):
        months = us.astype('datetime64[us]').astype('datetime64[M]').astype(np.int64) + 1970 * 12
        return months if unit == 'M' else np.floor_divide(months, 3) if unit == 'Q' else np.floor_divide(months, 12)
    if unit == 'W' and n == 1:
        return np.floor_divide(us - ISO_MONDAY_US, 7 * DAY_US)
    return np.floor_divide(us, n * R.FIXED_SECONDS[unit] * US)


def period_start_us(idx, interval):
    """Vectorised prevalence_rules_v01.period_start, in microseconds."""
    n, unit = R.parse_interval(interval)
    idx = np.asarray(idx, dtype=np.int64)
    if unit in ('M', 'Q', 'Y'):
        months = idx if unit == 'M' else idx * 3 if unit == 'Q' else idx * 12
        return (months - 1970 * 12).astype('datetime64[M]').astype('datetime64[us]').astype(np.int64)
    if unit == 'W' and n == 1:
        return ISO_MONDAY_US + idx * 7 * DAY_US
    return idx * n * R.FIXED_SECONDS[unit] * US


# ---------------------------------------------------------------- series and groups

def make_series(key, source, item, interval, placeholder, timestamps, values, precision):
    """One series on its comparison axis: timestamps (naive datetimes, increasing, the listed timestamps after the period
    mapping of 2.3, or as read when the mapping was refused), values (None or non-finite: no valid reading)."""
    us = to_us(timestamps)
    require(np.all(np.diff(us) > 0), f'Timestamps of {key} must increase')
    vals = np.array([float(v) if F._finite(v) else np.nan for v in values], dtype=np.float64)
    valid = np.isfinite(vals)
    idx = period_index_us(us, interval)
    on_grid = bool(np.array_equal(period_start_us(idx, interval), us)) and bool(np.all(np.diff(idx) > 0))
    return dict(key=key, source=source, item=item, interval=interval, placeholder=bool(placeholder), us=us, vals=vals,
                idx=idx, on_grid=on_grid, p=precision, nvalid=int(valid.sum()),
                distinct=int(np.unique(vals[valid]).size), first_idx=int(idx[0]) if idx.size else None)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def valid_bounds(s):
    """Period indices of the first and the last valid reading of a series (None, None without one); stored on series built
    from the inputs, computed for others."""
    if 'first_valid' in s:
        return s['first_valid'], s['last_valid']
    v = np.flatnonzero(np.isfinite(s['vals']))
    return (int(s['idx'][v[0]]), int(s['idx'][v[-1]])) if v.size else (None, None)


def all_nan(n):
    """Read-only values without any valid reading (no memory)."""
    return np.broadcast_to(np.float64(np.nan), (int(n),))


def as_dict(s, shift_to=None):
    """{datetime: value} of a series for the frozen functions. shift_to: (evaluation series, mode 'positions') re-expresses
    the series on the evaluation series' axis by position."""
    vals = np.asarray(s['vals'], dtype=np.float64)
    pairs = zip(vals.tolist(), np.isfinite(vals).tolist())
    if shift_to is None:
        return {t: (v if ok else None) for t, (v, ok) in zip(from_us(us(s)), pairs)}
    ev = shift_to
    pos = np.asarray(s['idx'], dtype=np.int64) - int(s['idx'][0])
    target = period_start_us(int(ev['idx'][0]) + pos, ev['interval'])
    return {t: (v if ok else None) for t, (v, ok) in zip(from_us(target), pairs)}


class Group:
    """Corpus series of one model and source that share interval and placeholder status. Two dense layouts, built when
    first needed and stored as column blocks of BLOCK columns (in memory, or as a memory-mapped file in the work
    directory when large, named by the content and kept for later runs): 'period' (columns = period index - the group's
    base) and 'position' (columns = position from each series' first listed timestamp). NaN where no valid reading."""

    def __init__(self, series, work=None, name='group', deadline=None):
        require(series and all(s['on_grid'] for s in series), 'Group series must lie on their period grid')
        self.series = series
        self.interval = series[0]['interval']
        self.placeholder = series[0]['placeholder']
        require(all(s['interval'] == self.interval and s['placeholder'] == self.placeholder for s in series),
                'One interval and placeholder status per group')
        self.work, self.name, self.deadline = (Path(work) if work is not None else None), name, deadline
        self.n = len(series)
        self.base = min(int(s['idx'][0]) for s in series)
        self.width = dict(period=max(int(s['idx'][-1]) for s in series) - self.base + 1,
                          position=max(int(s['idx'][-1] - s['idx'][0]) for s in series) + 1)
        self._layout = {}
        self.p = np.array([s['p'] if s['p'] is not None else np.nan for s in series], dtype=np.float64)
        self.distinct = np.array([s['distinct'] for s in series], dtype=np.int64)
        self.nvalid = np.array([s['nvalid'] for s in series], dtype=np.int64)
        self.first_idx = np.array([int(s['idx'][0]) for s in series], dtype=np.int64)
        fv, lv = [], []
        for s in series:
            a, b = valid_bounds(s)
            fv.append(a if a is not None else 0)
            lv.append(b if b is not None else -1)
        self.first_valid, self.last_valid = np.array(fv, dtype=np.int64), np.array(lv, dtype=np.int64)
        self._colidx = {}
        self.has_id = np.array([F.usable(s['item']) for s in series], dtype=bool)
        self.norm_ids = np.array([F.normalise(s['item']) if F.usable(s['item']) else '' for s in series], dtype=object)

    def valid_range(self, kind):
        off = self.base if kind == 'period' else self.first_idx
        return self.first_valid - off, self.last_valid - off

    def fingerprint(self, kind):
        """Content of a layout: the data of every series (entry, row and column, or its key), its scope and extent."""
        h = hashlib.sha256(json.dumps([kind, self.interval, self.placeholder, self.base, self.width[kind], BLOCK, self.n],
                                      default=str).encode('utf-8'))
        for s in self.series:
            fv, lv = valid_bounds(s)
            h.update(json.dumps([str(s.get('data', s['key'])), s.get('scoped'), int(s['nvalid']), fv, lv,
                                 int(s['idx'][0]) if len(s['idx']) else None, int(len(s['idx']))], default=str).encode('utf-8'))
        return h.hexdigest()

    def _put(self, arr, r, s, kind):
        cols = np.asarray(s['idx'], dtype=np.int64) - (self.base if kind == 'period' else int(s['idx'][0]))
        arr[cols // BLOCK, r, cols % BLOCK] = s['vals']

    def layout(self, kind):
        if kind in self._layout:
            return self._layout[kind]
        nb = -(-self.width[kind] // BLOCK)
        shape = (nb, self.n, BLOCK)
        if nb * self.n * BLOCK <= DENSE_LIMIT or self.work is None:
            arr = np.full(shape, np.nan, dtype=np.float64)
            for r, s in enumerate(self.series):
                self._put(arr, r, s, kind)
        else:
            self.work.mkdir(parents=True, exist_ok=True)
            fp = self.fingerprint(kind)
            path, done = self.work / f'{fp[:32]}.npy', self.work / f'{fp[:32]}.done'
            LAYOUT_FILES.add(str(path))
            if not (done.exists() and done.read_text(encoding='utf-8') == fp):
                if self.deadline is not None and time.time() + 2 * nb * self.n * BLOCK * 8 / WRITE_RATE > self.deadline:
                    raise Pending('a memory-mapped layout would not be written before the deadline')
                arr = np.lib.format.open_memmap(path, mode='w+', dtype=np.float64, shape=shape)
                rb = max(1, LAYOUT_CHUNK_BYTES // (nb * BLOCK * 8))
                for r0 in range(0, self.n, rb):
                    r1 = min(self.n, r0 + rb)
                    buf = np.full((nb, r1 - r0, BLOCK), np.nan)
                    for r in range(r0, r1):
                        self._put(buf, r - r0, self.series[r], kind)
                    arr[:, r0:r1, :] = buf
                arr.flush()
                del arr
                done.write_text(fp, encoding='utf-8')
            arr = np.load(path, mmap_mode='r')
        self._layout[kind] = arr
        return arr

    def column_index(self, kind, col):
        """Rows with a valid reading at one column, sorted by value, and the rows without one (cached; at most
        COLUMN_CACHE_CELLS cells kept)."""
        key = (kind, int(col))
        if key not in self._colidx:
            if len(self._colidx) >= max(8, COLUMN_CACHE_CELLS // max(self.n, 1)):
                self._colidx.pop(next(iter(self._colidx)))
            v = self.gather(np.arange(self.n), np.array([int(col)]), kind)[:, 0]
            ok = np.isfinite(v)
            rows_ok = np.flatnonzero(ok)
            order = np.argsort(v[ok], kind='stable')
            self._colidx[key] = (v[ok][order], rows_ok[order], np.flatnonzero(~ok))
        return self._colidx[key]

    def gather(self, rows, cols, kind):
        """Values of the given rows at the given columns of the layout (NaN outside)."""
        arr = self.layout(kind)
        out = np.full((len(rows), len(cols)), np.nan)
        inside = (cols >= 0) & (cols < self.width[kind])
        blk = np.where(inside, cols // BLOCK, -1)
        for b in np.unique(blk[inside]):
            m = blk == b
            out[:, m] = arr[b][rows][:, cols[m] % BLOCK]
        return out


# ---------------------------------------------------------------- exact thresholds

def min_agree(c, share):
    """Smallest a in 0..c with a / c >= share (Python float division, as in the frozen same_by_values()); c + 1 if none."""
    a = max(0, math.ceil(share * c) - 2)
    while a <= c and not (a / c >= share):
        a += 1
    return a


def slack_table(cmax):
    """F[c] = max over 128 <= c' <= c of (c' - min_agree(c', 0.99)): the most disagreements an identical pair with at most
    c common timestamps can have."""
    out = np.zeros(cmax + 1, dtype=np.int64)
    best = -1
    for c in range(cmax + 1):
        if c >= F.MIN_COMMON:
            best = max(best, c - min_agree(c, F.MIN_EQUAL_SHARE))
        out[c] = best
    return out


# ---------------------------------------------------------------- the scan

def ev_columns(ev, group, mode):
    """(layout, columns, evaluation values) of the evaluation series' listed timestamps in the group's layout: positions
    from its first listed timestamp ('positions'), or the group's period columns of those timestamps that are period starts
    of the group's interval ('periods')."""
    if mode == 'positions':
        return 'position', ev['idx'] - ev['idx'][0], ev['vals']
    if mode == 'periods':
        eu = us(ev)
        ci = period_index_us(eu, group.interval)
        ok = period_start_us(ci, group.interval) == eu
        return 'period', ci[ok] - group.base, ev['vals'][ok]
    return 'period', np.zeros(0, dtype=np.int64), np.zeros(0)


def scan(ev, group, rows, mode, slack, need_diverge):
    """Exact decisions for the pairs (ev, group.series[r]) for r in rows, from the readings valid on both sides with the
    frozen agreement rule, stopping once decided. Returns arrays over rows: ruled_out (cannot be identical by values),
    diverge (1, 0, or -1 when not decided), c, a, d (common, agreeing, disagreeing readings seen)."""
    rows = np.asarray(rows, dtype=np.int64)
    k = rows.size
    out = dict(ruled_out=np.zeros(k, bool), diverge=np.full(k, -1, np.int8), c=np.zeros(k, np.int64),
               a=np.zeros(k, np.int64), d=np.zeros(k, np.int64))
    if k == 0:
        return out
    kind, cols, evv = ev_columns(ev, group, mode)
    keep = np.isfinite(evv)
    cols, evv = cols[keep], evv[keep]
    lo, hi = group.valid_range(kind)
    lo, hi = lo[rows], hi[rows]
    cmax = np.minimum(np.searchsorted(cols, hi, side='right') - np.searchsorted(cols, lo, side='left'), group.nvalid[rows])
    cmax = np.maximum(cmax, 0)
    small = cmax < F.MIN_COMMON
    distinct_low = (group.distinct[rows] < F.MIN_DISTINCT) | (ev['distinct'] < F.MIN_DISTINCT)
    out['ruled_out'] = small | distinct_low
    div_open = np.asarray(need_diverge, bool) & ~small
    out['diverge'][small] = 0
    active = ~out['ruled_out'] | div_open
    cap = np.minimum(cmax, slack.size - 1)
    pe = ev['p']
    pos = 0
    while active.any() and pos < cols.size:
        sel = np.flatnonzero(active)
        cc, ee = cols[pos:pos + CHUNK], evv[pos:pos + CHUNK]
        G = group.gather(rows[sel], cc, kind)
        vb = np.isfinite(G)
        with np.errstate(invalid='ignore'):
            p = np.maximum(group.p[rows[sel]], pe)[:, None]
            tol = 0.5 * p + 2 * np.spacing(np.maximum(np.abs(G), np.abs(ee)[None, :]))
            agree = vb & (np.abs(G - ee[None, :]) <= tol)
        a = agree.sum(axis=1)
        v = vb.sum(axis=1)
        out['a'][sel] += a
        out['c'][sel] += v
        out['d'][sel] += v - a
        newly = (~out['ruled_out'][sel]) & (out['d'][sel] > slack[cap[sel]])
        out['ruled_out'][sel[newly]] = True
        rem = cmax[sel] - out['c'][sel]
        dsel = div_open[sel] & (out['diverge'][sel] == -1)
        yes = dsel & (out['c'][sel] >= F.MIN_COMMON) & (out['d'][sel] > out['a'][sel] + rem)
        no = dsel & (out['a'][sel] >= out['d'][sel] + rem)
        out['diverge'][sel[yes]] = 1
        out['diverge'][sel[no]] = 0
        active[sel] = (~out['ruled_out'][sel]) | (div_open[sel] & (out['diverge'][sel] == -1))
        pos += CHUNK
    return out


def probe_candidates(ev, group, rows, mode, slack):
    """Rows that can still be identical by values after K probes (section 7, item 1): K = slack(largest possible common
    count) + 1 first valid readings of the evaluation series; a row valid at every probe and outside the agreement range of
    each has at least K > slack(its own possible common count) disagreements, so it cannot be identical. The range uses an
    upper bound of the frozen tolerance; rows without a reading at a probe stay candidates."""
    rows = np.asarray(rows, dtype=np.int64)
    kind, cols, evv = ev_columns(ev, group, mode)
    keep = np.isfinite(evv)
    cols, evv = cols[keep], evv[keep]
    lo, hi = group.valid_range(kind)
    cmax = np.minimum(np.searchsorted(cols, hi[rows], side='right') - np.searchsorted(cols, lo[rows], side='left'),
                      group.nvalid[rows])
    top = int(cmax.max()) if cmax.size else 0
    if top < F.MIN_COMMON:
        return np.zeros(rows.size, bool)
    k = int(slack[min(top, slack.size - 1)]) + 1
    if k > cols.size:
        return np.ones(rows.size, bool)
    pmax = float(np.nanmax(np.append(group.p, ev['p'])))
    cand = np.zeros(group.n, bool)
    for c, e in zip(cols[:k], evv[:k]):
        vals, order, missing = group.column_index(kind, c)
        tol = 0.5 * pmax + 2 * (abs(e) + pmax + 1.0) * 2.0 ** -51
        a, b = np.searchsorted(vals, e - tol, side='left'), np.searchsorted(vals, e + tol, side='right')
        cand[order[a:b]] = True
        cand[missing] = True
    return cand[rows]


# ---------------------------------------------------------------- pair states

STATES = ('same', 'different', 'undetermined')
HOWS = ('identifier', 'values', 'conflict', 'confirmed_distinct', 'values_diverge', None)


def pair_states(ev, group, mode, distinct_pairs=frozenset(), need_diverge=None, slack=None, hint=None):
    """Frozen identity() states of (ev, every series of the group) as arrays: state (index into STATES), how (index into
    HOWS) and diverge (1, 0, or -1 when not decided because not needed). The frozen same_by_values() decides every pair
    that probes and the scan do not rule out. hint (optional array over the group's rows) receives the share of
    disagreeing readings seen before a row was ruled out (1.0 when the probes ruled it out, NaN when not compared): the
    order in which the 50% flag is looked for (it changes no state). Amendment B: for a comparison by position the flag is 0."""
    n = group.n
    need = np.zeros(n, bool) if need_diverge is None or mode == 'positions' else np.asarray(need_diverge, bool)
    ev_id = F.normalise(ev['item']) if F.usable(ev['item']) else None
    both = group.has_id & (ev_id is not None)
    same_id = both & (group.norm_ids == ev_id) if ev_id is not None else np.zeros(n, bool)
    state = np.full(n, 2, np.int8)
    how = np.full(n, 5, np.int8)
    div = np.full(n, -1, np.int8)
    state[same_id], how[same_id], div[same_id] = 0, 0, 0
    if mode == 'none' or not ev['nvalid']:
        m = both & ~same_id
        state[m], how[m] = 1, 0
        div[~same_id] = 0
        return state, how, div
    todo = np.flatnonzero(~same_id)
    if todo.size == 0:
        return state, how, div
    slack = slack if slack is not None else slack_table(max(int(ev['nvalid']), 1))
    ruled = np.ones(todo.size, bool)
    dv = np.full(todo.size, -1, np.int8)
    probed = group.n >= PROBE_MIN_ROWS
    cand = (probe_candidates(ev, group, todo, mode, slack) | need[todo]) if probed else np.ones(todo.size, bool)
    if hint is not None:
        hint[:] = np.nan
        if probed:
            hint[todo[~cand]] = 1.0
    if cand.any():
        sub = scan(ev, group, todo[cand], mode, slack, need[todo][cand])
        ruled[cand], dv[cand] = sub['ruled_out'], sub['diverge']
        if hint is not None:
            with np.errstate(invalid='ignore', divide='ignore'):
                hint[todo[cand]] = np.where(sub['c'] > 0, sub['d'] / sub['c'], np.nan)
    identical = np.zeros(todo.size, bool)
    frozen = np.flatnonzero(~ruled | (need[todo] & (dv == -1)))
    if frozen.size:
        evd = as_dict(ev)
        for j in frozen:
            s = group.series[todo[j]]
            csd = as_dict(s, shift_to=ev) if mode == 'positions' else as_dict(s)
            ok, diag = F.same_by_values(evd, csd, ev['p'], s['p'])
            identical[j] = ok
            dv[j] = int((not ok) and diag['common'] >= F.MIN_COMMON and diag['equal_share'] < F.DIVERGENCE_SHARE)
    if mode == 'positions':
        dv[:] = 0          # amendment B: a copy compared by position reaches the 50% flag never (2.4: aligned, it agrees on at least
                           # 99% of the positions; not aligned, its own data establish nothing), as the frozen identity() on the
                           # copy as given to the frozen functions decides
    b = both[todo]
    rows = todo
    m = b & ~identical
    state[rows[m]], how[rows[m]] = 1, 0
    for j in np.flatnonzero(b & identical):
        r = rows[j]
        if frozenset((ev_id, group.norm_ids[r])) in distinct_pairs:
            state[r], how[r] = 1, 3
        else:
            state[r], how[r] = 2, 2
    m = ~b & identical
    state[rows[m]], how[rows[m]] = 0, 1
    m = ~b & ~identical
    state[rows[m]] = 2
    how[rows[m]] = np.where(dv[m] == 1, 4, 5)
    div[rows] = np.where(identical, 0, dv)
    return state, how, div


def as_tuples(states):
    """[(state, how, diverge)] with names, for tests and records (diverge None when not decided)."""
    state, how, div = states
    return [(STATES[s], HOWS[h], None if d == -1 else bool(d)) for s, h, d in zip(state, how, div)]


# ---------------------------------------------------------------- possible classes of many copies

def window_hits(group, rows, windows_us):
    """For rows of a group compared by periods: whether a valid reading lies at a period start within one of the windows
    [(start_us, end_us)] (inclusive), read in column chunks."""
    rows = np.asarray(rows, dtype=np.int64)
    hit = np.zeros(rows.size, bool)
    for a, b in windows_us:
        lo = int(period_index_us(np.array([a]), group.interval)[0])
        if int(period_start_us(np.array([lo]), group.interval)[0]) < a:
            lo += 1
        hi = int(period_index_us(np.array([b]), group.interval)[0])
        cols = np.arange(lo, hi + 1, dtype=np.int64) - group.base
        for c0 in range(0, cols.size, CHUNK):
            open_ = ~hit
            if not open_.any():
                return hit
            G = group.gather(rows[open_], cols[c0:c0 + CHUNK], 'period')
            hit[open_] |= np.isfinite(G).any(axis=1)
    return hit


# ---------------------------------------------------------------- what classify() receives

def represent(ev, cs, mode, keep_values=True):
    """The corpus series as given to the frozen functions for this evaluation series (2.3, 2.4): as read on its own axis
    ('periods'); re-expressed on the evaluation series' axis by position when aligned ('positions'); without own data when
    the alignment check fails or the intervals differ ('none'). keep_values=False drops the values (no own data)."""
    base = dict(source=cs['source'], item=cs['item'], timestamps=None, complete=cs.get('complete', True),
                coverage=cs.get('coverage'), training=cs.get('training'), precision=cs['p'] if cs['p'] is not None else 1.0)
    if mode == 'none' or not keep_values or not cs['nvalid']:
        return dict(base, values=None)
    if mode == 'periods':
        return dict(base, values=as_dict(cs))
    return dict(base, values=as_dict(cs, shift_to=ev))


def alignment(ev, cs):
    """2.4 alignment check of a position comparison, from the frozen same_by_values() diagnostics."""
    if not ev['nvalid'] or not cs['nvalid']:
        return False
    _, diag = F.same_by_values(as_dict(ev), as_dict(cs, shift_to=ev), ev['p'], cs['p'])
    return R.aligned(diag['common'], diag['equal_share'])


def ev_dict(ev, windows, release=None):
    return dict(source=ev['source'], item=ev['item'], windows=windows, values=as_dict(ev) if ev['nvalid'] else None,
                precision=ev['p'] if ev['p'] is not None else 1.0, release=release)


def members(states, complete, sensitivity, classes_of, trained):
    """Indices of the corpus series of the evaluation series' source passed to classify() (section 7, item 3): every same
    series, every identity conflict, one different series (a trained one when there is one), and, for a complete list,
    one undetermined series per distinct set of possible classes plus every trained undetermined series; at least one
    series whenever the lists hold any series of the source. In the sensitivity analysis a diverging undetermined series
    counts as different. states: the arrays of pair_states(), possibly concatenated over groups. trained: a function of
    the copy index, or a boolean array over the copies (amendment B: the same members, selected with array operations)."""
    state, how, div = (np.asarray(x) for x in states)
    array = isinstance(trained, np.ndarray)
    is_trained = (lambda r: bool(trained[r])) if array else trained
    same = np.flatnonzero(state == 0).tolist()
    conflicts = np.flatnonzero((state == 2) & (how == 2)).tolist()
    diff = np.flatnonzero(state == 1)
    und = np.flatnonzero((state == 2) & (how != 2))
    if sensitivity:
        divs = und[div[und] == 1]
        unknown = und[div[und] == -1]
        require(not unknown.size if complete else (not unknown.size or diff.size or divs.size),
                'The 50% flag is needed for every undetermined series of a complete list, and otherwise until one is found')
        diff = np.concatenate([diff, divs])
        und = und[div[und] == 0] if complete else und[div[und] != 1]
    out = same + conflicts
    if diff.size:
        tr = diff[trained[diff]] if array else [r for r in diff.tolist() if trained(r)]
        out.append(int(tr[0]) if len(tr) else int(diff[0]))
    if complete:
        seen = set()
        for r in und.tolist():
            c = frozenset(classes_of(r))
            if c not in seen or is_trained(r):
                seen.add(c)
                out.append(r)
    else:
        out += und[trained[und]].tolist() if array else [r for r in und.tolist() if trained(r)]
    if not out and state.size:
        out.append(int(und[0]) if und.size else 0)       # the source keeps a series in the lists (I, not D)
    return sorted(set(out))


def restrict_model(model, source):
    """The model's source-level coding for one source (classify() of a series reads only its own source)."""
    k = F.normalise(source)
    keyed = lambda d: {s: v for s, v in (d or {}).items() if F.normalise(s) == k}
    return {name: keyed(model.get(name)) for name in F.MODEL_KEYS}


def classify_reduced(ev, model_source, corpus_dicts, picked, sensitivity):
    """The frozen classify() on the reduced corpus list."""
    m = dict(model_source, series=[corpus_dicts[r] for r in picked])
    return F.classify(ev, m, divergence_as_different=sensitivity)


# ---------------------------------------------------------------- the frozen descriptive similarity over many siblings

DESC_BAND = 1e-9                                      # approximations this close to the largest are recomputed
DESC_CELLS = 4_000_000                                # cells of one step without a cached grid
DESC_CANCEL = 1e-8                                    # a centred sum at most this share of its uncentred sum is recomputed
DESC_TINY = 2e-9                                      # differences whose squares sum to at most this share of the values' are recomputed
DESC_CACHE_BYTES = 800 * 2 ** 20                      # transformed sibling values kept per process at the grids of evaluation entries
SEASONAL_KEY = {'1D': 'D', '1h': 'H', '30min': '30T', '15min': '15T', '10min': '10T', '5min': '5T', '1M': 'M', '1Q': 'Q'}


def frozen_freq(interval):
    """The frequency the frozen similarity_descriptive() reads for an interval (the interval itself when the frozen function
    removes no seasonal means)."""
    return SEASONAL_KEY.get(interval, interval)


def seasonal_position(us_, freq):
    """Vectorised prevalence_classify_v01._position for int64 microseconds; None without a seasonal position."""
    if freq not in F.SEASONAL:
        return None
    kind, _ = F.SEASONAL[freq]
    us_ = np.asarray(us_, dtype=np.int64)
    day = np.floor_divide(us_, DAY_US)
    if kind == 'weekday':
        return (day + 3) % 7                          # 1970-01-01 was a Thursday
    if kind == 'hour_of_week':
        return ((day + 3) % 7) * 24 + np.floor_divide(us_ - day * DAY_US, 3600 * US)
    if kind == 'slot_of_day':
        minutes = {'30T': 30, '15T': 15, '10T': 10, '5T': 5}[freq]
        return np.floor_divide(us_ - day * DAY_US, minutes * 60 * US)
    month = us_.astype('datetime64[us]').astype('datetime64[M]').astype(np.int64) % 12
    return month if kind == 'month' else month // 3


def transform(x, variable_class):
    """prevalence_classify_v01._transform() on arrays (NaN kept)."""
    require(variable_class in ('extensive', 'other'), 'Variable class must be extensive or other')
    return np.log1p(np.clip(x, 0.0, None)) if variable_class == 'extensive' else x


_DESC_C = r'''
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#ifdef _OPENMP
#include <omp.h>
#else
static int omp_get_max_threads(void) { return 1; }
static int omp_get_thread_num(void) { return 0; }
#endif

typedef struct { double s, c; } acc_t;

static inline void acc_add(acc_t *a, double v)
{
    double t = a->s + v;
    if (fabs(a->s) >= fabs(v))
        a->c += (a->s - t) + v;
    else
        a->c += (v - t) + a->s;
    a->s = t;
}

static inline double acc_val(const acc_t *a) { return a->s + a->c; }

/* For each requested row of Y (row-major, ldy columns; NaN where the sibling has no valid reading), the frozen
   similarity_descriptive() against x (the evaluation series at the requested columns, all valid): the common timestamps
   are the requested columns with a valid reading; seasonal means removed by class when ncls > 0 (compensated sums);
   first differences, centred (their mean from the telescoping sum); Pearson correlation (0 when a variance is 0), the sums
   of products plain (relative error below n times the unit roundoff). out_nd: number of differences; out_r: NaN with
   fewer than min_common differences; out_unstable: 1 where cancellation or a variance near 0 can make the result differ
   from the frozen value by more than rounding. Rows are independent: the number of threads changes no result. */
int desc_rows(const double *Y, int64_t ldy, const int64_t *rows, int64_t nrows, const int64_t *cols, const double *x,
              const int32_t *cls, int32_t ncls, int64_t n, int64_t min_common, double cancel, double tiny,
              double *out_r, int64_t *out_nd, int8_t *out_unstable)
{
    int64_t K = ncls > 0 ? ncls : 1;
    int64_t KP = ((K + 7) / 8) * 8 + 8, NP = (((n > 0 ? n : 1) + 7) / 8) * 8 + 8;
    int nt = omp_get_max_threads();
    acc_t *SX = malloc(sizeof(acc_t) * KP * nt), *SY = malloc(sizeof(acc_t) * KP * nt);
    int64_t *CNT = malloc(sizeof(int64_t) * KP * nt);
    double *MX = malloc(sizeof(double) * KP * nt), *MY = malloc(sizeof(double) * KP * nt);
    double *TDX = malloc(sizeof(double) * NP * nt), *TDY = malloc(sizeof(double) * NP * nt);
    if (!SX || !SY || !CNT || !MX || !MY || !TDX || !TDY) {
        free(SX); free(SY); free(CNT); free(MX); free(MY); free(TDX); free(TDY);
        return 1;
    }
#pragma omp parallel for schedule(static, 64)
    for (int64_t i = 0; i < nrows; i++) {
        int64_t th = omp_get_thread_num();
        acc_t *sx = SX + th * KP, *sy = SY + th * KP;
        int64_t *cnt = CNT + th * KP;
        double *mx = MX + th * KP, *my = MY + th * KP;
        double *tdx = TDX + th * NP, *tdy = TDY + th * NP;
        const double *yr = Y + rows[i] * ldy;
        double px = 0.0, py = 0.0;
        int64_t m = 0;
        if (ncls > 0) {
            for (int64_t k = 0; k < K; k++) {
                sx[k].s = sx[k].c = sy[k].s = sy[k].c = 0.0;
                cnt[k] = 0;
            }
            for (int64_t j = 0; j < n; j++) {
                double y = yr[cols[j]];
                if (!isfinite(y))
                    continue;
                int32_t k = cls[j];
                acc_add(&sx[k], x[j]);
                acc_add(&sy[k], y);
                cnt[k]++;
            }
            for (int64_t k = 0; k < K; k++) {
                mx[k] = cnt[k] > 0 ? acc_val(&sx[k]) / (double)cnt[k] : 0.0;
                my[k] = cnt[k] > 0 ? acc_val(&sy[k]) / (double)cnt[k] : 0.0;
            }
        }
        double qx = 0.0, qy = 0.0, fx = 0.0, fy = 0.0, pxd = 0.0, pyd = 0.0;
        int64_t d = 0;
        for (int64_t j = 0; j < n; j++) {
            double y = yr[cols[j]];
            if (!isfinite(y))
                continue;
            px += x[j] * x[j];
            py += y * y;
            double xd = x[j], yd = y;
            if (ncls > 0) {
                xd -= mx[cls[j]];
                yd -= my[cls[j]];
            }
            if (m > 0) {
                double dx = xd - pxd, dy = yd - pyd;
                tdx[d] = dx;
                tdy[d] = dy;
                d++;
                qx += dx * dx;
                qy += dy * dy;
            } else {
                fx = xd;
                fy = yd;
            }
            pxd = xd;
            pyd = yd;
            m++;
        }
        out_nd[i] = d;
        out_unstable[i] = 0;
        if (d < min_common) {
            out_r[i] = NAN;
            continue;
        }
        double mdx = (pxd - fx) / (double)d, mdy = (pyd - fy) / (double)d;
        double a = 0.0, b = 0.0, c = 0.0;
        for (int64_t t = 0; t < d; t++) {
            double cx = tdx[t] - mdx, cy = tdy[t] - mdy;
            a += cx * cx;
            b += cy * cy;
            c += cx * cy;
        }
        double den = sqrt(a * b);
        out_r[i] = den > 0.0 ? c / den : 0.0;
        out_unstable[i] = (a <= cancel * qx) || (b <= cancel * qy) || (qx <= tiny * px) || (qy <= tiny * py) || !(den > 0.0);
    }
    free(SX); free(SY); free(CNT); free(MX); free(MY); free(TDX); free(TDY);
    return 0;
}
'''
_DESC = {}


def desc_engine():
    """'c' when the routine _DESC_C compiles (gcc -O2 -ffp-contract=off, IEEE arithmetic; with OpenMP when available, rows
    in parallel), otherwise 'numpy'. Both
    approximate the frozen similarity_descriptive() within rounding outside the cases they mark unstable; the run
    recomputes those, and every value near the largest, with the frozen function."""
    if 'lib' not in _DESC:
        lib = None
        d = Path(tempfile.mkdtemp(prefix='prevalence_desc_'))
        try:
            (d / 'desc.c').write_text(_DESC_C, encoding='utf-8')
            base = ['gcc', '-O2', '-ffp-contract=off', '-fPIC', '-shared', '-o', str(d / 'desc.so'), str(d / 'desc.c'), '-lm']
            try:
                subprocess.run(base[:1] + ['-fopenmp'] + base[1:], check=True, capture_output=True, timeout=120)
            except subprocess.SubprocessError:
                subprocess.run(base, check=True, capture_output=True, timeout=120)
            lib = ctypes.CDLL(str(d / 'desc.so'))
            arr = lambda t: np.ctypeslib.ndpointer(dtype=t, flags='C_CONTIGUOUS')
            lib.desc_rows.restype = ctypes.c_int
            lib.desc_rows.argtypes = [arr(np.float64), ctypes.c_int64, arr(np.int64), ctypes.c_int64, arr(np.int64),
                                      arr(np.float64), arr(np.int32), ctypes.c_int32, ctypes.c_int64, ctypes.c_int64,
                                      ctypes.c_double, ctypes.c_double, arr(np.float64), arr(np.int64), arr(np.int8)]
        except (OSError, subprocess.SubprocessError):
            lib = None
        finally:
            shutil.rmtree(d, ignore_errors=True)
        _DESC['lib'] = lib
    return 'c' if _DESC['lib'] is not None else 'numpy'


def _desc_c(Y, rows, cols, x, pos):
    rows, cols = np.ascontiguousarray(rows, dtype=np.int64), np.ascontiguousarray(cols, dtype=np.int64)
    cls = np.ascontiguousarray(pos if pos is not None else np.zeros(cols.size), dtype=np.int32)
    ncls = int(cls.max()) + 1 if pos is not None and cls.size else 0
    out_r, out_nd = np.empty(rows.size), np.empty(rows.size, dtype=np.int64)
    out_u = np.empty(rows.size, dtype=np.int8)
    rc = _DESC['lib'].desc_rows(Y, Y.shape[1], rows, rows.size, cols, np.ascontiguousarray(x, dtype=np.float64), cls, ncls,
                                cols.size, F.MIN_COMMON, DESC_CANCEL, DESC_TINY, out_r, out_nd, out_u)
    require(rc == 0, 'The descriptive similarity routine could not allocate memory')
    return out_r, out_u.astype(bool)


def _desc_numpy(Y, x, pos):
    """The same quantities as _DESC_C with numpy masked sums, for the rows of Y (transformed, NaN where not valid)."""
    m, n = Y.shape
    V = np.isfinite(Y)
    Yv = np.where(V, Y, 0.0)
    X = np.where(V, x[None, :], 0.0)
    px, py = (X * X).sum(axis=1), (Yv * Yv).sum(axis=1)
    if pos is not None:
        for k in np.unique(pos):
            mk = pos == k
            Vk = V[:, mk]
            nk = np.maximum(Vk.sum(axis=1), 1)[:, None]
            X[:, mk] = np.where(Vk, X[:, mk] - X[:, mk].sum(axis=1)[:, None] / nk, 0.0)
            Yv[:, mk] = np.where(Vk, Yv[:, mk] - Yv[:, mk].sum(axis=1)[:, None] / nk, 0.0)
    ar = np.arange(n)
    last = np.maximum.accumulate(np.where(V, ar[None, :], -1), axis=1)
    prev = np.concatenate([np.full((m, 1), -1), last[:, :-1]], axis=1)
    has = V & (prev >= 0)
    pi = np.maximum(prev, 0)
    dX = np.where(has, X - np.take_along_axis(X, pi, axis=1), 0.0)
    dY = np.where(has, Yv - np.take_along_axis(Yv, pi, axis=1), 0.0)
    nd = has.sum(axis=1)
    cX = np.where(has, dX - (dX.sum(axis=1) / np.maximum(nd, 1))[:, None], 0.0)
    cY = np.where(has, dY - (dY.sum(axis=1) / np.maximum(nd, 1))[:, None], 0.0)
    sxx, syy, sxy = (cX * cX).sum(axis=1), (cY * cY).sum(axis=1), (cX * cY).sum(axis=1)
    qx, qy = (dX * dX).sum(axis=1), (dY * dY).sum(axis=1)
    den = np.sqrt(sxx * syy)
    with np.errstate(invalid='ignore', divide='ignore'):
        rr = np.where(den > 0, sxy / np.where(den > 0, den, 1.0), 0.0)
    good = nd >= F.MIN_COMMON
    unstable = good & ((sxx <= DESC_CANCEL * qx) | (syy <= DESC_CANCEL * qy) | (qx <= DESC_TINY * px) | (qy <= DESC_TINY * py)
                       | ~(den > 0))
    return np.where(good, rr, np.nan), unstable


class DescCache:
    """Transformed values of groups at the grids of evaluation entries, kept up to DESC_CACHE_BYTES (oldest dropped)."""

    def __init__(self, limit=DESC_CACHE_BYTES):
        self.limit, self.items, self.size = limit, {}, 0

    def get(self, key, build):
        if key in self.items:
            v = self.items.pop(key)
            self.items[key] = v
            return v
        v = build()
        nb = v[1].nbytes
        while self.items and self.size + nb > self.limit:
            self.size -= self.items.pop(next(iter(self.items)))[1].nbytes
        if nb <= self.limit:
            self.items[key] = v
            self.size += nb
        return v


def _grid_values(group, ev, variable_class, cache):
    """(group columns of the evaluation entry's grid, transformed values of every row of the group there). The grid,
    ev['grid_us'], holds the valid timestamps of every evaluation series of the entry (set by the run, named by
    ev['grid_key']), so that the values are gathered once per entry and group."""
    def build():
        g = np.asarray(ev['grid_us'], dtype=np.int64)
        ci = period_index_us(g, group.interval)
        gcols = np.unique(ci[period_start_us(ci, group.interval) == g] - group.base)
        return gcols, np.ascontiguousarray(transform(group.gather(np.arange(group.n), gcols, 'period'), variable_class))
    return cache.get((group.name, ev['grid_key'], variable_class), build)


def descriptive_rows(ev, group, rows, freq, variable_class, cache=None, engine=None):
    """Approximation of the frozen similarity_descriptive() of the evaluation series to rows of a group on their period
    grid: the common timestamps are those of the evaluation series that are period starts of the group's interval with a
    valid reading on both sides. Returns (r, unstable): r NaN with fewer than MIN_COMMON differences; unstable where
    cancellation or a variance near 0 can make the approximation differ from the frozen value by more than rounding (the
    caller recomputes those, and the largest values, with the frozen function). With a cache (DescCache) and the entry
    grid in ev, the group's values are gathered once per entry; engine: 'c' or 'numpy' (default desc_engine())."""
    rows = np.asarray(rows, dtype=np.int64)
    r = np.full(rows.size, np.nan)
    unstable = np.zeros(rows.size, bool)
    _, cols, evv = ev_columns(ev, group, 'periods')
    ok = np.isfinite(evv)
    cols, evv = cols[ok], evv[ok]
    n = cols.size
    if n < F.MIN_COMMON + 1 or rows.size == 0:
        return r, unstable
    engine = engine or desc_engine()
    x = transform(evv, variable_class)
    pos = seasonal_position(period_start_us(cols + group.base, group.interval), freq)
    if cache is not None and 'grid_us' in ev:
        gcols, Y = _grid_values(group, ev, variable_class, cache)
        ycols = np.searchsorted(gcols, cols)
        require(np.array_equal(gcols[np.minimum(ycols, gcols.size - 1)], cols), 'Evaluation timestamps outside the entry grid')
        if engine == 'c':
            return _desc_c(Y, rows, ycols, x, pos)
        step = max(1, DESC_CELLS // n)
        for a in range(0, rows.size, step):
            r[a:a + step], unstable[a:a + step] = _desc_numpy(Y[rows[a:a + step]][:, ycols], x, pos)
        return r, unstable
    step = max(1, DESC_CELLS // n)
    for a in range(0, rows.size, step):
        Y = np.ascontiguousarray(transform(group.gather(rows[a:a + step], cols, 'period'), variable_class))
        if engine == 'c':
            r[a:a + step], unstable[a:a + step] = _desc_c(Y, np.arange(Y.shape[0]), np.arange(n), x, pos)
        else:
            r[a:a + step], unstable[a:a + step] = _desc_numpy(Y, x, pos)
    return r, unstable


def settle_largest(values, exact, recompute, band=DESC_BAND):
    """The largest of approximate and exact values, exactly: every approximation within band of the current largest is
    replaced by its exact value (recompute(i)) until none is left; values: {i: value or None}; exact: the keys already
    exact. Returns the largest value (None without any)."""
    exact = set(exact)
    while True:
        known = {i: v for i, v in values.items() if v is not None}
        if not known:
            return None
        best = max(known.values())
        pending = [i for i, v in known.items() if i not in exact and v >= best - band]
        if not pending:
            return best
        for i in pending:
            values[i] = recompute(i)
            exact.add(i)


# ---------------------------------------------------------------- the frozen daily similarity over many siblings

TIE_BAND = 1e-12


def daily_vectors(series_list, origin, variable_class):
    """Rows of the frozen per-series vector of similarity_daily() at the origin (the 127 first differences after the
    transform and the day-of-week means, centred and scaled to unit norm), stacked; ok[i] False when a day of the 128-day
    window lacks a valid reading. Only daily series on their grid."""
    o = period_index_us(to_us([origin]), '1D')[0]
    want = np.arange(o - F.CONTEXT_DAYS, o)
    X = np.zeros((len(series_list), F.CONTEXT_DAYS))
    ok = np.zeros(len(series_list), bool)
    for i, s in enumerate(series_list):
        require(s['interval'] == '1D' and s['on_grid'], 'Daily similarity needs daily series on their grid')
        j = np.searchsorted(s['idx'], want)
        if j[-1] >= s['idx'].size or not np.array_equal(s['idx'][np.minimum(j, s['idx'].size - 1)], want):
            continue
        v = s['vals'][j]
        if np.isfinite(v).all():
            X[i] = v
            ok[i] = True
    if variable_class == 'extensive':
        X = np.log1p(np.clip(X, 0.0, None))
    else:
        require(variable_class == 'other', 'Variable class must be extensive or other')
    for d in range(7):
        X[:, d::7] -= X[:, d::7].mean(axis=1, keepdims=True)
    D = np.diff(X, axis=1)
    D = D - D.mean(axis=1, keepdims=True)
    norm = np.sqrt((D * D).sum(axis=1))
    U = np.divide(D, norm[:, None], out=np.zeros_like(D), where=norm[:, None] > 0)
    return U, ok


def best_sibling(ev, siblings, variable_class, total_siblings, vectors=None, sibling_vectors=None):
    """Equivalent of the frozen sibling_similarity() for a daily evaluation series whose daily siblings (on real axes) are
    given, with total_siblings counting every sibling (others are not computable, section 6). All products come from the
    stacked vectors (sibling_vectors: the rows of daily_vectors() for the siblings, computed once per origin; or (U, ok,
    sel) with the rows of every daily copy and the siblings' rows sel, so that no rows are copied); the largest and every
    one within 1e-12 of it are recomputed with the frozen similarity_daily()."""
    origin = min(R.parse_timestamp(s) for s, _ in ev['windows'])
    out = dict(origin=origin.isoformat(), r=None, bin=None, computed=0, siblings=total_siblings, siblings_partial=False)
    if not siblings:
        return out
    u_ev, ok_ev = vectors(ev) if vectors else daily_vectors([ev], origin, variable_class)
    if not ok_ev[0]:
        return out
    if sibling_vectors is not None and len(sibling_vectors) == 3:
        U, ok_all, sel = sibling_vectors
        ok = ok_all[sel]
        if not ok.any():
            return out
        idx = np.flatnonzero(ok)
        r = (U @ u_ev[0])[sel][idx]
    else:
        U, ok = sibling_vectors if sibling_vectors is not None else daily_vectors(siblings, origin, variable_class)
        if not ok.any():
            return out
        r = U[ok] @ u_ev[0]
        idx = np.flatnonzero(ok)
    top = idx[r >= r.max() - TIE_BAND]
    evd = as_dict(ev)
    exact = [F.similarity_daily(evd, as_dict(siblings[i]), origin, variable_class) for i in top]
    require(all(x is not None for x in exact), 'Recomputed similarity missing')
    best = max(exact)
    n_ok = int(ok.sum())
    return dict(out, r=best, bin=F.similarity_bin(best), computed=n_ok, siblings_partial=0 < n_ok < total_siblings)
