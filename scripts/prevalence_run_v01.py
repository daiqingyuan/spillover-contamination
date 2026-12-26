"""Series-level classification of the prevalence study (process step 6 of the registered design; rules of the addendum,
protocol/PREVALENCE_CLASSIFICATION_RULES_v01.md, frozen with this script, and its amendment A,
protocol/PREVALENCE_CLASSIFICATION_RULES_AMENDMENT_A_v01.md: the similarity of every evaluation series with siblings, and
amendment B, protocol/PREVALENCE_CLASSIFICATION_RULES_AMENDMENT_B_v01.md: two computations with array operations, records
unchanged).
Computation on prepared series is in classify_source(); file input in prepare_source(). The run takes one source at a time in a fresh process: entries read
once are kept in the work directory (memory-mapped), the identification for the scopes and the records of the
evaluation series are written as they are computed, and a run stopped by its time budget resumes where it stopped."""

import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prevalence_classify_v01 as F  # noqa: E402
import prevalence_engine_v01 as E  # noqa: E402
import prevalence_inputs_v01 as I  # noqa: E402
import prevalence_rules_v01 as R  # noqa: E402

VERIFY_PER_UNIT = 3
VERIFY_SEED = 20261123
VERIFY_FULL_VALUES = 4_000_000    # valid readings of a model's copies of one source up to which the sampled evaluation
                                  # series are checked against classify() on every copy
VERIFY_EXTRA_VALUES = 2_000_000   # otherwise: valid readings of the copies added to the reduced list (fixed sample)
VERIFY_EXTRA_MAX = 64
DIVERGE_BATCH = 32
SIMILARITY_CACHE = 4              # origins whose daily vectors of every copy are kept
PENDING = 3                       # exit code of a source process stopped by its time budget
WORK = 'data/cache/prevalence_v01'
REGISTRATION_RECORD = 'protocol/prevalence_rules_registration_record_v01.json'
AMENDMENT_REGISTRATION = 'protocol/prevalence_rules_amendment_a_registration_record_v01.json'
AMENDMENT_B_REGISTRATION = 'protocol/prevalence_rules_amendment_b_registration_record_v01.json'
OUTDIR = 'evidence/prevalence_v01/classification_v01'
PARTIAL = '部分（未说明哪部分）'


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def _jsonable(o):
    if isinstance(o, (set, frozenset)):
        return sorted(o, key=str)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _read_jsonl(path, field=None):
    """Lines of a JSON-lines file written as results were computed (only one field of each when field is given). A line
    cut by an interrupted process is removed from the file (only complete lines count), so that appending continues
    cleanly."""
    if path is None or not Path(path).exists():
        return []
    raw = Path(path).read_bytes()
    end = raw.rfind(b'\n') + 1
    out, pos = [], 0
    for line in raw[:end].split(b'\n')[:-1]:
        if line.strip():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                break
            out.append(rec if field is None else rec[field])
        pos += len(line) + 1
    if pos < len(raw):
        with open(path, 'r+b') as f:
            f.truncate(pos)
    return out


# ---------------------------------------------------------------- scopes

def window_us(ev):
    """Target windows of an evaluation series as (start_us, end_us) on its own axis."""
    return [(int(E.to_us([a])[0]), int(E.to_us([b])[0])) for a, b in ev['windows']]


def windows_on_copy(ev, cs, mode):
    """The evaluation series' windows on the copy's axis: as they are ('periods'), by position ('positions')."""
    w = window_us(ev)
    if mode == 'periods':
        return w
    s = ev['series']
    out = []
    for a, b in w:
        pa = int(E.period_index_us(np.array([a]), s['interval'])[0]) - int(s['idx'][0])
        pb = int(E.period_index_us(np.array([b]), s['interval'])[0]) - int(s['idx'][0])
        out.append(tuple(int(x) for x in E.period_start_us(np.array([cs['idx'][0] + pa, cs['idx'][0] + pb]), cs['interval'])))
    return out


def mode_of(ev_s, cs):
    if (ev_s['placeholder'] or cs['placeholder']) and not (ev_s['on_grid'] and cs['on_grid']):
        return 'none'
    return R.comparison_mode(ev_s['interval'], ev_s['placeholder'], cs['interval'], cs['placeholder'])


def _key(c):
    return '|'.join(map(str, c['key']))


def apply_scopes(copies, evs, twins, state=None, work=None, deadline=None):
    """Section 5 for the copies of one model and source. evs: the evaluation series of the source (all benchmarks);
    twins: {(entry, row, variable): evaluation series} for copies that are the same data as a benchmark entry. The same
    series in the referenced benchmark is identified with the frozen rule (pair states on the full copy data). With a
    state directory, the identification is logged per group of copies and evaluation series (a call stopped at the
    deadline resumes the log) and the outcome is kept, the changed values in one memory-mapped file; a later call
    restores it. work: the directory of memory-mapped layouts."""
    if state is not None:
        state = Path(state)
        restored = _restore_scopes(copies, state)
        if restored is not None:
            return restored
        state.mkdir(parents=True, exist_ok=True)
    need = [i for i, c in enumerate(copies) if c['scope'] in I.SCOPED]
    same_w = {i: [] for i in need}
    found = {i: False for i in need}
    for i in need:
        c = copies[i]
        if c['scope'] != PARTIAL and c['twin'] is not None and twins.get(c['twin']) is not None \
                and twins[c['twin']]['benchmark'] == c['benchmark']:
            same_w[i] = windows_on_copy(twins[c['twin']], c, 'periods' if not c['placeholder'] else 'positions')
            found[i] = True
    rest = [i for i in need if not found[i] and copies[i]['scope'] != PARTIAL]
    if rest:
        log = state / 'identify.jsonl' if state is not None else None
        seen = {x['k']: x['rows'] for x in _read_jsonl(log)}
        groups = {}
        for i in rest:
            c = copies[i]
            groups.setdefault((c['interval'], c['placeholder'], c['on_grid']), []).append(i)
        for gk, idx in groups.items():
            cl = [copies[i] for i in idx]
            benches = {c['benchmark'] for c in cl}
            g = None
            for ei, ev in enumerate(evs):
                if ev['benchmark'] not in benches or not gk[2]:
                    continue
                m = mode_of(ev['series'], cl[0])
                if m == 'none':
                    continue
                lk = f'{gk}|{ei}'
                if lk in seen:
                    rows = seen[lk]
                else:
                    if deadline is not None and time.time() > deadline:
                        raise I.Pending('identification for the scopes')
                    if g is None:
                        g = E.Group(cl, work=work, deadline=deadline)
                    st, _, _ = E.pair_states(ev['series'], g, m)
                    rows = np.flatnonzero(st == 0).tolist()
                    if log is not None:
                        with open(log, 'a', encoding='utf-8') as f:
                            f.write(json.dumps(dict(k=lk, rows=rows)) + '\n')
                for r in rows:
                    c = cl[r]
                    if c['benchmark'] == ev['benchmark']:
                        same_w[idx[r]] += windows_on_copy(ev, c, m)
                        found[idx[r]] = True
    by_entity = {}
    for ei, ev in enumerate(evs):
        s = ev['series']
        if F.usable(s['item']):
            site, var, iv, _ = I.identifier_parts(s['item'])
            by_entity.setdefault((ev['benchmark'], site, var), []).append((ei, iv))
    spans_of, notes_of = {}, {}
    for i in need:
        c = copies[i]
        spans, nt = [], []
        if c['scope'] == '去掉测试部分' and c['other'] and F.usable(c['item']):
            site, var, iv, _ = I.identifier_parts(c['item'])
            for ei, eiv in by_entity.get((c['benchmark'], site, var), []):
                if eiv == iv:
                    continue
                ev = evs[ei]
                s = ev['series']
                if s['placeholder'] or not s['on_grid']:
                    nt.append(dict(copy=list(map(str, c['key'])), note='other-frequency window on a placeholder axis not removed'))
                    continue
                for wa, wb in window_us(ev):
                    ia = int(E.period_index_us(np.array([wa]), s['interval'])[0])
                    ib = int(E.period_index_us(np.array([wb]), s['interval'])[0])
                    spans.append((int(E.period_start_us(np.array([ia]), s['interval'])[0]),
                                  int(E.period_start_us(np.array([ib + 1]), s['interval'])[0])))
        spans_of[i], notes_of[i] = spans, nt
    cap = sum(len(copies[i]['vals']) for i in need if (found[i] and same_w[i]) or spans_of[i])
    spill = None
    if state is not None and cap:
        spill = np.lib.format.open_memmap(state / 'scoped.npy', mode='w+', dtype=np.float64, shape=(cap,))
    off, out, notes = 0, {}, []
    for i in need:
        c = copies[i]
        kind = I.apply_scope(c, same_w[i] if found[i] else None, spans_of[i])
        if kind == 'new' and spill is not None:
            n = len(c['vals'])
            require(off + n <= cap, 'Scoped values exceed the planned file')
            spill[off:off + n] = c['vals']
            c['vals'] = spill[off:off + n]
            out[i] = ['new', off, n]
            off += n
        elif kind != 'same':
            out[i] = [kind]
        notes += notes_of[i]
        if not found[i] and c['scope'] != PARTIAL:
            notes.append(dict(copy=list(map(str, c['key'])), note=f"no same series identified for the scope {c['scope']}"))
    if state is not None:
        if spill is not None:
            spill.flush()
        _save_scopes(copies, state, need, out, notes)
    return notes


def _save_scopes(copies, state, need, out, notes):
    meta = lambda c: dict(nvalid=int(c['nvalid']), distinct=int(c['distinct']), first_valid=c['first_valid'],
                          last_valid=c['last_valid'], complete=bool(c['complete']), scoped=c.get('scoped'))
    rec = dict(keys=[_key(c) for c in copies], need=need, complete={str(i): bool(copies[i]['complete']) for i in need},
               out={str(i): v + [meta(copies[i])] for i, v in out.items()}, notes=notes)
    text = json.dumps(rec, ensure_ascii=False, default=_jsonable).encode('utf-8')
    (state / 'scopes.json').write_bytes(text)
    (state / 'scopes.done').write_text(hashlib.sha256(text).hexdigest(), encoding='utf-8')


def _restore_scopes(copies, state):
    done, path = state / 'scopes.done', state / 'scopes.json'
    if not (done.exists() and path.exists() and done.stat().st_size):
        return None
    text = path.read_bytes()
    if done.read_text(encoding='utf-8') != hashlib.sha256(text).hexdigest():
        return None
    rec = json.loads(text)
    require(rec['keys'] == [_key(c) for c in copies], 'The kept scopes belong to other copies')
    spill = np.load(state / 'scoped.npy', mmap_mode='r') if any(v[0] == 'new' for v in rec['out'].values()) else None
    for i in rec['need']:
        copies[i]['complete'] = rec['complete'][str(i)]
    for si, v in rec['out'].items():
        c = copies[int(si)]
        if v[0] == 'nan':
            c['vals'] = E.all_nan(len(c['vals']))
        else:
            require(v[2] == len(c['vals']), 'The kept scope has another length')
            c['vals'] = spill[v[1]:v[1] + v[2]]
        c.update(v[-1])
    return rec['notes']


# ---------------------------------------------------------------- one source

def _groups(copies, work, tag, deadline=None):
    by = {}
    for i, c in enumerate(copies):
        if c['on_grid']:
            by.setdefault((c['key'][1], c['interval'], c['placeholder']), []).append(i)
    out = []
    for n, (k, idx) in enumerate(sorted(by.items(), key=lambda x: str(x[0]))):
        out.append((E.Group([copies[i] for i in idx], work=work, name=f'{tag}_{n}', deadline=deadline), idx))
    off = [i for i, c in enumerate(copies) if not c['on_grid']]
    return out, off


def _states(ev, copies, groups, off, distinct, need_mask=None, hint=None):
    """Pair states of ev against every copy of the source (arrays in the copies' order); hint: see E.pair_states()."""
    n = len(copies)
    state, how, div = np.full(n, 2, np.int8), np.full(n, 5, np.int8), np.full(n, -1, np.int8)
    modes = [None] * n
    for g, idx in groups:
        m = mode_of(ev, g.series[0])
        need = None if need_mask is None else need_mask[idx]
        h_g = np.full(g.n, np.nan) if hint is not None else None
        s, h, d = E.pair_states(ev, g, m, distinct, need_diverge=need, hint=h_g)
        state[idx], how[idx], div[idx] = s, h, d
        if hint is not None:
            hint[idx] = h_g
        for i in idx:
            modes[i] = m
    for i in off:                                       # off-grid copies: the frozen identity() on the values as read
        c = copies[i]
        m = 'periods' if not (ev['placeholder'] or c['placeholder']) else 'none'
        evd = dict(item=ev['item'], values=E.as_dict(ev) if ev['nvalid'] else None, precision=ev['p'] or 1.0)
        csd = E.represent(ev, c, m)
        st, hw = F.identity(evd, csd, distinct)
        state[i], how[i] = E.STATES.index(st), E.HOWS.index(hw)
        div[i] = 1 if hw == 'values_diverge' else 0
        modes[i] = m
    return (state, how, div), modes


def _cannot_diverge(ev, g, mode):
    """Rows of the group whose 50% flag E.pair_states() sets to 0 without comparing (amendment B): every row for mode
    'none', for a comparison by position, or for an evaluation series without valid readings; otherwise the rows whose pair
    cannot reach F.MIN_COMMON valid common readings (the bound cmax of E.scan())."""
    if mode in ('none', 'positions') or not ev['nvalid']:
        return np.ones(g.n, bool)
    kind, cols, evv = E.ev_columns(ev, g, mode)
    cols = cols[np.isfinite(evv)]
    lo, hi = g.valid_range(kind)
    cmax = np.minimum(np.searchsorted(cols, hi, side='right') - np.searchsorted(cols, lo, side='left'), g.nvalid)
    return np.maximum(cmax, 0) < F.MIN_COMMON


def _find_diverging(ev, copies, groups, states, distinct, hint=None):
    """Lazy 50% flag for an incomplete list: an undetermined copy that diverges (section 7, item 2), looked for in batches,
    most disagreeing first by the hint of the pair states (any one serves). Amendment B: a batch in which no pair can reach
    F.MIN_COMMON common readings gets the flag 0 without E.pair_states(), which would give 0; the batches, their order and
    every flag set are those of the frozen search."""
    state, how, div = states
    for g, idx in groups:
        ia = np.asarray(idx)
        und = np.flatnonzero((state[ia] == 2) & (how[ia] != 2) & (div[ia] == -1))
        if hint is not None and und.size:
            hv = hint[ia[und]]
            und = und[np.argsort(np.where(np.isfinite(hv), -hv, np.inf), kind='stable')]
        und = und.tolist()
        if not und:
            continue
        m = mode_of(ev, g.series[0])
        small = _cannot_diverge(ev, g, m)
        for b in range(0, len(und), DIVERGE_BATCH):
            batch = und[b:b + DIVERGE_BATCH]
            if small[batch].all():
                div[ia[batch]] = 0
                continue
            need = np.zeros(g.n, bool)
            need[batch] = True
            s, h, d = E.pair_states(ev, g, m, distinct, need_diverge=need)
            for j in batch:
                div[idx[j]] = d[j]
            if any(d[j] == 1 for j in batch):
                return True
    return False


def _corpus_dicts(ev, copies, picked, modes):
    out = {}
    for r in picked:
        c = copies[r]
        m = modes[r]
        keep = True
        if m == 'positions':
            keep = E.alignment(ev, c)
        out[r] = E.represent(ev, c, m, keep_values=keep)
    return out


def _class_lookup(copies, groups, modes, wins, states, dicts_for):
    """possible(r) for the undetermined copies of a complete list (section 7, item 3). Copies compared by periods are
    grouped by what the frozen copy_classes() reads of them (own data, the complete flag, a valid reading in a target
    window, the last valid reading at or after the earliest window start); the frozen copy_classes() gives the set of a
    group from its first copy and must give the same from its last. Other copies go through copy_classes() one by one."""
    state, how, _ = states
    und = (state == 2) & (how != 2)
    wus = [(int(E.to_us([a])[0]), int(E.to_us([b])[0])) for a, b in F._merge(wins)]
    first = min(a for a, _ in wus)
    key = {}
    for g, idx in groups:
        m = modes[idx[0]]
        rows = np.array([j for j, i in enumerate(idx) if und[i]], dtype=np.int64)
        if not rows.size or m == 'positions':
            continue
        if m == 'none':
            for j in rows.tolist():
                key[idx[j]] = ('none',)
            continue
        has = g.nvalid[rows] > 0
        hit = E.window_hits(g, rows, wus) & has
        late = (E.period_start_us(g.last_valid[rows], g.interval) >= first) & has
        for j, d, h, lt in zip(rows.tolist(), has.tolist(), hit.tolist(), late.tolist()):
            key[idx[j]] = ('periods', d, bool(copies[idx[j]]['complete']), h, lt)
    members = {}
    for i, k in key.items():
        members.setdefault(k, []).append(i)
    sets = {}

    def possible(r):
        k = key.get(r)
        if k is None:
            return F.copy_classes(dicts_for([r])[r], wins)['possible']
        if k not in sets:
            a, b = members[k][0], members[k][-1]
            pa = F.copy_classes(dicts_for([a])[a], wins)['possible']
            require(pa == F.copy_classes(dicts_for([b])[b], wins)['possible'], 'Copies of one class key differ')
            sets[k] = pa
        return sets[k]
    return possible


def _verify(key, evd, s, copies, model_source, out, picked, states, modes, distinct, dicts_for):
    """Section 7, item 5 for one sampled evaluation series. Up to VERIFY_FULL_VALUES valid readings of the copies: the
    frozen classify() on every copy as read. Otherwise the reduced list plus a fixed random sample of other copies (up to
    VERIFY_EXTRA_VALUES readings): every pair state not compared by position equals the frozen identity(), and the frozen
    classify() on that list equals the reduced result. Returns how the series was checked."""
    if sum(int(c['nvalid']) for c in copies) <= VERIFY_FULL_VALUES:
        lst = list(range(len(copies)))
        d = _corpus_dicts(s, copies, lst, modes)
        how_checked = 'every copy'
    else:
        rng = np.random.default_rng(int(hashlib.sha256(key.encode('utf-8')).hexdigest()[:8], 16))
        extra, used = [], 0
        for r in rng.permutation(len(copies)).tolist():
            if r in picked:
                continue
            n = int(copies[r]['nvalid'])
            if len(extra) >= VERIFY_EXTRA_MAX or used + n > VERIFY_EXTRA_VALUES:
                break
            extra.append(r)
            used += n
        lst = sorted(set(picked) | set(extra))
        d = dicts_for(lst)
        state, how, div = states
        for r in lst:
            if modes[r] == 'positions':
                continue
            st, hw = F.identity(evd, d[r], distinct)
            e_st, e_hw = E.STATES[state[r]], E.HOWS[how[r]]
            if e_hw in (None, 'values_diverge'):                    # the 50% flag as far as it was decided
                same_how = hw in ((None, 'values_diverge') if div[r] == -1 else ('values_diverge',) if div[r] == 1 else (None,))
            else:
                same_how = hw == e_hw
            require(st == e_st and same_how, f'A pair state differs from the frozen identity() for {key}, copy {r}')
        how_checked = f'reduced list and {len(extra)} other copies'
    for sens in (False, True):
        ref = F.classify(evd, dict(model_source, series=[d[r] for r in lst]), divergence_as_different=sens)
        require(ref == out['sensitivity' if sens else 'main'], f'Reduced and frozen classify differ for {key}')
    return how_checked


def classify_unit(ev, copies, groups, off, model_source, complete, distinct, verify=False, key=None, trained_mask=None):
    """Main and sensitivity results of one evaluation series for one model whose source has series-level lists, the
    siblings, and how the series was checked (section 7, item 5) when verify. trained_mask: copies with a training record,
    computed once per model (amendment B)."""
    s = ev['series']
    evd = E.ev_dict(s, ev['windows'], ev['release'])
    hint = np.full(len(copies), np.nan)
    states, modes = _states(s, copies, groups, off, distinct, need_mask=None, hint=hint)
    state, how, div = states
    if complete:
        und = (state == 2) & (how != 2) & (div == -1)
        if und.any():
            states, modes = _states(s, copies, groups, off, distinct, need_mask=(state == 2) & (how != 2))
    elif not (state == 1).any():
        _find_diverging(s, copies, groups, states, distinct, hint)
    wins = F.target_windows(evd)
    cache = {}

    def dicts_for(rows):
        need = [r for r in rows if r not in cache]
        cache.update(_corpus_dicts(s, copies, need, modes))
        return cache

    if complete:
        classes = _class_lookup(copies, groups, modes, wins, states, dicts_for)
    else:
        classes = lambda r: F.copy_classes(dicts_for([r])[r], wins)['possible']
    trained = trained_mask if trained_mask is not None else (lambda r: copies[r].get('training') is not None)
    out, picked = {}, set()
    for sens in (False, True):
        p = E.members(states, complete, sens, classes, trained)
        picked |= set(p)
        d = dicts_for(p)
        out['sensitivity' if sens else 'main'] = E.classify_reduced(evd, model_source, d, p, sens)
    sib = np.flatnonzero(states[0] == 1)
    checked = None
    if verify:
        checked = _verify(key or str(s['key']), evd, s, copies, model_source, out, picked, states, modes, distinct, dicts_for)
    return out, sib, checked


def _model_context(copies, groups, shared):
    """Per model: the shared descriptive cache and reuse table of the source (shared), the daily copies and the group
    membership of every copy as arrays (siblings are handled as index arrays)."""
    n = len(copies)
    daily = np.array([c['interval'] == '1D' and not c['placeholder'] and c['on_grid'] for c in copies], dtype=bool)
    grouped = np.zeros(n, dtype=bool)
    garr = []
    for g, idx in groups or ():
        a = np.asarray(idx, dtype=np.int64)
        grouped[a] = True
        garr.append((g, a))
    return dict(shared, daily=daily, grouped=grouped, groups=garr)


def _attach_grids(evs):
    """The grid of each evaluation entry (the valid timestamps of all its evaluation series of one interval) on every one
    of its series, so that the descriptive similarity gathers each group's values once per entry (amendment A)."""
    by = {}
    for ev in evs:
        s = ev['series']
        if s['on_grid'] and not s['placeholder']:
            by.setdefault((ev['entry'], s['interval']), []).append(s)
    for (entry, iv), ss in by.items():
        g = np.unique(np.concatenate([E.us(s)[np.isfinite(s['vals'])] for s in ss]))
        for s in ss:
            s['grid_us'], s['grid_key'] = g, f'{entry}|{iv}'


def _group_fp(g):
    fp = getattr(g, '_similarity_fp', None)
    if fp is None:
        fp = g._similarity_fp = g.fingerprint('period')
    return fp


def _content(c):
    return f"{c.get('data', c['key'])}|{c.get('scoped')}|{c['nvalid']}"


class _Rows:
    """copies[idx[j]] as a sequence, without building the list."""

    def __init__(self, items, idx):
        self.items, self.idx = items, idx

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, j):
        return self.items[int(self.idx[j])]


def _siblings(copies, sib, ctx, s):
    """Siblings in each group (rows), siblings outside the groups, and the content signature used to reuse a result for
    another model whose siblings have the same content (group fingerprints, rows; data, scope and valid readings)."""
    mask = np.zeros(len(copies), dtype=bool)
    mask[sib] = True
    plan = [(g, a, np.flatnonzero(mask[a])) for g, a in ctx['groups']] if s['on_grid'] else []
    plan = [p for p in plan if p[2].size]
    off = np.flatnonzero(mask & ~ctx['grouped']) if s['on_grid'] else sib
    sig = (int(sib.size), tuple((_group_fp(g), hashlib.sha256(rows.tobytes()).hexdigest()) for g, a, rows in plan),
           tuple(sorted(_content(copies[i]) for i in off.tolist())))
    return plan, off, sig


def settle_largest(ids, vals, exact, recompute, band=E.DESC_BAND):
    """E.settle_largest() on arrays: vals approximations (NaN when not computable), exact where already exact; every
    approximation within band of the current largest is replaced by recompute(id) (None -> NaN) until none is left.
    Returns the largest value (None without any) and the number of computable values."""
    vals, exact = vals.copy(), exact.copy()
    while True:
        ok = ~np.isnan(vals)
        if not ok.any():
            return None, 0
        best = vals[ok].max()
        pend = np.flatnonzero(ok & ~exact & (vals >= best - band))
        if not pend.size:
            return float(best), int(ok.sum())
        for j in pend.tolist():
            v = recompute(int(ids[j]))
            vals[j] = np.nan if v is None else v
            exact[j] = True


def _descriptive(ev, copies, plan, off, ctx):
    """The frozen descriptive similarity of an evaluation series that is not daily to its most similar sibling (amendment
    A): siblings in the groups by E.descriptive_rows(), the largest values and every unstable approximation recomputed with
    the frozen similarity_descriptive(), other siblings with the frozen function; siblings on a placeholder axis are not
    computable."""
    s, vc = ev['series'], ev['variable_class']
    freq = E.frozen_freq(s['interval'])
    held = {}

    def frozen(i):
        if 'ev' not in held:
            held['ev'] = E.as_dict(s)
        return F.similarity_descriptive(held['ev'], E.as_dict(copies[i]), freq, vc)
    ids, vals, exact = [], [], []
    for g, a, rows in plan:
        if g.placeholder:
            continue
        r, unstable = E.descriptive_rows(s, g, rows, freq, vc, cache=ctx['cache'])
        ids.append(a[rows])
        for j in np.flatnonzero(unstable).tolist():
            v = frozen(int(a[rows[j]]))
            r[j] = np.nan if v is None else v
        vals.append(r)
        exact.append(unstable)
    rest = np.array([i for i in off.tolist() if not copies[i]['placeholder']], dtype=np.int64)
    if rest.size:
        ids.append(rest)
        vals.append(np.array([np.nan if v is None else v for v in (frozen(i) for i in rest.tolist())], dtype=np.float64))
        exact.append(np.ones(rest.size, dtype=bool))
    if not ids:
        return dict(freq=freq, r=None, computed=0)
    best, computed = settle_largest(np.concatenate(ids), np.concatenate(vals), np.concatenate(exact), frozen)
    return dict(freq=freq, r=best, computed=computed)


def similarity(ev, copies, siblings, cache=None, groups=None, ctx=None):
    """The similarity of an evaluation series to its most similar sibling (design sections 4 and 5; rules sections 2.4 and
    6; amendment A): daily series by the frozen daily measure, other intervals by the frozen descriptive similarity; not
    computable on a placeholder axis, for a daily series compared as read, or without a variable class. None without
    siblings. cache: the daily vectors of every daily copy, per origin (SIMILARITY_CACHE origins kept); ctx: see
    _model_context() (built here when not given). A result is reused for another model whose siblings have the same
    content."""
    sib = np.unique(np.asarray(siblings, dtype=np.int64))
    if not sib.size:
        return None
    s = ev['series']
    why = ('placeholder axis' if s['placeholder'] else 'variable class' if ev['variable_class'] not in ('extensive', 'other')
           else 'compared as read' if s['interval'] == '1D' and not s['on_grid'] else None)
    if why:
        return dict(kind='not computable', reason=why, siblings=int(sib.size))
    if ctx is None:
        ctx = _model_context(copies, groups, dict(cache=E.DescCache(), reuse={}))
    plan, off, sig = _siblings(copies, sib, ctx, s)
    key = (tuple(map(str, s['key'])), ev['variable_class'], sig)
    if key in ctx['reuse']:
        return dict(ctx['reuse'][key])
    if s['interval'] != '1D':
        d = _descriptive(ev, copies, plan, off, ctx)
        out = dict(kind='descriptive', freq=d['freq'], r=d['r'], computed=d['computed'], siblings=int(sib.size),
                   siblings_partial=0 < d['computed'] < sib.size)
    else:
        daily = sib[ctx['daily'][sib]]
        rec = dict(s, windows=ev['windows'])
        if cache is None or not daily.size:
            res = E.best_sibling(rec, _Rows(copies, daily), ev['variable_class'], total_siblings=int(sib.size))
        else:
            origin = min(R.parse_timestamp(a) for a, _ in ev['windows'])
            ck = (origin, ev['variable_class'])
            if ck not in cache:
                if len(cache) >= SIMILARITY_CACHE:
                    cache.pop(next(iter(cache)))
                every = np.flatnonzero(ctx['daily'])
                U, ok = E.daily_vectors(_Rows(copies, every), origin, ev['variable_class'])
                pos = np.full(len(copies), -1, dtype=np.int64)
                pos[every] = np.arange(every.size)
                cache[ck] = (pos, U, ok)
            pos, U, ok = cache[ck]
            res = E.best_sibling(rec, _Rows(copies, daily), ev['variable_class'], total_siblings=int(sib.size),
                                 sibling_vectors=(U, ok, pos[daily]))
        out = dict(kind='daily', **res)
    ctx['reuse'][key] = dict(out)
    return out


def classify_source(source, evs, copies_by_model, models, distinct_by_source, work=None, verify_keys=frozenset(),
                    deadline=None, done=None, sink=None, keep=True):
    """Records of every evaluation series of one source for every model (main, sensitivity, similarity). done: the
    records, or only the keys, already computed (resumed); sink(key, record) receives each new record; keep=False keeps
    only the keys in memory. Stops at the deadline and returns (records, finished)."""
    records = dict(done) if isinstance(done, dict) else dict.fromkeys(done or ())
    _attach_grids(evs)
    shared = dict(cache=E.DescCache(), reuse={})
    for m in models:
        md = models[m]
        ms = E.restrict_model(md, source)
        status = md['sources'].get(source)
        lists = status == 'present' and md['series_listed'].get(source, False) and copies_by_model.get(m)
        copies = copies_by_model.get(m) or []
        todo = [ev for ev in evs if f"{m}|{'|'.join(map(str, ev['series']['key']))}" not in records]
        if not todo:
            continue
        groups, off = _groups(copies, work, f'{source}_{m}', deadline) if lists else ([], [])
        complete = bool(md['series_list_complete'].get(source))
        distinct = frozenset(frozenset(p) for p in distinct_by_source.get(source, []))
        sim_cache = {}
        ctx = _model_context(copies, groups, shared) if lists else None
        trained_mask = np.array([c.get('training') is not None for c in copies], dtype=bool)
        for ev in todo:
            key = f"{m}|{'|'.join(map(str, ev['series']['key']))}"
            if deadline is not None and time.time() > deadline:
                return records, False
            evd = E.ev_dict(ev['series'], ev['windows'], ev['release'])
            if not lists:
                res = dict(main=F.classify(evd, dict(ms, series=[])),
                           sensitivity=F.classify(evd, dict(ms, series=[]), divergence_as_different=True))
                simi, checked = None, ('every copy' if key in verify_keys else None)
            else:
                try:
                    res, sib, checked = classify_unit(ev, copies, groups, off, ms, complete, distinct,
                                                      verify=key in verify_keys, key=key, trained_mask=trained_mask)
                except E.Pending:
                    return records, False
                simi = similarity(ev, copies, sib, sim_cache, groups, ctx) if len(sib) else None
            rec = dict(model=m, entry=ev['entry'], benchmark=ev['benchmark'], row=ev['row'], variable=ev['variable'],
                       tasks=ev['tasks'], freq='D' if ev['series']['interval'] == '1D' else ev['series']['interval'],
                       main=res['main'], sensitivity=res['sensitivity'], similarity=simi, verified=checked)
            records[key] = rec if keep else None
            if sink is not None:
                sink(key, rec)
    return records, True


def verify_keys_for(source, evs, models, k=VERIFY_PER_UNIT, seed=VERIFY_SEED):
    """Fixed random sample of evaluation series per model and source checked against the full classify() (section 7)."""
    out = set()
    h = int(hashlib.sha256(source.encode('utf-8')).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed + h)
    for m in models:
        if not evs:
            continue
        for i in rng.choice(len(evs), size=min(k, len(evs)), replace=False):
            out.add(f"{m}|{'|'.join(map(str, evs[i]['series']['key']))}")
    return frozenset(out)


# ---------------------------------------------------------------- files

def load_context(coding_workbook, cache_dir=None):
    """Coding and definitions: round-1 consensus (sources, models), the round-2 coding (records of the check script; kept
    in cache_dir/records_<sha>.json once computed), the collected files and the benchmark definitions."""
    B = I.B
    table_a, models = I.consensus_models()
    digest = B.sha(Path(coding_workbook))
    cached = Path(cache_dir) / f'records_{digest[:16]}.json' if cache_dir else None
    if cached is not None and cached.exists():
        records = json.loads(cached.read_text(encoding='utf-8'))
    else:
        records = I.coding_records(coding_workbook)
        if cached is not None:
            cached.parent.mkdir(parents=True, exist_ok=True)
            cached.write_text(json.dumps(records, ensure_ascii=False), encoding='utf-8')
    for s, a, b in records['distinct']:
        for m in models:
            models[m]['distinct_entities'].setdefault(s, []).append([a, b])
    entries = B.manifest()
    build = json.loads((I.ROOT / 'evidence/prevalence_v01/coding_v01/material_v2.0/BUILD_v2.0.json').read_text(encoding='utf-8'))
    corpus = B.consensus()[2]
    return dict(table_a=table_a, models=models, records=records, entries=entries, build=build, corpus=corpus,
                tasks=I.benchmark_tasks(entries), terms=I.gift_terms(table_a))


def interval_for(key, ctx):
    iv = I.entry_interval(key, ctx['build'])
    return iv if iv else I.B.inventory_of(key, ctx['entries'], False)['interval']


def sources_in_order(ctx):
    """Every source of table A, then the pseudo-source of series whose membership was left blank."""
    seen = []
    for a in ctx['table_a']:
        for s in I.B.split(a['来源键']):
            if s not in seen:
                seen.append(s)
    return seen + [I.UNASSIGNED]


def prepare_source(ctx, source, scopes=True, work=None, deadline=None, state=None):
    """Evaluation series of one source (every benchmark) and the copies of every model with series-level lists, reading
    only the target columns and the coded columns; scopes=False reads the copies without identifying any series (input
    check before the run). With a work directory, large entries are kept there (I.read_entry), layouts are memory-mapped
    in work/groups, and the scopes of each model are kept in state/<model>; Pending when the deadline passes."""
    B = I.B
    a_by = {a['行号']: a for a in ctx['table_a']}
    recs = ctx['records']['evaluation']
    codes = []
    for a in ctx['table_a']:
        rec = recs.get(a['行号'])
        if rec is not None:
            if any(s == source for _, _, s, _ in rec['series']) or (source == I.UNASSIGNED and
                                                                   len(rec['series']) < rec['rows'] * len(rec['positions'])):
                codes.append(a['行号'])
        elif source in B.split(a['来源键']):
            codes.append(a['行号'])
    rows_of, evs, dropped = {}, [], {}
    for code in codes:
        a = a_by[code]
        key = B.data_key(a['数据位置'], a['条目名（基准中的写法）'])
        iv = interval_for(key, ctx)
        tg = [n for n, _ in I.targets(a, I.entry_names(key, ctx['entries']), ctx['tasks'])]
        rows = I.read_entry(key, ctx['entries'], iv, tg, work, deadline)
        ph = I.placeholder_entry(rows, iv)
        lst, nd = I.evaluation_series(a, rows, recs.get(code), ctx['tasks'], ctx['terms'].get(code), iv, ph, data_key=key)
        rows_of[code] = (rows, iv, ph, tg, key)
        dropped[code] = nd
        evs += [e for e in lst if e['source'] == source]
    twins = {e['series']['key']: e for e in evs}
    layouts = Path(work) / 'groups' if work is not None else None
    copies_by_model, notes, krows = {}, [], {}
    for m, md in ctx['models'].items():
        if md['sources'].get(source) != 'present' or not md['series_listed'].get(source):
            continue
        out = []
        for k in md['entries'].get(source, []):
            coded = I.corpus_rows_of(k, source, ctx['records'])
            if not coded:
                continue
            srow = ctx['records']['copies'][f'{m}|{k}']
            by_twin = {}
            for c in coded:
                by_twin.setdefault(c[3], []).append(c)
            for tw, cl in by_twin.items():
                if tw is not None:
                    rows, iv, ph, names, dkey = rows_of[tw]
                else:
                    if k not in krows:
                        ck = B.data_key(ctx['corpus'][k]['数据位置'], ctx['corpus'][k]['条目名'])
                        iv = interval_for(ck, ctx)
                        names = I.entry_names(ck, ctx['entries'])
                        rows = I.read_entry(ck, ctx['entries'], iv, sorted({names[p - 1] for _, p, _, _ in cl}), work, deadline)
                        krows[k] = (rows, iv, I.placeholder_entry(rows, iv), names, ck)
                    rows, iv, ph, names, dkey = krows[k]
                out += I.copy_series(m, k, source, srow, rows, iv, ph, cl, names, data_key=dkey)
        if scopes:
            st = Path(state) / m if state is not None else None
            notes += [dict(n, model=m) for n in apply_scopes(out, evs, twins, state=st, work=layouts, deadline=deadline)]
        copies_by_model[m] = out
    return evs, copies_by_model, dict(dropped=dropped, notes=notes, entries=codes)


# ---------------------------------------------------------------- the run, source by source

def _work(work):
    return Path(work) if Path(work).is_absolute() else I.ROOT / work


def _subprocess(args, timeout):
    try:
        r = subprocess.run([sys.executable, str(Path(__file__).resolve())] + args, timeout=timeout,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
    except subprocess.TimeoutExpired:
        return PENDING
    return r.returncode


def _truncate(path):
    path = Path(path)
    if path.exists() and path.stat().st_size:
        os.truncate(path, 0)


def _note_layouts(work, source):
    if E.LAYOUT_FILES:
        used = work / 'groups' / f'used_{source}.txt'
        used.parent.mkdir(parents=True, exist_ok=True)
        with open(used, 'a', encoding='utf-8') as f:
            f.write(''.join(Path(p).name + '\n' for p in sorted(E.LAYOUT_FILES)))


def cleanup(work, source=None):
    """Empty the memory-mapped layouts and kept scopes of a finished source, or with source None every file of the work
    directory (after the run). Files are emptied, not removed; an empty file is invalid and rebuilt when needed."""
    work = _work(work)
    if source is None:
        for f in work.rglob('*'):
            if f.is_file():
                _truncate(f)
        return
    used = work / 'groups' / f'used_{source}.txt'
    if used.exists():
        for name in set(used.read_text(encoding='utf-8').split()):
            _truncate(work / 'groups' / name)
            _truncate((work / 'groups' / name).with_suffix('.done'))
    for f in (work / 'scopes' / source).rglob('*') if (work / 'scopes' / source).exists() else ():
        if f.is_file():
            _truncate(f)


def _ready():
    """A run on real data needs the registration records of the rules, of amendment A and of amendment B, and the frozen
    files as amended (amend_prevalence_rules_b_v01.verify_amended_b())."""
    for p in (REGISTRATION_RECORD, AMENDMENT_REGISTRATION, AMENDMENT_B_REGISTRATION):
        require((I.ROOT / p).exists(), f'{p} does not exist: no run on real data')
    import amend_prevalence_rules_b_v01 as AMB
    AMB.verify_amended_b()


def run(coding_workbook, outdir=OUTDIR, budget=170.0, work=WORK):
    """Process sources in order, each in a fresh process (run_one); stops before the budget and is resumed by running
    again. Returns True when every source is finished."""
    _ready()
    t0 = time.time()
    table_a, _ = I.consensus_models()
    for source in sources_in_order(dict(table_a=table_a)):
        if (Path(outdir) / 'sources' / f'{source}.done').exists():
            continue
        left = budget - (time.time() - t0)
        if left < 60:
            return False
        code = _subprocess(['run-one', coding_workbook, str(outdir), source, f'{left - 30:.0f}', str(work)], timeout=left)
        if code == PENDING:
            return False
        require(code == 0, f'The run failed for {source} (exit code {code})')
    return True


def run_one(coding_workbook, outdir, source, budget, work=WORK):
    """One source until it is finished or the budget ends: each record is appended to sources/<source>.jsonl as it is
    computed; sources/<source>.done when finished, after which its layouts and kept scopes are emptied. Returns 0 or
    PENDING."""
    _ready()
    deadline = time.time() + float(budget)
    work = _work(work)
    out = Path(outdir) / 'sources'
    out.mkdir(parents=True, exist_ok=True)
    ctx = load_context(coding_workbook, work)
    path = out / f'{source}.jsonl'
    done = set(_read_jsonl(path, 'key'))
    fin = False
    try:
        evs, copies, info = prepare_source(ctx, source, work=work, deadline=deadline, state=work / 'scopes' / source)
        first = next(iter(ctx['models'].values()))            # the distinct entities are the same for every model
        distinct = {s: [(a, b) for a, b in v] for s, v in first['distinct_entities'].items()}
        with open(path, 'a', encoding='utf-8') as f:
            def sink(key, rec):
                f.write(json.dumps(dict(key=key, **rec), ensure_ascii=False, default=_jsonable) + '\n')
                f.flush()
            rec, fin = classify_source(source, evs, copies, ctx['models'], distinct, work=work / 'groups',
                                       verify_keys=verify_keys_for(source, evs, ctx['models']), deadline=deadline,
                                       done=done, sink=sink, keep=False)
    except I.Pending:
        fin = False
    finally:
        _note_layouts(work, source)
    if not fin:
        return PENDING
    (out / f'{source}.done').write_text(json.dumps(dict(source=source, records=len(rec), info=info), ensure_ascii=False,
                                                   default=_jsonable) + '\n', encoding='utf-8')
    cleanup(work, source)
    return 0


def check_inputs(coding_workbook, out_json, budget=170.0, work=WORK):
    """Input check without any identification or classification: every source's evaluation series (targets, windows,
    series evaluated in no window) and copies (rows read per coded series), one fresh process per source; large entries
    are kept in the work directory for the run. Appends one line per source to out_json; returns False when stopped by the
    budget (run again to continue)."""
    t0 = time.time()
    out = Path(out_json)
    table_a, _ = I.consensus_models()
    done = {r['source'] for r in _read_jsonl(out)}
    for source in sources_in_order(dict(table_a=table_a)):
        if source in done:
            continue
        left = budget - (time.time() - t0)
        if left < 60:
            return False
        code = _subprocess(['check-one', coding_workbook, str(out_json), source, f'{left - 30:.0f}', str(work)], timeout=left)
        if code == PENDING:
            return False
        require(code == 0, f'Input check failed for {source} (exit code {code})')
    return True


def check_one(coding_workbook, out_json, source, budget, work=WORK):
    deadline = time.time() + float(budget)
    out = Path(out_json)
    ctx = load_context(coding_workbook, out.parent)
    t1 = time.time()
    try:
        evs, copies, info = prepare_source(ctx, source, scopes=False, work=_work(work), deadline=deadline)
    except I.Pending:
        return PENDING
    by_bench = {}
    for e in evs:
        by_bench[e['benchmark']] = by_bench.get(e['benchmark'], 0) + 1
    line = dict(source=source, evaluation=by_bench, dropped=info['dropped'],
                placeholder=sorted({e['entry'] for e in evs if e['series']['placeholder']}),
                off_grid=sum(1 for e in evs if not e['series']['on_grid']),
                copies={m: len(c) for m, c in copies.items()},
                copies_off_grid={m: sum(1 for x in c if not x['on_grid']) for m, c in copies.items()},
                copy_readings={m: sum(int(x['nvalid']) for x in c) for m, c in copies.items()},
                seconds=round(time.time() - t1, 1), peak_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
    with open(out, 'a', encoding='utf-8') as f:
        f.write(json.dumps(line, ensure_ascii=False) + '\n')
    return 0


if __name__ == '__main__':
    a = sys.argv[1:]
    if len(a) >= 3 and a[0] == 'check-inputs':
        ok = check_inputs(a[1], a[2], float(a[3]) if len(a) > 3 else 170.0)
        print('finished' if ok else 'stopped before the time budget; run again to continue')
    elif len(a) == 6 and a[0] == 'check-one':
        sys.exit(check_one(*a[1:]))
    elif len(a) >= 3 and a[0] == 'run':
        ok = run(a[1], a[2], float(a[3]) if len(a) > 3 else 170.0)
        print('finished' if ok else 'stopped before the time budget; run again to continue')
    elif len(a) == 6 and a[0] == 'run-one':
        sys.exit(run_one(*a[1:]))
    elif len(a) in (1, 2) and a[0] == 'cleanup-work':
        cleanup(a[1] if len(a) > 1 else WORK)
    else:
        print(__doc__)
