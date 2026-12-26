"""Prevalence of siblings of benchmark series in pretraining corpora: classification, counting, similarity and projection
(frozen with protocol/prevalence_design_v01.json, record protocol/prevalence_design_freeze_record_v01.json; Chinese text
protocol/PREVALENCE_DESIGN_DRAFT_v06.md).

Written and tested on fictitious lists only, before any corpus or benchmark list is opened. Every rule is executable.

Coding: sources, releases and series carry the source's own canonical identifiers (strings), checkable against the source's
registry (a series identifier names the site or page together with the variable and its statistic; renumberings recorded by
the source are written as the current identifier); an identifier the coders cannot map is left empty. Pairs of canonical
identifiers that the source confirms to be distinct entities are listed under distinct_entities. Every corpus copy of a
series is entered with all its records (copy_records()): its own data, a metadata coverage record, and the coverage of its
training record; every points or continuous record states whether it is the copy's complete content, and a continuous
record names its step. Flags are true or false; any other value is refused.

identity(): same, different or undetermined. copy_classes(): the possible time classes of one copy. classify(): category,
possible classes, observed class, evidence, sibling flag, identity conflicts and training-record time. shares(): counts and
bounds. projection(): the sibling effect under one scenario. similarity_daily() (the frozen daily measure, the only one used
for projection, at daily_origin()), sibling_similarity() and similarity_descriptive().
"""
from __future__ import annotations

import bisect
import calendar
import math
import re
import unicodedata
from datetime import date, datetime, timedelta

import numpy as np

CATEGORIES = ('X', 'E', 'F', 'T', 'I', 'S', 'D', 'N', 'U')
PRESENT = ('X', 'E', 'F', 'T')                 # a copy of the series itself is confirmed in the corpus
TIME = ('X', 'E', 'F')                         # time classes a present series can truly have
LEVELS = ('source', 'release', 'series', 'trained')
SIBLING = ('yes', 'no', 'unknown')
TRAINED_TIMES = ('X', 'E', 'F', 'T', 'I')
STATUS = ('present', 'absent', 'undetermined')
BASIS = ('documented', 'metadata')
MODEL_KEYS = ('sources', 'source_basis', 'releases', 'series_listed', 'series_list_complete', 'distinct_entities')
MIN_COMMON, MIN_EQUAL_SHARE, MIN_DISTINCT = 128, 0.99, 16
DIVERGENCE_SHARE = 0.5                         # flag only: fewer than half of at least 128 valid common timestamps agree
CONTEXT_DAYS = 128                             # frozen daily worlds: 128 days before the forecast origin, 127 differences
BINS = (0.3, 0.6)
N_BINS = len(BINS) + 1
SCENARIO_KEYS = ('domain', 'family', 'policy', 'batch')
MAX_GRID = 10_000_000                          # timestamps one continuous record may expand to
FIXED_STEPS = {'S': timedelta(seconds=1), 'T': timedelta(minutes=1), 'min': timedelta(minutes=1), 'H': timedelta(hours=1),
               'h': timedelta(hours=1), 'D': timedelta(days=1), 'W': timedelta(weeks=1)}
MONTH_STEPS = {'M': 1, 'MS': 1, 'ME': 1, 'Q': 3, 'QS': 3, 'QE': 3, 'A': 12, 'Y': 12, 'YS': 12, 'YE': 12}
SEASONAL = {'D': ('weekday', 7), 'H': ('hour_of_week', 168), '30T': ('slot_of_day', 48), '15T': ('slot_of_day', 96),
            '10T': ('slot_of_day', 144), '5T': ('slot_of_day', 288), 'M': ('month', 12), 'Q': ('quarter', 4)}


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def normalise(text):
    """Identifiers and source keys: Unicode NFKC, case-folded, every character that is not a Unicode letter or digit removed
    (letters and digits of every script are kept). An empty result is not a usable identifier."""
    require(isinstance(text, str), 'Identifiers must be strings')
    return ''.join(ch for ch in unicodedata.normalize('NFKC', text).casefold() if ch.isalnum())


def usable(identifier):
    return isinstance(identifier, str) and normalise(identifier) != ''


def _parse(t):
    if isinstance(t, datetime):
        return t
    if isinstance(t, date):
        return datetime(t.year, t.month, t.day)
    return datetime.fromisoformat(t)


def _finite(v):
    """A valid reading: a real number that is finite (None, NaN, infinities and booleans are not readings)."""
    return (isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))
            and math.isfinite(float(v)))


def _round_to(value, precision):
    return round(value / precision) * precision


def same_by_values(a, b, precision_a, precision_b):
    """Values of two series {timestamp: value}: (identical, diagnostics). Only timestamps with a valid reading on both sides
    count (after parsing, whatever their written form). Two readings agree when they differ by at most half the coarser
    published precision plus two units in the last place of the larger magnitude (the floating-point representation only).
    Identical needs at least 128 valid common timestamps, agreement on at least 99% of them, and at least 16 distinct
    agreeing values on each side at the coarser precision (the smaller of the two counts is used, so the order of the two
    series does not matter)."""
    require(precision_a > 0 and precision_b > 0, 'Published precisions must be positive')
    p = max(precision_a, precision_b)
    a, b = ({_parse(t): v for t, v in s.items()} for s in (a, b))
    listed = set(a) & set(b)
    common = sorted(t for t in listed if _finite(a[t]) and _finite(b[t]))
    tol = lambda x, y: 0.5 * p + 2 * float(np.spacing(max(abs(float(x)), abs(float(y)))))
    equal = [t for t in common if abs(float(a[t]) - float(b[t])) <= tol(a[t], b[t])]
    distinct = min(len({_round_to(float(s[t]), p) for t in equal}) for s in (a, b))
    share = len(equal) / len(common) if common else 0.0
    ok = len(common) >= MIN_COMMON and share >= MIN_EQUAL_SHARE and distinct >= MIN_DISTINCT
    return ok, dict(common=len(common), common_listed=len(listed), equal_share=share, distinct_equal_values=distinct)


def identity(ev, cs, distinct=frozenset()):
    """(state, how) for an evaluation series and a corpus series of the same source.
    Both identifiers usable and equal: same ('identifier').
    Both identifiers usable and different (entity evidence): different ('identifier'), unless the values are identical
    (same_by_values()): then the evidence conflicts, and the pair is different only when the source confirms two entities
    (the pair is listed in distinct; 'confirmed_distinct'), else undetermined ('conflict': kept out of every determined
    count and listed for the coders; a renumbering confirmed by the source is unified in the identifiers at coding).
    Otherwise identical values give same ('values'); anything else is undetermined, with 'values_diverge' when at least
    128 valid common timestamps exist and fewer than half of them agree (a flag for the sensitivity analysis only: a
    revision, a unit conversion or a time shift of the same series diverges as well)."""
    ids = usable(ev.get('item')) and usable(cs.get('item'))
    if ids and normalise(ev['item']) == normalise(cs['item']):
        return 'same', 'identifier'
    identical = diverge = False
    if ev.get('values') and cs.get('values'):
        identical, diag = same_by_values(ev['values'], cs['values'], ev['precision'], cs['precision'])
        diverge = not identical and diag['common'] >= MIN_COMMON and diag['equal_share'] < DIVERGENCE_SHARE
    if ids:
        if not identical:
            return 'different', 'identifier'
        if frozenset((normalise(ev['item']), normalise(cs['item']))) in distinct:
            return 'different', 'confirmed_distinct'
        return 'undetermined', 'conflict'
    if identical:
        return 'same', 'values'
    return 'undetermined', 'values_diverge' if diverge else None


def target_windows(ev):
    """The target windows [(start, end)] of the series: the test windows of the benchmark's frozen split, each from its first
    to its last forecast timestamp. Their union is used, never the span from the first to the last window."""
    ws = [(_parse(s), _parse(e)) for s, e in ev.get('windows') or []]
    require(ws and all(s <= e for s, e in ws), 'At least one target window, each with start <= end')
    return ws


def _merge(intervals):
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def _meets_fn(windows):
    ws = _merge(windows)
    ends = [e for _, e in ws]

    def meets(a, b):
        i = bisect.bisect_left(ends, a)
        return i < len(ws) and ws[i][0] <= b
    return meets


def _step(step):
    """('fixed', timedelta) or ('months', n) for a step such as '5T', '15min', 'H', 'D', 'W', 'M', 'Q' or 'A'."""
    m = re.fullmatch(r'(\d*)(S|T|min|H|h|D|W|MS|ME|M|QS|QE|Q|YS|YE|Y|A)', step) if isinstance(step, str) else None
    require(m is not None, f'A continuous coverage names its step (such as 5T, H, D, W, M, Q, A), not {step!r}')
    k = int(m.group(1) or 1)
    require(k >= 1, 'A step is at least one unit')
    unit = m.group(2)
    return ('fixed', FIXED_STEPS[unit] * k) if unit in FIXED_STEPS else ('months', MONTH_STEPS[unit] * k)


def _add_months(t, n, month_end):
    y, m0 = divmod(t.month - 1 + n, 12)
    y, m = t.year + y, m0 + 1
    last = calendar.monthrange(y, m)[1]
    return t.replace(year=y, month=m, day=last if month_end else min(t.day, last))


def _grid(start, end, step):
    """Every timestamp of the step from start to end; the end must lie on the grid. Monthly steps keep the day of the month
    (month ends stay month ends)."""
    kind, size = _step(step)
    out = []
    if kind == 'fixed':
        require((end - start) // size + 1 <= MAX_GRID, 'A continuous coverage spans too many timestamps; split it')
        t = start
        while t <= end:
            out.append(t)
            t += size
    else:
        month_end = start.day == calendar.monthrange(start.year, start.month)[1]
        k = 0
        while True:
            t = _add_months(start, size * k, month_end)
            if t > end:
                break
            out.append(t)
            k += 1
    require(out[-1] == end, 'A continuous coverage must end on its step grid')
    return out


def copy_records(cs):
    """Coverage records of one corpus copy, every one of them counted (none replaces another): its own data (the timestamps
    of 'values' with a valid reading, or else 'timestamps'), complete unless cs['complete'] is False; a metadata 'coverage'
    record; the coverage of its training record. Returns [(name, record)]."""
    recs = []
    stamps = [t for t, v in cs['values'].items() if _finite(v)] if cs.get('values') else list(cs.get('timestamps') or [])
    if stamps:
        recs.append(('own data', dict(kind='points', timestamps=stamps, complete=cs.get('complete', True))))
    if cs.get('coverage') is not None:
        recs.append(('metadata coverage', cs['coverage']))
    if cs.get('training') is not None:
        recs.append(('training record', cs['training'].get('coverage')))
    return recs


def record_parts(rec):
    """(present, full, extent) of one coverage record: the timestamps it establishes; whether it lists the copy's whole
    content (points or continuous with complete=True); for a range its (start, end). points: the listed timestamps.
    continuous: every timestamp of its step from start to end. range (only a start and an end are known): the start and the
    end; nothing lies outside them; the inside is unknown. None: nothing."""
    if rec is None:
        return set(), False, None
    require(isinstance(rec, dict) and rec.get('kind') in ('points', 'continuous', 'range'), 'Unknown coverage kind')
    if rec['kind'] == 'range':
        s, e = _parse(rec['start']), _parse(rec['end'])
        require(s <= e, 'Coverage start after its end')
        return {s, e}, False, (s, e)
    require(isinstance(rec.get('complete'), bool), 'A points or continuous coverage states complete as true or false')
    if rec['kind'] == 'points':
        present = {_parse(t) for t in rec.get('timestamps') or []}
        require(present, 'A points coverage needs timestamps')
    else:
        s, e = _parse(rec['start']), _parse(rec['end'])
        require(s <= e, 'Coverage start after its end')
        present = set(_grid(s, e, rec.get('step')))
    return present, rec['complete'], None


def copy_classes(cs, windows):
    """Possible time classes of one corpus copy from all its records (trained material is in the corpus). The timestamps the
    records establish must belong to the content of every complete record and lie within the start and end of every range;
    otherwise the records contradict each other and the copy is refused. X is certain when an established timestamp lies
    in a target window. Otherwise, with a complete record the content is known: E when every timestamp precedes the
    earliest window, else F. Without one: E possible when no established timestamp reaches the start of the earliest
    window, F when one does or no range bounds the copy, X when the common extent of the ranges meets a window or no range
    bounds the copy. Returns dict(possible, present)."""
    parts = [(name, *record_parts(rec)) for name, rec in copy_records(cs)]
    present = set().union(*(p for _, p, _, _ in parts))
    for name, p, full, extent in parts:
        missing = present - p if full else set()
        if missing:
            raise RuntimeError(f'Records of one copy contradict each other: the complete {name} lacks '
                               f'{min(missing).isoformat()}, which another record establishes; fix the coding')
        outside = [t for t in present if not extent[0] <= t <= extent[1]] if extent is not None else []
        if outside:
            raise RuntimeError(f'Records of one copy contradict each other: {min(outside).isoformat()} lies outside the '
                               f'start and end of the {name}; fix the coding')
    meets = _meets_fn(windows)
    if any(meets(t, t) for t in present):
        return dict(possible={'X'}, present=present)
    first = min(s for s, _ in windows)
    late = any(t >= first for t in present)
    possible = {'F'} if late else {'E'}
    if any(full for _, _, full, _ in parts):
        return dict(possible=possible, present=present)
    extents = [x for _, _, _, x in parts if x is not None]
    if not extents:
        possible |= {'X', 'F'}
    elif meets(max(x[0] for x in extents), min(x[1] for x in extents)):
        possible.add('X')
    return dict(possible=possible, present=present)


def combine_possible(confirmed, optional):
    """Possible time classes of a series whose confirmed copies are present and whose optional copies (series of
    undetermined identity, and copies that incomplete lists may leave out) may be absent: X when any copy can be X; E when
    every confirmed copy can be E; F when every confirmed copy can avoid X and some copy can be F."""
    require(confirmed, 'At least one confirmed copy')
    out = set()
    if any('X' in p for p in confirmed + optional):
        out.add('X')
    if all('E' in p for p in confirmed):
        out.add('E')
    if all(p & {'E', 'F'} for p in confirmed) and any('F' in p for p in confirmed + optional):
        out.add('F')
    return out


def observed_class(present, windows):
    """Class shown by the established timestamps alone: X when one lies in a window, E when all precede the earliest window,
    F otherwise; T without any established timestamp."""
    if not present:
        return 'T'
    meets = _meets_fn(windows)
    if any(meets(t, t) for t in present):
        return 'X'
    first = min(s for s, _ in windows)
    return 'E' if all(t < first for t in present) else 'F'


def record_class(rec, windows):
    """Documented class of one training record (for the training-record time): X when a timestamp it establishes lies in a
    target window (the start and the end of a range included); T for a range whose inside meets a window, and without a
    record; else E when all its timestamps precede the earliest window, F otherwise."""
    if rec is None:
        return 'T'
    present, _, extent = record_parts(rec)
    meets = _meets_fn(windows)
    if any(meets(t, t) for t in present):
        return 'X'
    if extent is not None and meets(*extent):
        return 'T'
    first = min(s for s, _ in windows)
    return 'E' if all(t < first for t in present) else 'F'


def combine(classes):
    """Several training-record classes: X when one is X; else T when one is T; else E when all are E; else F."""
    require(classes and all(c in ('X', 'E', 'F', 'T') for c in classes), 'Time classes X, E, F or T')
    return 'X' if 'X' in classes else 'T' if 'T' in classes else 'E' if all(c == 'E' for c in classes) else 'F'


def _keyed(d, name):
    out = {}
    require(d is None or isinstance(d, dict), f'{name} must map sources to values')
    for k, v in (d or {}).items():
        require(isinstance(k, str), f'{name}: source names are strings, not {k!r}')
        nk = normalise(k)
        require(nk != '' and nk not in out, f'{name}: source keys must stay non-empty and distinct after normalisation')
        out[nk] = v
    return out


def prepare(model):
    """Normalised source keys, corpus series grouped by source, and the checks of the coding: types first (statuses and
    bases from their lists; series_listed, series_list_complete and copy flags true or false; identifiers strings or empty;
    releases lists of strings; distinct_entities pairs of two different usable identifiers), then consistency. classify()
    accepts a prepared or a raw model. model: dict(sources={source: 'present' | 'absent' | 'undetermined'},
    source_basis={source: 'documented' | 'metadata'}, releases={source: [releases listed in the corpus documentation]},
    series_listed={source: bool} (a public series-level list or a training record lists series of the corpus for this
    source), series_list_complete={source: bool} (those lists are complete for the source), distinct_entities={source:
    [[identifier, identifier], ...]} (pairs the source confirms to be distinct entities), series=[corpus copies:
    dict(source, item, values or None, timestamps or None, complete (optional), coverage (optional), precision,
    training (optional: None or dict(coverage=...)))])."""
    if model.get('prepared'):
        return model
    p = {name: _keyed(model.get(name), name) for name in MODEL_KEYS}
    for k, v in p['sources'].items():
        require(v in STATUS, f'sources: status of source {k!r} must be one of {STATUS}, not {v!r}: fix the coding')
    for k, v in p['source_basis'].items():
        require(v in BASIS, f'source_basis of source {k!r} must be one of {BASIS}, not {v!r}: fix the coding')
    for name in ('series_listed', 'series_list_complete'):
        for k, v in p[name].items():
            require(isinstance(v, bool), f'{name} of source {k!r} must be true or false, not {v!r}: fix the coding')
    for k, v in p['releases'].items():
        require(isinstance(v, (list, tuple)) and all(isinstance(r, str) for r in v),
                f'releases of source {k!r} must be a list of strings: fix the coding')
    distinct = {}
    for k, pairs in p['distinct_entities'].items():
        require(isinstance(pairs, (list, tuple)), f'distinct_entities of source {k!r} must be a list of pairs')
        found = set()
        for pair in pairs:
            require(isinstance(pair, (list, tuple)) and len(pair) == 2 and all(usable(x) for x in pair)
                    and normalise(pair[0]) != normalise(pair[1]),
                    f'distinct_entities of source {k!r}: each entry is a pair of two different usable identifiers, not {pair!r}')
            found.add(frozenset(normalise(x) for x in pair))
        distinct[k] = frozenset(found)
    p['distinct_entities'] = distinct
    groups = {}
    for cs in model.get('series') or []:
        require(isinstance(cs.get('source'), str) and normalise(cs['source']) != '', 'A corpus series without a usable source')
        k = normalise(cs['source'])
        require(cs.get('item') is None or isinstance(cs['item'], str),
                f'Corpus series of source {k!r}: identifiers are strings or empty, not {cs.get("item")!r}: fix the coding')
        require(isinstance(cs.get('complete', True), bool),
                f'Corpus series {cs.get("item")!r} of source {k!r}: complete must be true or false, not {cs.get("complete")!r}')
        require(cs.get('training') is None or isinstance(cs['training'], dict), 'A training record is None or dict(coverage=...)')
        groups.setdefault(k, []).append(cs)
    for k in groups:
        require(p['sources'].get(k) == 'present', f'Corpus series listed for a source not coded present ({k})')
        require(p['series_listed'].get(k, False), f'Corpus series listed for a source without a series-level list ({k})')
    for k, complete in p['series_list_complete'].items():
        if complete:
            require(p['series_listed'].get(k, False), f'A complete list must be a series-level list ({k})')
            require(k in groups, f'Source with a complete series-level list that holds none of its series: fix the coding ({k})')
    return dict(p, series_by_source=groups, prepared=True)


def _identities(ev, m, key, divergence_as_different):
    distinct = m['distinct_entities'].get(key, frozenset())
    out = []
    for cs in m['series_by_source'].get(key, []):
        state, how = identity(ev, cs, distinct)
        if divergence_as_different and state == 'undetermined' and how == 'values_diverge':
            state = 'different'
        out.append((cs, state, how))
    return out


def classify(ev, model, divergence_as_different=False):
    """Category, possible time classes, observed class, evidence, sibling flag, identity conflicts and training-record time of
    one evaluation series for one model. ev: dict(source, item, windows=[(start, end), ...], values={timestamp: value} or
    None, precision, release (optional)). divergence_as_different=True gives the pre-specified sensitivity analysis in which
    corpus series whose values diverge (identity() flag) count as different series; the main analysis leaves them
    undetermined.
    Categories (exclusive, decided in this order):
      U  undetermined source: the corpus description does not decide whether the series' original source is included;
      N  none: the source is documented as absent;
      D  dataset level only: the source is in the corpus and no series-level list holds any of its series;
      X, E, F  a corpus series of the same identity exists and its time class is determined: the possible classes, from all
         records of its copies, from corpus series of undetermined identity (which may or may not be this series) and,
         when the lists are not complete for the source, from copies they may leave out, reduce to one;
      T  a corpus series of the same identity exists and its time class is not determined (two or more possible classes);
      I  undetermined at series level: the lists hold series of the source, none is the same series, and a corpus series of
         undetermined identity exists or the lists are not complete for the source;
      S  sibling only: the lists are complete for the source and every series they hold is a different series.
    possible: X, E, F, T: the possible classes; I: the classes the series could have if present (the union over the corpus
    series of undetermined identity, all classes when the lists are not complete); None otherwise. observed: the class the
    established timestamps of the confirmed copies show (observed_class()).
    Evidence: D: 'release' when the documented releases include ev['release'], else 'source'; X, E, F, T: 'trained' when a
    training record holds a copy of the series, else 'series'; S: the same for its siblings; I: 'series'.
    trained_time: the documented class of the training records of the series' own copies (record_class(), combine()); None
    without a record; 'I' when only corpus series of undetermined identity have records; T when those records would change
    the class. conflicts: the corpus identifiers in an unresolved identity conflict with this series (for the coders).
    Sibling flag, independent of the category: 'yes' when the lists hold a different series of the source; else 'no' when
    the source is absent, or the lists are complete and hold no series of undetermined identity; else 'unknown'.
    source_basis: how the source status was found, kept apart from the evidence level."""
    m = prepare(model)
    require(isinstance(ev.get('source'), str), 'The evaluation series names its source')
    require(ev.get('item') is None or isinstance(ev['item'], str), f'Identifiers are strings or empty, not {ev.get("item")!r}')
    key = normalise(ev['source'])
    require(key != '', 'Source names must keep a letter or digit after normalisation')
    status = m['sources'].get(key, 'undetermined')
    out = dict(category=None, possible=None, observed=None, evidence=None,
               source_basis=m['source_basis'].get(key) if status != 'undetermined' else None,
               identity=None, sibling=None, sibling_evidence=None, trained_time=None, conflicts=None)
    if status == 'undetermined':
        return dict(out, category='U', sibling='unknown')
    if status == 'absent':
        return dict(out, category='N', sibling='no')
    windows = target_windows(ev)
    complete = m['series_list_complete'].get(key, False)
    if not m['series_by_source'].get(key):
        release = ev.get('release')
        documented = {normalise(r) for r in m['releases'].get(key, [])} - {''}
        level = 'release' if usable(release) and normalise(release) in documented else 'source'
        return dict(out, category='D', evidence=level, sibling='unknown')
    ident = _identities(ev, m, key, divergence_as_different)
    same = [cs for cs, i, _ in ident if i == 'same']
    different = [cs for cs, i, _ in ident if i == 'different']
    undecided = [cs for cs, i, _ in ident if i == 'undetermined']
    conflicts = sorted(normalise(cs['item']) for cs, _, h in ident if h == 'conflict')
    trained = lambda group: [cs for cs in group if cs.get('training') is not None]
    sibling = 'yes' if different else 'no' if complete and not undecided else 'unknown'
    sib = dict(sibling=sibling, sibling_evidence=('trained' if trained(different) else 'series') if different else None,
               conflicts=conflicts)
    candidates = [copy_classes(cs, windows)['possible'] for cs in undecided]
    if not same:
        if undecided or not complete:
            possible = set().union(*candidates) | (set(TIME) if not complete else set())
            return dict(out, category='I', possible=[c for c in TIME if c in possible], evidence='series',
                        trained_time='I' if trained(undecided) else None, **sib)
        return dict(out, category='S', evidence=sib['sibling_evidence'], **sib)
    how = 'identifier' if any(h == 'identifier' for _, i, h in ident if i == 'same') else 'values'
    conf = [copy_classes(cs, windows) for cs in same]
    possible = combine_possible([c['possible'] for c in conf], candidates + ([set(TIME)] if not complete else []))
    tc = [record_class(cs['training'].get('coverage'), windows) for cs in trained(same)]
    tu = [record_class(cs['training'].get('coverage'), windows) for cs in trained(undecided)]
    if tc:
        trained_time = combine(tc) if combine(tc + tu) == combine(tc) else 'T'
    else:
        trained_time = 'I' if tu else None
    return dict(out, category=next(iter(possible)) if len(possible) == 1 else 'T', possible=[c for c in TIME if c in possible],
                observed=observed_class(set().union(*(c['present'] for c in conf)), windows),
                evidence='trained' if tc else 'series', identity=how, trained_time=trained_time, **sib)


def siblings_of(ev, model, divergence_as_different=False):
    """The corpus series confirmed to be different series of the same source (in the sensitivity analysis, also those whose
    values diverge)."""
    m = prepare(model)
    key = normalise(ev['source'])
    if m['sources'].get(key) != 'present':
        return []
    return [cs for cs, state, _ in _identities(ev, m, key, divergence_as_different) if state == 'different']


def shares(labels, datasets=None, siblings=None, similarity_computable=None, trained_times=None, possible=None, observed=None,
           conflicts=None):
    """Counts and bounds from the categories of N_total evaluation series; optional entries, one per series: datasets,
    siblings ('yes', 'no', 'unknown'), similarity_computable (bool), trained_times (None or X, E, F, T, I), possible (from
    classify(); without it T, I, D and U may be any of X, E, F), observed (the observed class of X, E, F, T) and conflicts
    (the number of unresolved identity conflicts).
    X, E, F: lower bound the series determined in that class; upper bound the series for which the class is possible (D and
    U always; I by the classes its candidates allow). S: [S, S + I + D + U]. Source overlap: X, E, F, T, I, S, D, with U
    added to the upper bound. Sibling flag over all series, and among the confirmed members X, E, F, T (their own
    denominator; undefined without members). By dataset, each share is the mean over the datasets where it is defined,
    reported with the number of those datasets."""
    labels = list(labels)
    require(labels and all(c in CATEGORIES for c in labels), 'Unknown category')
    n = len(labels)
    for name, v in (('datasets', datasets), ('siblings', siblings), ('similarity_computable', similarity_computable),
                    ('trained_times', trained_times), ('possible', possible), ('observed', observed), ('conflicts', conflicts)):
        require(v is None or len(v) == n, f'One entry of {name} per series')
    if siblings is not None:
        require(all(s in SIBLING for s in siblings), 'Unknown sibling flag')
        bad = [(c, s) for c, s in zip(labels, siblings) if (c == 'S' and s != 'yes') or (c == 'N' and s != 'no')
               or (c in ('U', 'D') and s != 'unknown') or (c == 'I' and s == 'no')]
        require(not bad, 'Sibling flags inconsistent with the categories: ' + str(bad[:3]))
    if trained_times is not None:
        require(all(t is None or t in TRAINED_TIMES for t in trained_times), 'Unknown training-record time')
        require(all(t is None for c, t in zip(labels, trained_times) if c in ('S', 'D', 'N', 'U')),
                'Training-record times inconsistent with the categories')
    if possible is None:
        possible = [{c} if c in TIME else set(TIME) if c in ('T', 'I', 'D', 'U') else set() for c in labels]
    else:
        possible = [set(p or ()) for p in possible]
        bad = [(c, sorted(p)) for c, p in zip(labels, possible) if not p <= set(TIME) or (c in TIME and p != {c})
               or (c == 'T' and len(p) < 2) or (c == 'I' and not p) or (c in ('D', 'U') and p not in (set(), set(TIME)))
               or (c in ('S', 'N') and p)]
        require(not bad, 'Possible classes inconsistent with the categories: ' + str(bad[:3]))
        possible = [set(TIME) if c in ('D', 'U') else p for c, p in zip(labels, possible)]
    if observed is not None:
        require(all((o in PRESENT) if c in PRESENT else o is None for c, o in zip(labels, observed)),
                'Observed classes inconsistent with the categories')

    def bounds(ix):
        ls = [labels[i] for i in ix]
        m = len(ls)
        c = {k: ls.count(k) for k in CATEGORIES}
        res = dict(n=m, counts=c, confirmed_members=sum(c[k] for k in PRESENT), undetermined_at_series_level=c['I'])
        for k in TIME:
            res[k] = [c[k] / m, sum(k in possible[i] for i in ix) / m]
        res['S'] = [c['S'] / m, (c['S'] + c['I'] + c['D'] + c['U']) / m]
        seen = sum(c[k] for k in ('X', 'E', 'F', 'T', 'I', 'S', 'D'))
        res['source_overlap'] = [seen / m, (seen + c['U']) / m]
        if observed is not None:
            res['observed_among_T'] = {k: sum(1 for i in ix if labels[i] == 'T' and observed[i] == k) for k in PRESENT}
        if conflicts is not None:
            res['series_with_identity_conflicts'] = sum(1 for i in ix if conflicts[i])
        if similarity_computable is not None:
            res['similarity_computable'] = int(sum(bool(similarity_computable[i]) for i in ix))
        if trained_times is not None:
            tt = [trained_times[i] for i in ix]
            res['trained_time_counts'] = {k: tt.count(k) for k in TRAINED_TIMES} | {'none': tt.count(None)}
        if siblings is not None:
            sb = [siblings[i] for i in ix]
            res['sibling_any'] = [sb.count('yes') / m, (sb.count('yes') + sb.count('unknown')) / m]
            pres = [s for l, s in zip(ls, sb) if l in PRESENT]
            res['sibling_among_present'] = ([pres.count('yes') / len(pres), (pres.count('yes') + pres.count('unknown')) / len(pres)]
                                            if pres else None)
        return res

    out = dict(by_series=bounds(range(n)))
    if datasets is not None:
        groups = {}
        for i, d in enumerate(datasets):
            groups.setdefault(d, []).append(i)
        per = {d: bounds(ix) for d, ix in groups.items()}
        keys = TIME + ('S', 'source_overlap') + (('sibling_any', 'sibling_among_present') if siblings is not None else ())
        by = {}
        for k in keys:
            vals = [per[d][k] for d in per if per[d][k] is not None]
            by[k] = dict(bounds=[float(np.mean([v[j] for v in vals])) for j in (0, 1)] if vals else None, datasets=len(vals))
        out.update(by_dataset=by, datasets=len(per), per_dataset=per)
    return out


def projection(series, lambda_sib, scenario):
    """Projected sibling effect on the evaluation of one model x benchmark, in units of the exposure effect tau, under one
    scenario: the measured domain, model family, policy and batch that produced lambda_sib = {bin: (lower, upper) or None}
    (signed interval ends; None or absent: no coefficient for that bin). series: one dict(category, freq, bin,
    siblings_partial) per evaluation series, bin and siblings_partial from sibling_similarity() (the most similar sibling
    among those whose similarity can be computed, at the origin of the earliest test window).
    Only daily series enter (the coefficients and the similarity are daily); X, E, F, T are seen and excluded.
    main (conditional on the highest similarity observed): N contributes exactly 0; an S whose bin has a coefficient
      contributes that interval; an S without a bin or without a coefficient is counted and left out of the mean; projected
      S with some siblings not computable are counted.
    sensitivity: I, D and U treated as unseen as well, and the missing siblings allowed for: N 0; an S with siblings_partial
      the hull of the intervals of its bin and every higher bin (its true highest similarity can only be higher); other
      projected S their interval; each excluded S [lowest lower, highest upper]; each I, D, U [min(0, lowest lower),
      max(0, highest upper)]. Defined only when every bin has a coefficient.
    Intervals are the means of the lower and of the upper ends and keep their signs (negative coefficients project a
    negative effect); they are ranges implied by the coefficient intervals."""
    require(all(k in scenario for k in SCENARIO_KEYS), 'A scenario names its domain, family, policy and batch')
    require(all(s['category'] in CATEGORIES for s in series), 'Unknown category')
    coef = {b: (float(v[0]), float(v[1])) for b, v in (lambda_sib or {}).items() if v is not None}
    require(all(b in range(N_BINS) for b in coef), 'Similarity bins are 0, 1 and 2')
    require(all(lo <= hi for lo, hi in coef.values()), 'Interval ends out of order')
    daily = [s for s in series if s.get('freq') == 'D']
    counts = dict(series=len(series), not_daily=len(series) - len(daily),
                  daily={c: sum(s['category'] == c for s in daily) for c in CATEGORIES})
    out = dict(scenario={k: scenario[k] for k in SCENARIO_KEYS}, counts=counts)
    if not coef:
        return dict(out, main=None, sensitivity=None, reason='no coefficient for this scenario')
    mean = lambda rows: [float(np.mean([r[0] for r in rows])), float(np.mean([r[1] for r in rows]))] if rows else None
    projected = [s for s in daily if s['category'] == 'S' and s.get('bin') in coef]
    zeros = [(0.0, 0.0)] * counts['daily']['N']
    rows = zeros + [coef[s['bin']] for s in projected]
    s_out = counts['daily']['S'] - len(projected)
    partial = sum(1 for s in projected if s.get('siblings_partial'))
    out['main'] = dict(unseen_confirmed=len(rows) + s_out, projected=len(rows), S_not_projectable=s_out,
                       S_bin_from_part_of_siblings=partial, interval=mean(rows))
    extra = sum(counts['daily'][c] for c in ('I', 'D', 'U'))
    if len(coef) < N_BINS:
        out['sensitivity'] = dict(added_S_not_projectable=s_out, added_I_D_U=extra, widened_partial_S=partial, interval=None,
                                  reason='a similarity bin without coefficient')
        return out
    lo, hi = min(v[0] for v in coef.values()), max(v[1] for v in coef.values())
    upward = lambda b: (min(coef[k][0] for k in range(b, N_BINS)), max(coef[k][1] for k in range(b, N_BINS)))
    wide = (zeros + [upward(s['bin']) if s.get('siblings_partial') else coef[s['bin']] for s in projected]
            + [(lo, hi)] * s_out + [(min(0.0, lo), max(0.0, hi))] * extra)
    out['sensitivity'] = dict(added_S_not_projectable=s_out, added_I_D_U=extra, widened_partial_S=partial, n=len(wide),
                              interval=mean(wide))
    return out


def _transform(x, variable_class):
    """log1p after clipping at 0 for the variable class 'extensive' (as the frozen USGS rule; Wikipedia views are
    non-negative), raw values for 'other' (as GHCN)."""
    require(variable_class in ('extensive', 'other'), 'Variable class must be extensive or other')
    x = np.asarray(x, dtype=np.float64)
    require(np.isfinite(x).all(), 'Non-finite values')
    return np.log1p(np.clip(x, 0.0, None)) if variable_class == 'extensive' else x


def _unit(v):
    v = v - v.mean()
    norm = math.sqrt(float((v * v).sum()))
    return v / norm if norm > 0 else np.zeros_like(v)


def similarity_daily(a, b, origin, variable_class):
    """The frozen measure of this study's daily worlds for two daily series {date or timestamp: value}: the 128 consecutive
    days before the forecast origin (origin - 128 days ... origin - 1 day), both series with a valid reading on every one of
    them; the transform; minus the mean of each position modulo 7 (the day of the week) within the window; the 127 first
    differences, centred and scaled to unit norm (a zero vector when the variance is 0); r is their dot product. None when
    a day is missing or not a valid reading."""
    require(variable_class in ('extensive', 'other'), 'Variable class must be extensive or other')
    o = _parse(origin).date()
    window = [o - timedelta(days=k) for k in range(CONTEXT_DAYS, 0, -1)]
    da, db = ({_parse(t).date(): v for t, v in s.items()} for s in (a, b))
    if not all(d in da and d in db and _finite(da[d]) and _finite(db[d]) for d in window):
        return None
    x, y = (_transform([float(s[d]) for d in window], variable_class).copy() for s in (da, db))
    for v in (x, y):
        for d in range(7):
            v[d::7] -= v[d::7].mean()
    return float(_unit(np.diff(x)) @ _unit(np.diff(y)))


def daily_origin(ev):
    """The forecast origin for the similarity of a daily evaluation series: the first forecast timestamp of its earliest
    test window (one origin per series, whatever the number of windows)."""
    return min(s for s, _ in target_windows(ev))


def sibling_similarity(ev, siblings, variable_class):
    """Highest frozen daily similarity of a daily evaluation series to its siblings (siblings_of()) at daily_origin(ev):
    dict(origin, r, bin, computed, siblings, siblings_partial). r and bin are None when no sibling can be computed;
    siblings_partial is True when some siblings, but not all, can be computed."""
    origin = daily_origin(ev)
    rs = [similarity_daily(ev.get('values') or {}, cs.get('values') or {}, origin, variable_class) for cs in siblings]
    ok = [r for r in rs if r is not None]
    r = max(ok) if ok else None
    return dict(origin=origin.isoformat(), r=r, bin=similarity_bin(r), computed=len(ok), siblings=len(siblings),
                siblings_partial=0 < len(ok) < len(siblings))


def _position(t, freq):
    kind, _ = SEASONAL[freq]
    t = _parse(t)
    if kind == 'weekday':
        return t.weekday()
    if kind == 'hour_of_week':
        return t.weekday() * 24 + t.hour
    if kind == 'slot_of_day':
        minutes = {'30T': 30, '15T': 15, '10T': 10, '5T': 5}[freq]
        return (t.hour * 60 + t.minute) // minutes
    if kind == 'month':
        return t.month - 1
    return (t.month - 1) // 3


def similarity_descriptive(a, b, freq, variable_class):
    """Descriptive similarity for every case without the frozen daily measure (other frequencies, or no forecast origin):
    over the common timestamps with a valid reading on both sides, the transform; seasonal means removed by position (daily:
    day of week; hourly: hour of week; sub-hourly: slot of day; monthly: month; quarterly: quarter; weekly and others: none);
    first differences; Pearson correlation (0 when a variance is 0). None with fewer than MIN_COMMON differences. Not used for
    any projection."""
    require(variable_class in ('extensive', 'other'), 'Variable class must be extensive or other')
    a, b = ({_parse(t): v for t, v in s.items()} for s in (a, b))
    common = sorted(t for t in set(a) & set(b) if _finite(a[t]) and _finite(b[t]))
    if len(common) - 1 < MIN_COMMON:
        return None
    x, y = (_transform([float(s[t]) for t in common], variable_class).copy() for s in (a, b))
    if freq in SEASONAL:
        pos = np.array([_position(t, freq) for t in common])
        for v in (x, y):
            for p in np.unique(pos):
                v[pos == p] -= v[pos == p].mean()
    dx, dy = np.diff(x), np.diff(y)
    dx, dy = dx - dx.mean(), dy - dy.mean()
    den = math.sqrt(float((dx * dx).sum()) * float((dy * dy).sum()))
    return float((dx * dy).sum() / den) if den > 0 else 0.0


def similarity_bin(r):
    if r is None:
        return None
    return 0 if r < BINS[0] else 1 if r < BINS[1] else 2
