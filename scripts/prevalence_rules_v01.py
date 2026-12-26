"""Rules of the addendum to the prevalence design (protocol/PREVALENCE_CLASSIFICATION_RULES_DRAFT_v02.md and later
versions): timestamps and periods (section 2), placeholder time axes (2.4), published precision (3), target windows (4),
copy scopes (5) and the comparison with documented leakage labels (1). Pure functions without file access; the frozen
classification script scripts/prevalence_classify_v01.py is used as it is."""

import bisect
import math
import re
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

INTERVAL = re.compile(r'(\d+)(s|min|h|D|W|M|Q|Y)')
FIXED_SECONDS = {'s': 1, 'min': 60, 'h': 3600, 'D': 86400, 'W': 604800}
US = 1_000_000
DAY_US = 86_400 * US
EPOCH = datetime(1970, 1, 1)
ISO_MONDAY = datetime(1969, 12, 29)                  # Monday of the ISO week that holds 1970-01-01
PLACEHOLDERS = (datetime(1750, 1, 1), datetime(1970, 1, 1))
MIN_PLACEHOLDER_SERIES = 2
MAX_DECIMALS = 10
SPACING_FACTOR = 2
ALIGNMENT_SHARE = 0.99
GIFT_M4 = {'A': 6, 'Q': 8, 'M': 18, 'W': 13, 'D': 14, 'H': 48}
GIFT_BASE = {'M': 12, 'W': 8, 'D': 30, 'H': 48, 'T': 48, 'S': 60}
GIFT_TERMS = {'short': 1, 'medium': 10, 'long': 15}
GIFT_TEST_SPLIT = 0.1
GIFT_MAX_WINDOW = 20
GIFT_KEY = {'Y': 'A', 'Q': 'Q', 'M': 'M', 'W': 'W', 'D': 'D', 'h': 'H', 'min': 'T', 's': 'S'}
SCOPES = ('全部', '测试窗口之前', '去掉测试部分', '部分（未说明哪部分）')
CATEGORIES = ('X', 'E', 'F', 'T', 'I', 'S', 'D', 'N', 'U')
GROUPS = ('contradicted', 'outside', 'unexposed')
UNIT_CLASSES = ('determined_contradiction', 'possible_contradiction', 'outside_only', 'undetermined', 'unexposed')
LABEL_KINDS = ('A', 'B')


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


# ---------------------------------------------------------------- 2. timestamps

def parse_timestamp(t):
    """A naive datetime from ISO 8601 text, a date, a datetime, a numpy datetime64 or a pandas Timestamp. Values with a time
    zone are converted to UTC and the zone is dropped (2.1); values without one are read as written."""
    if isinstance(t, pd.Timestamp):
        t = t.to_pydatetime(warn=False)
    elif isinstance(t, np.datetime64):
        t = pd.Timestamp(t).to_pydatetime(warn=False)
    elif isinstance(t, str):
        s = t.strip()
        if s.endswith('Z'):
            s = s[:-1] + '+00:00'
        t = pd.Timestamp(s).to_pydatetime(warn=False)
    elif isinstance(t, date) and not isinstance(t, datetime):
        t = datetime(t.year, t.month, t.day)
    require(isinstance(t, datetime), f'Not a timestamp: {t!r}')
    if t.tzinfo is not None:
        t = t.astimezone(timezone.utc).replace(tzinfo=None)
    return t


def parse_interval(interval):
    """(count, unit) of an interval of the coding material, such as '15min', '1h', '1D', '1W', '1M', '1Q', '1Y' or '10s'."""
    m = INTERVAL.fullmatch(str(interval))
    require(m is not None and int(m.group(1)) >= 1, f'Unknown interval: {interval!r}')
    return int(m.group(1)), m.group(2)


def _us(delta):
    return delta.days * DAY_US + delta.seconds * US + delta.microseconds


def period_index(t, interval):
    """Integer index of the period of the interval that holds the timestamp (2.3): fixed intervals of at most one day
    floored from midnight (from 1970-01-01 00:00 when they do not divide a day; for intervals that divide a day both give the
    same periods); one week: the ISO week (Monday to Sunday); other fixed intervals floored from 1970-01-01 00:00; months,
    quarters and years (with any multiple): the calendar month, quarter and year."""
    n, unit = parse_interval(interval)
    t = parse_timestamp(t)
    if unit == 'M':
        return t.year * 12 + t.month - 1
    if unit == 'Q':
        return t.year * 4 + (t.month - 1) // 3
    if unit == 'Y':
        return t.year
    if unit == 'W' and n == 1:
        return _us(t - ISO_MONDAY) // (7 * DAY_US)
    return _us(t - EPOCH) // (n * FIXED_SECONDS[unit] * US)


def period_start(index, interval):
    """Start of the period with this index (inverse of period_index)."""
    index = int(index)
    n, unit = parse_interval(interval)
    if unit == 'M':
        y, m = divmod(index, 12)
        return datetime(y, m + 1, 1)
    if unit == 'Q':
        y, q = divmod(index, 4)
        return datetime(y, 3 * q + 1, 1)
    if unit == 'Y':
        return datetime(index, 1, 1)
    if unit == 'W' and n == 1:
        return ISO_MONDAY + timedelta(days=7 * index)
    return EPOCH + timedelta(microseconds=index * n * FIXED_SECONDS[unit] * US)


def period_end(index, interval):
    """End (exclusive) of the period with this index."""
    n, unit = parse_interval(interval)
    if unit in ('M', 'Q', 'Y') or (unit == 'W' and n == 1):
        return period_start(index + 1, interval)
    return period_start(index, interval) + timedelta(seconds=n * FIXED_SECONDS[unit])


def map_to_periods(timestamps, interval):
    """The period starts of a series' timestamps (2.3), or None when two of them fall in one period: such a series keeps
    its timestamps as read."""
    idx = [period_index(t, interval) for t in timestamps]
    if len(set(idx)) < len(idx):
        return None
    return [period_start(i, interval) for i in idx]


def is_placeholder_axis(starts, interval):
    """2.4: an entry of at least two series that all start at one timestamp lying in the period (of the entry's interval)
    that holds 1750-01-01 00:00 or 1970-01-01 00:00."""
    starts = [parse_timestamp(s) for s in starts]
    if len(starts) < MIN_PLACEHOLDER_SERIES or len(set(starts)) != 1:
        return False
    k = period_index(starts[0], interval)
    return any(k == period_index(p, interval) for p in PLACEHOLDERS)


def positions(timestamps, interval):
    """Positions on a placeholder comparison (2.4): the number of periods of the interval from the copy's first listed
    timestamp. The timestamps must be listed in increasing order."""
    idx = [period_index(t, interval) for t in timestamps]
    require(all(a < b for a, b in zip(idx, idx[1:])), 'Timestamps must be listed in increasing order, one per period')
    return [i - idx[0] for i in idx] if idx else []


def comparison_mode(interval_ev, placeholder_ev, interval_cs, placeholder_cs):
    """How an evaluation series and a corpus series are compared (2.3, 2.4): 'periods' when neither is on a placeholder
    axis; 'positions' when one is and the intervals are equal; 'none' (no common timestamps, and the corpus series' own
    data establish no timestamp on the evaluation series' axis) when one is and the intervals differ."""
    if not (placeholder_ev or placeholder_cs):
        return 'periods'
    return 'positions' if parse_interval(interval_ev) == parse_interval(interval_cs) else 'none'


def aligned(common, equal_share):
    """Alignment check of a position comparison (2.4) from the diagnostics of the frozen same_by_values(): at least one
    common position with a valid reading on both sides and agreement on at least 99% of them."""
    return common >= 1 and equal_share >= ALIGNMENT_SHARE


# ---------------------------------------------------------------- 3. published precision

def _valid(values):
    if isinstance(values, np.ndarray) and values.dtype.kind in 'fiu':
        v = values.astype(np.float64, copy=False)
        return v[np.isfinite(v)]
    out = []
    for v in values:
        if isinstance(v, (bool, np.bool_)) or v is None:
            continue
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f):
            out.append(f)
    return np.asarray(out, dtype=np.float64)


def storage_kind(column_kind, values):
    """3.1: 'float32' for a single-precision column, or a 64-bit float column in which every valid reading of the series
    is exactly a single-precision number; 'float64' for other floats, numbers read from text included; 'int' for an
    integer column."""
    require(column_kind in ('float32', 'float64', 'int', 'text'), f'Unknown column kind {column_kind!r}')
    if column_kind in ('float32', 'int'):
        return column_kind
    if column_kind == 'float64' and values.size:
        with np.errstate(over='ignore'):
            if np.array_equal(values.astype(np.float32).astype(np.float64), values):
                return 'float32'
    return 'float64'


def spacing(x, kind):
    """Spacing of the storage kind at |x| (distance to the next representable number); 0 for integers."""
    x = np.abs(np.asarray(x, dtype=np.float64))
    if kind == 'int':
        return np.zeros_like(x)
    if kind == 'float32':
        return np.spacing(x.astype(np.float32)).astype(np.float64)
    return np.spacing(x)


def published_precision(values, column_kind):
    """Section 3: p = max(d, f). d = 10^-k for the smallest k in 0..10 with every valid reading within twice the storage
    spacing of its value rounded to k decimals (10^-10 when none); f = the storage spacing at the largest absolute reading
    (0 for integers). None without a valid reading."""
    v = _valid(values)
    if not v.size:
        return None
    kind = storage_kind(column_kind, v)
    if kind == 'int':
        return dict(p=1.0, d=1.0, f=0.0, k=0, kind=kind)
    sp = spacing(v, kind)
    d, k = 10.0 ** -MAX_DECIMALS, None
    for kk in range(MAX_DECIMALS + 1):
        if np.all(np.abs(v - np.round(v, kk)) <= SPACING_FACTOR * sp):
            d, k = 10.0 ** -kk, kk
            break
    f = float(spacing(np.max(np.abs(v)), kind))
    return dict(p=max(d, f), d=d, f=f, k=k, kind=kind)


# ---------------------------------------------------------------- 4. target windows

def gift_eval_windows(length, min_length, interval, name, terms):
    """4.1: index windows [(first, last)] of one series of a GIFT-Eval dataset configuration: for each term, prediction
    length = term multiplier x base length (the M4 table when 'm4' is in the name), windows = 1 for M4, else
    min(max(1, ceil(0.1 x shortest series length / prediction length)), 20) computed as in D20 data.py; the last prediction
    length x windows timestamps, in contiguous windows."""
    _, unit = parse_interval(interval)
    key = GIFT_KEY[unit]
    m4 = 'm4' in name
    table = GIFT_M4 if m4 else GIFT_BASE
    require(key in table, f'GIFT-Eval has no prediction length for {interval} ({name})')
    out = []
    for term in terms:
        pl = GIFT_TERMS[term] * table[key]
        w = 1 if m4 else min(max(1, math.ceil(GIFT_TEST_SPLIT * int(min_length) / pl)), GIFT_MAX_WINDOW)
        start = length - pl * w
        require(start >= 0, f'Series shorter than the test part of {name} ({term})')
        out += [(start + k * pl, start + (k + 1) * pl - 1) for k in range(w)]
    return out


def _offset(step, freq):
    if isinstance(step, str):
        return pd.tseries.frequencies.to_offset(step)
    return pd.tseries.frequencies.to_offset(freq) * step


def fev_windows(timestamps, horizon, num_windows=1, initial_cutoff=None, window_step_size=None, min_context_length=1,
                freq=None):
    """4.2: index windows [(first, last)] in which fev evaluates one series (fev Task at the pinned commit). Cutoffs
    c_k = initial_cutoff + k x window_step_size (defaults: window_step_size = horizon, initial_cutoff = -horizon -
    (num_windows - 1) x window_step_size). Integer cutoffs index the series as Python slices (y[:c] past, y[c:c+horizon]
    future); date cutoffs: the timestamps up to and including the cutoff are past, the next horizon timestamps the window,
    and cutoff k adds k times the step (k = 0 adds nothing). A window holds the series only with at least
    min_context_length past timestamps and horizon future timestamps."""
    L = len(timestamps)
    num_windows = 1 if num_windows is None else int(num_windows)
    min_ctx = 1 if min_context_length is None else int(min_context_length)
    step = horizon if window_step_size is None else window_step_size
    initial = initial_cutoff
    if initial is None:
        require(isinstance(step, int), 'Without initial_cutoff the step must be an integer')
        initial = -horizon - (num_windows - 1) * step
    out = []
    if isinstance(initial, int) and not isinstance(initial, bool):
        require(isinstance(step, int), 'An integer cutoff needs an integer step')
        for k in range(num_windows):
            c = initial + k * step
            past = min(c, L) if c >= 0 else max(L + c, 0)
            if past >= min_ctx and past + horizon <= L:
                out.append((past, past + horizon - 1))
        return out
    ts = [pd.Timestamp(parse_timestamp(t)) for t in timestamps]
    require(all(a < b for a, b in zip(ts, ts[1:])), 'Timestamps must increase')
    start = pd.Timestamp(initial)
    off = _offset(step, freq) if num_windows > 1 else None
    for k in range(num_windows):
        cutoff = start if k == 0 else start + k * off
        past = bisect.bisect_right(ts, cutoff)
        if past >= min_ctx and past + horizon <= L:
            out.append((past, past + horizon - 1))
    return out


def windows_to_timestamps(windows, timestamps):
    """[(first timestamp, last timestamp)] of index windows over a series' timestamps."""
    return [(timestamps[a], timestamps[b]) for a, b in windows]


# ---------------------------------------------------------------- 5. copy scopes

def scope_timestamps(own, scope, same_windows=None):
    """Section 5. own: the copy series' timestamps with a valid reading, on the comparison axis, in increasing order.
    same_windows: [(start, end)] target windows of the evaluation series that is the same series in the referenced benchmark
    (None when none is identified: before-the-window then establishes no timestamp, removal removes nothing). Returns
    (timestamps the own data establish, complete flag override or None); 'part' establishes no timestamp. Windows of the
    same site and variable at other intervals are removed with remove_other_frequency_spans()."""
    require(scope in SCOPES, f'Unknown scope {scope!r}')
    if scope == '全部':
        return list(own), None
    if scope == '部分（未说明哪部分）':
        return [], False
    if scope == '测试窗口之前':
        if not same_windows:
            return [], False
        first = min(s for s, _ in same_windows)
        return [t for t in own if t < first], None
    keep = list(own)
    if same_windows:
        keep = [t for t in keep if not any(s <= t <= e for s, e in same_windows)]
    return keep, None


def remove_other_frequency_spans(own_periods, spans):
    """Copy timestamps whose period [start, end) meets a span [start, end) of another-frequency window are removed (5).
    own_periods: [(timestamp, period_start, period_end)]."""
    return [t for t, a, b in own_periods if not any(a < e and s < b for s, e in spans)]


# ---------------------------------------------------------------- 1. labels

def label_group(category, possible, kind):
    """1.3: (determined group or None, groups possible). Groups: contradicted, outside (exposure outside the label's
    definition), unexposed."""
    require(category in CATEGORIES and kind in LABEL_KINDS, 'Unknown category or label kind')
    p = set(possible or ())
    if kind == 'A':
        if category == 'X':
            return 'contradicted', {'contradicted'}
        if category in ('E', 'F', 'S'):
            return 'outside', {'outside'}
        if category == 'T':
            return ('outside', {'outside'}) if 'X' not in p else (None, {'contradicted', 'outside'})
        if category == 'N':
            return 'unexposed', {'unexposed'}
        if category == 'I':
            return None, ({'contradicted'} if 'X' in p else set()) | {'outside', 'unexposed'}
        return None, set(GROUPS)
    if category in ('X', 'E', 'F', 'T'):
        return 'contradicted', {'contradicted'}
    if category == 'S':
        return 'outside', {'outside'}
    if category == 'N':
        return 'unexposed', {'unexposed'}
    return None, set(GROUPS)


def label_bounds(rows, kind):
    """rows: [(category, possible)]. Lower bound: series determined in the group; upper bound: plus the undetermined series
    for which the group is possible. Counts and shares."""
    n = len(rows)
    lo = dict.fromkeys(GROUPS, 0)
    hi = dict.fromkeys(GROUPS, 0)
    for c, p in rows:
        g, poss = label_group(c, p, kind)
        if g is not None:
            lo[g] += 1
            hi[g] += 1
        else:
            for h in poss:
                hi[h] += 1
    share = lambda x: x / n if n else None
    return dict(n=n, **{g: dict(lower=lo[g], upper=hi[g], lower_share=share(lo[g]), upper_share=share(hi[g])) for g in GROUPS})


def unit_class(rows, kind):
    """1.4 item 2, in this order: determined_contradiction, possible_contradiction, outside_only, undetermined, unexposed."""
    groups = [label_group(c, p, kind) for c, p in rows]
    if any(g == 'contradicted' for g, _ in groups):
        return 'determined_contradiction'
    if any(g is None and 'contradicted' in poss for g, poss in groups):
        return 'possible_contradiction'
    if any(g == 'outside' for g, _ in groups):
        return 'outside_only'
    if any(g is None for g, _ in groups):
        return 'undetermined'
    return 'unexposed'
