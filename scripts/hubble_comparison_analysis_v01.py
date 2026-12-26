"""Analysis of the Hubble comparison evaluation (design protocol/HUBBLE_COMPARISON_EVAL_DESIGN_v03_en.md).

Stages; each writes one JSON file (export writes one file of item scores per model):
  export      the item scores of every complete model-task pair of the given models, each pair re-verified as the
              runner verifies it: SCORES_<model>.csv.gz with SCORES_<model>.csv.gz.sources.json (section 15).
  env-check   section 5 for one model: its accuracies against its own rows of the public table; no other row of
              the table is converted to a number.
  code-check  section 8: the registered results of the 1B/100B evaluation (osf.io/c9y82) recomputed from their
              stored item scores with the registered analysis, scripts/hubble_eval_analysis_v02.py.
  calibrate   sections 8, 9 and 13 from the six calibration configurations only, with the environment checks of
              their models of section 2 and the calibration without those whose check was not passed; reads no item
              score, no environment check and no public-table row of a held-out model; writes CALIBRATION.json.
  held-out    sections 10, 11 and 13; first checks CALIBRATION.json against the SHA-256 given on the command line.
  report      the judgement of section 10.3 with the replication checks and the code check, the same for
              acc_mutual_info, and the results without the models whose environment check was not passed.

The resampling, the percentile and rectangle intervals and the per-configuration hypotheses are those of the
registered analysis (imported unchanged); this module adds the comparisons, the margin rules and the timing contrasts.

    python -I scripts/hubble_comparison_analysis_v01.py export --root <evaluation root> --mapping <mapping> \
        --roles 1b500b_p,1b500b_s --out-dir <dir>
    python -I scripts/hubble_comparison_analysis_v01.py env-check --scores <dir>/SCORES_<model>.csv.gz --role <model> \
        --mapping <mapping> --table <testset.csv> --out ENV_CHECK.json
    python -I scripts/hubble_comparison_analysis_v01.py code-check --registered-scores <SCORES.csv.gz> \
        --registered-result <RESULT.json> --mapping <mapping> --table <testset.csv> --out CODE_CHECK.json
    python -I scripts/hubble_comparison_analysis_v01.py calibrate --scores-dir <dir> --registered-scores <SCORES.csv.gz> \
        --mapping <mapping> --table <testset.csv> --env-checks <dir> --out CALIBRATION.json
    python -I scripts/hubble_comparison_analysis_v01.py held-out --scores-dir <dir> --registered-scores <SCORES.csv.gz> \
        --mapping <mapping> --calibration CALIBRATION.json --calibration-sha256 <hex> --env-checks <dir> --out HELDOUT.json
    python -I scripts/hubble_comparison_analysis_v01.py report --code-check CODE_CHECK.json \
        --calibration CALIBRATION.json --held-out HELDOUT.json --out REPORT.json
"""
import argparse
import csv
import datetime
import gzip
import io
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hubble_comparison_common_v01 as C  # noqa: E402
import hubble_comparison_runner_v01 as R  # noqa: E402
import hubble_eval_analysis_v02 as REG  # noqa: E402  (the registered analysis: resampling, intervals, hypotheses)

ANALYSIS_VERSION = 'hubble_comparison_analysis_v01'
DRAWS = 10000
SEED = 20261219
SCORE_COLUMNS = REG.SCORE_COLUMNS
GRID = tuple(0.5 * k for k in range(25))             # 0, 0.5, ..., 12
B_MAIN = 3.0
B_CONSERVATIVE = 5.9625
B_STAR_COVERAGE = 0.90
COVERAGE_MIN = 0.85
ERROR_MAX = 0.05
DECLARATION_FLOOR = 0.20
ZERO_GAP_MAX = 0.05
C1_MIN = 31
TOL = 1e-9
CODE_CHECK_KEYS = ('pairs_present', 'pairs_with_other_item_count', 'alpha', 'rows', 'sets', 'format_differences',
                   'model_accuracies', 'hypotheses', 'h6', 'k4_reading', 'environment_check')
SECONDARY_KEYS = ('rows', 'sets', 'format_differences', 'hypotheses')


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def primary_metric(task):
    return C.TASKS[task]['metric']


def mutual_info_metric(task):
    """The secondary metric of section 13, on the rows that list it."""
    return 'acc_mutual_info' if task in C.MUTUAL_INFO_ROWS else None


def row_metrics(task):
    return (primary_metric(task),) + (('acc_mutual_info',) if task in C.MUTUAL_INFO_ROWS else ())


# ------------------------------------------------------------------------------------------------------------ export
def export_scores(root, mapping_dir, out_dir, roles):
    """One file of item scores per model, in the format of the registered analysis (role, task, doc_id, metrics)."""
    mapping = R.load_mapping_with_hash(mapping_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = {}
    for role in roles:
        spec = R.model_spec('hubble', role=role)
        sources = {}
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator='\n')
        w.writerow(('role', 'task', 'doc_id') + SCORE_COLUMNS)
        for task in C.TASK_ORDER:
            rep = R.inspect_pair(root, role, task, mapping, spec)
            if len(rep['valid']) != 1:
                sources[f'{role}/{task}'] = dict(complete=False, reason='no single complete attempt; invalid: ' +
                                                 '; '.join(f"{e['attempt']}: {e['reason']}" for e in rep['invalid']))
                continue
            attempt = rep['valid'][0]['attempt']
            adir = R.pair_dir(root, role, task) / attempt
            manifest_path = R.pair_dir(root, role, task) / (attempt + '.manifest.json')
            mdir = adir / 'lm_eval_output' / C.sanitize_model_name(R.model_name_from_args(spec['model_args']))
            sfile = sorted(mdir.glob(f'samples_{task}_*.jsonl'))
            assert len(sfile) == 1
            rows = {}
            with open(sfile[0], encoding='utf-8', newline='\n') as f:
                for line in f:
                    s = json.loads(line)
                    rows[s['doc_id']] = s
            n = C.TASKS[task]['n']
            assert sorted(rows) == list(range(n))
            for i in range(n):
                s = rows[i]
                w.writerow((role, task, i) + tuple(('' if c not in s else repr(float(s[c]))) for c in SCORE_COLUMNS))
            sources[f'{role}/{task}'] = dict(complete=True, attempt=attempt,
                                             manifest_sha256=C.sha256_file(manifest_path),
                                             samples_file=str(sfile[0].relative_to(Path(root))),
                                             samples_sha256=C.sha256_file(sfile[0]))
        data = buf.getvalue().encode('utf-8')
        path = out_dir / f'SCORES_{role}.csv.gz'
        with open(path, 'wb') as f:
            f.write(gzip.compress(data, mtime=0))
        record = dict(analysis=ANALYSIS_VERSION, stage='export', written_utc=utc_now(), role=role,
                      mapping_manifest_sha256=mapping['manifest_sha256'], scores_file=path.name,
                      scores_sha256=C.sha256_file(path), scores_csv_sha256=C.sha256_bytes(data), sources=sources)
        C.write_json_atomic(Path(str(path) + '.sources.json'), record)
        records[role] = record
    return records


def read_model_scores(scores_dir, roles):
    """{(role, task): {metric: array of 0/1 scores in doc_id order}} for the complete pairs of the given models only."""
    out = {}
    for role in roles:
        path = Path(scores_dir) / f'SCORES_{role}.csv.gz'
        if not path.exists():
            continue
        for (r, task), arrays in REG.read_scores(path).items():
            assert r == role, (path, r)
            if arrays:
                out[(role, task)] = arrays
    return out


def read_registered_scores(path, roles=('P', 'S'), check_pin=True):
    """P and S of the registered evaluation; check_pin=False only in the tests on simulated scores."""
    if check_pin and C.sha256_file(path) != C.REGISTERED_SCORES_SHA256:
        raise SystemExit('the registered item scores differ from their pin')
    return {k: v for k, v in REG.read_scores(path).items() if k[0] in roles and v}


# ------------------------------------------------------------------------------------------------- environment check
def read_table_rows(path, model, check_pin=True):
    """Level means (points) of one model of the public table; rows of other models are skipped before any number is
    read from them. check_pin=False only in the tests."""
    if check_pin and C.sha256_file(path) != C.PUBLIC_TABLE_SHA256:
        raise SystemExit('public table differs from its pin')
    cells = {}
    with open(path, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['model'] != model:
                continue
            key = (r['task'], int(r['duplicates']), r['metric'])
            assert key not in cells
            cells[key] = float(r['mean']) * 100.0
    if not cells:
        raise SystemExit('no row of the public table for ' + model)
    return cells


def environment_check(scores, role, mapping, table_path, check_pin=True):
    """The rule of section 5 of the registered design, for one model against its own rows."""
    cells = read_table_rows(table_path, C.table_name(role), check_pin=check_pin)
    rows_out, cell_out, missing = [], [], []
    for task, table_task, member in C.table_rows():
        metric = primary_metric(task)
        arrays = scores.get((role, task))
        if not arrays or metric not in arrays:
            missing.append(f'{role}/{task}')
            continue
        values = arrays[metric] * 100.0
        sel = [r for r in mapping['rows'][task] if (member == 'first' and r['member'] in ('item', 'first')) or
               (member == 'second' and r['member'] == 'second')]
        level_of = np.array([r['pair_level'] for r in sel])
        vals = values[[r['doc_id'] for r in sel]]
        ours_all = float(vals.mean())
        table_all = sum(C.LEVEL_COUNTS[d] * cells[(table_task, d, metric)] for d in C.LEVELS) / C.ROWS_PER_SET
        for d in C.LEVELS:
            ours = float(vals[level_of == d].mean())
            tab = cells[(table_task, d, metric)]
            cell_out.append(dict(row=table_task, level=d, n=int((level_of == d).sum()), this_environment=ours,
                                 public_table=tab, difference=ours - tab, within_1_point=abs(ours - tab) <= 1.0 + TOL))
        rows_out.append(dict(row=table_task, task=task, metric=metric, n=len(sel), this_environment=ours_all,
                             public_table_item_weighted=table_all, difference=ours_all - table_all,
                             within_half_point=abs(ours_all - table_all) <= 0.5 + TOL))
    if missing:
        return dict(role=role, status='not_evaluable', reason='no complete output of ' + ', '.join(missing),
                    row_table=rows_out, cell_table=cell_out)
    n_within = sum(c['within_1_point'] for c in cell_out)
    passed = all(r['within_half_point'] for r in rows_out) and n_within >= 65
    return dict(role=role, status='passed' if passed else 'not_passed',
                rows_within_half_point=sum(r['within_half_point'] for r in rows_out), rows=len(rows_out),
                cells_within_1_point=n_within, cells=len(cell_out),
                rule='every row within 0.5 points (all items, the table item-weighted over levels) and at least 65 '
                     'of the 72 level cells within 1.0 point', row_table=rows_out, cell_table=cell_out)


# ------------------------------------------------------------------------------------------------------- code check
def numbers_equal(a, b, path='', out=None, tol=TOL):
    """Differences between two JSON values: numbers within tol (absolute, or relative for large values)."""
    out = [] if out is None else out
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, str) or isinstance(b, str):
        if a != b:
            out.append(path)
        return out
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        fa, fb = float(a), float(b)
        if not ((math.isnan(fa) and math.isnan(fb)) or abs(fa - fb) <= tol * max(1.0, abs(fa), abs(fb))):
            out.append(path)
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        if sorted(a) != sorted(b):
            out.append(path + ' (keys)')
            return out
        for k in a:
            numbers_equal(a[k], b[k], f'{path}/{k}', out, tol)
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(path + ' (length)')
            return out
        for i, (x, y) in enumerate(zip(a, b)):
            numbers_equal(x, y, f'{path}[{i}]', out, tol)
        return out
    out.append(path + ' (type)')
    return out


def code_check(registered_scores, registered_result, mapping, table_path):
    if C.sha256_file(registered_result) != C.REGISTERED_RESULT_SHA256:
        raise SystemExit('the registered result differs from its pin')
    stored = json.loads(Path(registered_result).read_text())
    raw = REG.read_scores(registered_scores)
    scores = {k: v for k, v in raw.items() if v}
    if C.sha256_file(registered_scores) != C.REGISTERED_SCORES_SHA256:
        raise SystemExit('the registered item scores differ from their pin')
    again = REG.full_analysis(scores, mapping, table_path, draws=stored['draws'], seed=stored['seed'])
    again.update(pairs_present=sorted(f'{r}/{t}' for (r, t), v in raw.items() if v),
                 pairs_with_other_item_count=sorted(f'{r}/{t}' for (r, t), v in raw.items() if v is None),
                 alpha=REG.ALPHA)
    differences = []
    for key in CODE_CHECK_KEYS:
        numbers_equal(stored[key], json.loads(json.dumps(again[key])), key, differences)
    return dict(status='passed' if not differences else 'not_passed', compared=list(CODE_CHECK_KEYS),
                differences=differences[:200], n_differences=len(differences), seed=stored['seed'],
                draws=stored['draws'], registered_numpy=stored.get('numpy_version'), numpy=np.__version__)


# ------------------------------------------------------------------------------------------------ resampled series
class Series:
    """The resampling families of the registered analysis with one vector per model, row and metric (first members
    for WinoGrande), drawn with one generator in the registered order: the draws do not depend on which vectors are
    present, so every stage and every model shares them."""

    def __init__(self, scores, mapping, roles, draws=DRAWS, seed=SEED):
        self.fams = {f: REG.Family(f, mapping) for f in C.FAMILY_ORDER}
        self.present = set()
        for role in roles:
            for task in C.ROWS:
                fam = self.fams[C.TASKS[task]['family']]
                arrays = scores.get((role, task))
                for metric in row_metrics(task):
                    if arrays and metric in arrays:
                        member = 'item' if fam.unit_kind == 'item' else 'first'
                        fam.add((role, task, metric), fam.unit_values(arrays[metric] * 100.0, member))
                        self.present.add((role, task, metric))
        rng = np.random.default_rng(seed)
        for f in C.FAMILY_ORDER:
            self.fams[f].resample(rng, draws)

    def has(self, role, task, metric):
        return (role, task, metric) in self.present

    def mean(self, role, task, metric, levels):
        fam = self.fams[C.TASKS[task]['family']]
        return REG.lin_mean(fam, [((role, task, metric), list(levels))])


RETAINED, INSERTED, ALL = (0,), (1, 2, 3, 4, 5), (0, 1, 2, 3, 4, 5)


def lin(q):
    return dict(estimate=q.estimate(), interval=REG.percentile_interval(q.sample()))


def clear(iv):
    return iv[0] > 0 or iv[1] < 0


def model_quantities(S, exposed, clean, task, metric):
    """clean, exposed, sigma_X, tau, I and D of an exposed model against a clean one on a row (Lin objects)."""
    q = dict(clean=S.mean(clean, task, metric, RETAINED), exposed=S.mean(exposed, task, metric, RETAINED))
    q['sigma_X'] = REG.lin_diff(q['exposed'], q['clean'])
    q['tau'] = REG.lin_diff(S.mean(exposed, task, metric, INSERTED), S.mean(clean, task, metric, INSERTED))
    q['I'] = REG.lin_diff(S.mean(exposed, task, metric, ALL), S.mean(clean, task, metric, ALL))
    return q


def ratio_draws(num, den):
    """num / den on every draw, NaN where den is 0 (within TOL points: the level sums of two equal vectors cancel
    only up to rounding)."""
    d = den.sample()
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(np.abs(d) > TOL, num.sample() / d, np.nan)


def lambda_record(estimate, draws, tau_interval_contains_0):
    """Section 11: the point estimate (None when undefined) and the percentile interval of the draws on which the
    ratio is defined, given only when the interval of tau excludes 0; the other draws are counted."""
    finite = draws[np.isfinite(draws)]
    shown = estimate is not None and not tau_interval_contains_0 and len(finite) > 0
    return dict(estimate=estimate, interval=REG.percentile_interval(finite) if shown else None,
                tau_interval_contains_0=bool(tau_interval_contains_0), draws_undefined=int(len(draws) - len(finite)))


def lambda_of(sigma, tau):
    """lambda = sigma_X / tau of one model (Lin objects), undefined when tau = 0 (within TOL points)."""
    lo, hi = REG.percentile_interval(tau.sample())
    t = tau.estimate()
    return lambda_record(sigma.estimate() / t if abs(t) > TOL else None, ratio_draws(sigma, tau),
                         lo <= TOL and hi >= -TOL)


def lambda_change(sigma_a, tau_a, sigma_b, tau_b):
    """lambda of model a minus lambda of model b, by the same rule; the interval needs both intervals of tau to
    exclude 0."""
    a, b = lambda_of(sigma_a, tau_a), lambda_of(sigma_b, tau_b)
    est = a['estimate'] - b['estimate'] if a['estimate'] is not None and b['estimate'] is not None else None
    with np.errstate(invalid='ignore'):
        draws = ratio_draws(sigma_a, tau_a) - ratio_draws(sigma_b, tau_b)
    return lambda_record(est, draws, a['tau_interval_contains_0'] or b['tau_interval_contains_0'])


def summarize_quantities(q):
    out = {k: lin(q[k]) for k in ('clean', 'exposed', 'sigma_X', 'tau', 'I')}
    out['D'] = REG.abs_stat([q['sigma_X'], q['I']], [1, -1])
    out['lambda'] = lambda_of(q['sigma_X'], q['tau'])
    return out


def comparison(gap, clean_gap, bias, zero_by_construction=False, **ids):
    """One comparison: the observed gap, the clean gap (None when 0 by construction) and the gap minus the clean gap."""
    g = lin(gap)
    rec = dict(ids, gap=g, zero_by_construction=zero_by_construction, bias=lin(bias))
    if zero_by_construction:
        rec.update(clean_gap=dict(estimate=0.0, interval=[0.0, 0.0]), clean_clear=False)
    else:
        c = lin(clean_gap)
        rec.update(clean_gap=c, clean_clear=clear(c['interval']),
                   category=category_of(c['estimate'], g['estimate'], clear(c['interval']), clear(g['interval'])))
    return rec


def category_of(d0, dd, clear0, cleard):
    """The five categories of phase A."""
    if clear0 and cleard:
        return 'clear_reversal' if d0 * dd < 0 else 'clear_agreement'
    if clear0:
        return 'clean_lead_lost'
    return 'unsupported_clear_lead' if cleard else 'both_unclear'


def declared(rec, b):
    lo, hi = rec['gap']['interval']
    return lo - b > 0 or hi + b < 0


def judge(items, margin):
    """Declarations, opposite declarations, coverage and recovered comparisons of a set under a margin; margin(item)
    gives B."""
    n = len(items)
    out = dict(n=n, declared=0, opposite=0, same_sign=0, coverage_evaluator=0, coverage_of_bias=0,
               clean_order_clear=0, recovered=0, zero_by_construction=0)
    for it in items:
        b = margin(it)
        d = declared(it, b)
        g = it['gap']['estimate']
        c = it['clean_gap']['estimate']
        lo, hi = it['gap']['interval']
        blo, bhi = it['bias']['interval']
        out['declared'] += int(d)
        out['zero_by_construction'] += int(it['zero_by_construction'])
        if not it['zero_by_construction']:
            out['opposite'] += int(d and g * c < 0)
            out['same_sign'] += int(d and g * c > 0)
            out['coverage_evaluator'] += int(lo - b <= c <= hi + b)
            out['coverage_of_bias'] += int(blo - b <= 0 <= bhi + b)
            out['clean_order_clear'] += int(it['clean_clear'])
            out['recovered'] += int(it['clean_clear'] and d and g * c > 0)
    rated = n - out['zero_by_construction']
    out['declaration_rate'] = out['declared'] / n if n else None
    out['error_rate'] = out['opposite'] / out['declared'] if out['declared'] and rated else None
    out['coverage_evaluator_rate'] = out['coverage_evaluator'] / rated if rated else None
    out['coverage_of_bias_rate'] = out['coverage_of_bias'] / rated if rated else None
    out['recovered_share'] = out['recovered'] / out['clean_order_clear'] if out['clean_order_clear'] else None
    return out


def curve(items):
    base = judge(items, lambda it: 0.0)
    rows = []
    for b in GRID:
        j = judge(items, lambda it, b=b: b)
        j['margin'] = b
        j['errors_removed_vs_0'] = base['opposite'] - j['opposite']
        j['correct_given_up_vs_0'] = base['same_sign'] - j['same_sign']   # declarations in the clean direction
        rows.append(j)
    return rows


def b_star(items):
    for b in GRID:
        j = judge(items, lambda it, b=b: b)
        if j['opposite'] == 0 and j['coverage_evaluator_rate'] is not None and \
                j['coverage_evaluator_rate'] >= B_STAR_COVERAGE - TOL:
            return dict(value=b, found_on_grid=True, judgement=j)
    return dict(value=GRID[-1], found_on_grid=False, judgement=judge(items, lambda it: GRID[-1]))


def calibration_range(values):
    return [min([0.0] + list(values)), max([0.0] + list(values))]


def margins_from(sigmas):
    """Task margin, calibration range and margin for unknown exposure from the spillover point estimates."""
    rng = calibration_range(sigmas)
    return dict(task_margin=max(abs(v) for v in sigmas), range=rng, unknown=rng[1] - rng[0])


# ------------------------------------------------------------------------------------------------------- calibration
def configuration_series(S, metric_of_task, exclude=frozenset()):
    """{config: {task: quantities}} for the calibration configurations whose two models are present on a row; a
    configuration with a model in exclude is left out, as with missing outputs."""
    out = {}
    for config, (e, c) in C.CONFIGURATIONS.items():
        if e in exclude or c in exclude:
            continue
        for task in C.ROWS:
            metric = metric_of_task(task)
            if metric is None or not (S.has(e, task, metric) and S.has(c, task, metric)):
                continue
            out.setdefault(config, {})[task] = model_quantities(S, e, c, task, metric)
    return out


def calibration_comparisons(Q):
    """The both-exposed and one-sided comparisons of the calibration configurations, A before B in design order."""
    both, one = [], []
    order = [c for c in C.CONFIGURATIONS if c in Q]
    for task in C.ROWS:
        for a, b in itertools.combinations(order, 2):
            if task not in Q[a] or task not in Q[b]:
                continue
            qa, qb = Q[a][task], Q[b][task]
            d0 = REG.lin_diff(qa['clean'], qb['clean'])
            both.append(comparison(REG.lin_diff(qa['exposed'], qb['exposed']), d0,
                                   REG.lin_diff(qa['sigma_X'], qb['sigma_X']), task=task, A=a, B=b))
            one.append(comparison(REG.lin_diff(qa['exposed'], qb['clean']), d0, qa['sigma_X'], task=task, A=a, B=b,
                                  exposed=a))
            one.append(comparison(REG.lin_diff(qa['clean'], qb['exposed']), d0,
                                  REG.lin_diff(qb['clean'], qb['exposed']), task=task, A=a, B=b, exposed=b))
    return both, one


def calibrate(S, metric_of_task, exclude=frozenset()):
    Q = configuration_series(S, metric_of_task, exclude)
    configs = {c: {t: summarize_quantities(q) for t, q in rows.items()} for c, rows in Q.items()}
    margins = {}
    for task in C.ROWS:
        sig = {c: configs[c][task]['sigma_X']['estimate'] for c in configs if task in configs[c]}
        if sig:
            margins[task] = dict(margins_from(sig.values()), configurations=sorted(sig), spillovers=sig)
    both, one = calibration_comparisons(Q)
    def left(it):
        return [configs[c][it['task']]['sigma_X']['estimate'] for c in configs
                if it['task'] in configs[c] and c not in (it['A'], it['B'])]
    leave = {}
    for kind, items in (('both_exposed_unknown', both), ('one_exposed_unknown', one), ('one_exposed_task', one)):
        def margin(it, kind=kind):
            m = margins_from(left(it))
            return m['unknown'] if kind.endswith('unknown') else m['task_margin']
        usable = [it for it in items if left(it)]     # no configuration left: not evaluable
        leave[kind] = dict(judge(usable, margin), not_evaluable=len(items) - len(usable))
    task_m = {t: m['task_margin'] for t, m in margins.items()}
    unk_m = {t: m['unknown'] for t, m in margins.items()}
    rules = dict(
        both_exposed={'B=3': judge(both, lambda it: B_MAIN), 'B=5.9625': judge(both, lambda it: B_CONSERVATIVE),
                      'B_unknown': judge(both, lambda it: unk_m[it['task']])},
        one_exposed={'B=3': judge(one, lambda it: B_MAIN), 'B_t': judge(one, lambda it: task_m[it['task']]),
                     'B_unknown': judge(one, lambda it: unk_m[it['task']])})
    star = b_star(both)
    categories = {cat: sum(1 for r in both if r.get('category') == cat) for cat in
                  ('clear_agreement', 'clear_reversal', 'clean_lead_lost', 'unsupported_clear_lead', 'both_unclear')}
    return dict(configurations=configs, margins=margins, b_star=star, both_exposed=both, one_exposed=one,
                rules_in_sample=rules, leave_two_out=leave, curves=dict(both_exposed=curve(both), one_exposed=curve(one)),
                categories=categories), Q


def replication_checks(Q, configs, comparisons):
    """R1 to R5 of design section 8, for the metric of the quantities given; each check names the configurations
    it uses."""
    def cmp(task, a, b):
        for r in comparisons:
            if (r['task'], r['A'], r['B']) == (task, a, b):
                return r
        return None

    def cond(value, what):
        return dict(value=value, what=what)

    def below(iv):
        return iv[1] < 0

    def above(iv):
        return iv[0] > 0

    def sig(config, task):
        return configs.get(config, {}).get(task)

    out = []
    r = cmp('piqa_hubble', '1B/500B', '8B/100B')
    out.append(dict(id='R1', conditions=[] if r is None else [
        cond(below(r['clean_gap']['interval']), 'clean gap < 0, interval below 0'),
        cond(above(r['gap']['interval']), 'gap after deletion > 0, interval above 0'),
        cond(above(r['bias']['interval']), 'differential spillover > 0, interval above 0')], comparison=r,
        configurations=['1B/500B', '8B/100B']))
    conds = []
    for task in ('piqa_hubble', 'hellaswag_hubble', 'winogrande_hubble_infill'):
        q = sig('8B/100B', task)
        conds.append(cond(None if q is None else below(q['sigma_X']['interval']), f'sigma_X(8B/100B, {task}) < 0'))
    out.append(dict(id='R2', conditions=conds, configurations=['8B/100B']))
    conds = []
    for config in ('8B/100B', '8B/500B'):
        q = sig(config, 'winogrande_hubble_infill')
        conds.append(cond(None if q is None else above(q['D']['rectangle_interval']),
                          f'D({config}, winogrande_infill) > 0, rectangle interval above 0'))
    out.append(dict(id='R3', conditions=conds, configurations=['8B/100B', '8B/500B']))
    conds, shares = [], {}
    for task in ('hellaswag_hubble', 'winogrande_hubble_infill'):
        r = cmp(task, '1B/500B', '8B/100B')
        if r is None:
            conds += [cond(None, f'{task}: comparison missing')]
            continue
        conds += [cond(below(r['clean_gap']['interval']), f'{task}: clean gap < 0, interval below 0'),
                  cond(above(r['bias']['interval']), f'{task}: differential spillover > 0, interval above 0')]
        qa, qb = Q['1B/500B'][task], Q['8B/100B'][task]
        dd = REG.lin_diff(qa['exposed'], qb['exposed'])
        d0 = REG.lin_diff(qa['clean'], qb['clean'])
        ratio = ratio_draws(dd, d0)
        finite = ratio[np.isfinite(ratio)]  # the share is undefined on draws with a clean gap of 0
        shares[task] = dict(estimate=dd.estimate() / d0.estimate() if abs(d0.estimate()) > TOL else None,
                            interval=REG.percentile_interval(finite) if len(finite) else None,
                            draws_undefined=int(len(ratio) - len(finite)))
    out.append(dict(id='R4', conditions=conds, retained_share_of_clean_lead=shares,
                    configurations=['1B/500B', '8B/100B']))
    q = sig('8B/100B', 'winogrande_hubble_mcq')
    out.append(dict(id='R5a', conditions=[cond(None if q is None else above(q['sigma_X']['interval']),
                                               'sigma_X(8B/100B, winogrande_mcq) > 0')], configurations=['8B/100B']))
    conds, listed = [], []
    for a, b, direction in (('1B/100B', '8B/100B', 'below'), ('1B/500B', '8B/100B', 'below'),
                            ('8B/100B', '1B/100B double depth', 'above')):
        r = cmp('winogrande_hubble_mcq', a, b)
        if r is None:
            conds.append(cond(None, f'{a} vs {b}: comparison missing'))
            continue
        iv = r['gap']['interval']
        conds.append(cond(below(iv) if direction == 'below' else above(iv), f'{a} - {b}: gap favours 8B/100B'))
        listed.append(dict(A=a, B=b, clean_gap=r['clean_gap'], gap=r['gap'], category=r.get('category')))
    out.append(dict(id='R5b', conditions=conds, comparisons=listed,
                    configurations=['1B/100B', '1B/500B', '8B/100B', '1B/100B double depth']))
    for chk in out:
        chk['status'] = REG.status_of([dict(value=c['value'], reason='') for c in chk['conditions']]) \
            if chk['conditions'] else 'not_evaluable'
    return out


def secondary_hypotheses(scores, mapping, table_path, draws=DRAWS):
    """H1 to H5 and H7 of the registered design for each new configuration (its perturbed and standard models in
    the roles P and S), with the draws of this design."""
    out = {}
    for config, (e, c) in C.CONFIGURATIONS.items():
        if config == '1B/100B':
            continue
        sub = {}
        for task in C.TASK_ORDER:
            if (e, task) in scores:
                sub[('P', task)] = scores[(e, task)]
            if (c, task) in scores:
                sub[('S', task)] = scores[(c, task)]
        res = REG.full_analysis(sub, mapping, table_path, draws=draws, seed=SEED)
        keep = {k: res[k] for k in SECONDARY_KEYS}
        keep['hypotheses'] = [h for h in keep['hypotheses'] if h['id'] != 'H6']
        out[config] = keep
    return out


SECTION2_CALIBRATION = tuple(r for pair in C.CONFIGURATIONS.values() for r in pair if r not in ('P', 'S'))


def environment_records(env_dir, roles):
    """The environment checks of section 5 of the given models of section 2; a model without a record counts as not
    evaluable. P and S of the registered evaluation have no check of this design."""
    out = {}
    for m in roles:
        p = Path(env_dir) / m / 'ENV_CHECK.json'
        out[m] = json.loads(p.read_text())['environment_check'] if p.exists() else dict(status='not_evaluable',
                                                                                         reason='no record')
    return out


def not_passed_of(records):
    return sorted(m for m, e in records.items() if e.get('status') != 'passed')


def roles_of(names):
    """The models behind configurations, held-out models and the references P and S."""
    out = set()
    for x in names:
        out.update(C.CONFIGURATIONS.get(x, (x,)))
    return out


def calibration_parts(S, exclude=frozenset(), mutual_info=True):
    """Calibration and replication checks with the primary metric and, with mutual_info, with acc_mutual_info; the
    models in exclude are treated as missing (section 5)."""
    primary, Q = calibrate(S, primary_metric, exclude)
    out = dict(primary=primary,
               replication_checks=replication_checks(Q, primary['configurations'], primary['both_exposed']))
    if mutual_info:
        mi, Qmi = calibrate(S, mutual_info_metric, exclude)
        out.update(acc_mutual_info=mi, replication_checks_acc_mutual_info=replication_checks(
            Qmi, mi['configurations'], mi['both_exposed']))
    return out


def run_calibration(scores_dir, registered_scores, mapping, table_path, env_dir, draws=DRAWS, with_secondary=True,
                    check_pin=True):
    calib_roles = [r for pair in C.CONFIGURATIONS.values() for r in pair]
    scores = dict(read_registered_scores(registered_scores, check_pin=check_pin))
    scores.update(read_model_scores(scores_dir, [r for r in calib_roles if r not in ('P', 'S')]))
    env = environment_records(env_dir, SECTION2_CALIBRATION)
    not_passed = not_passed_of(env)
    S = Series(scores, mapping, calib_roles, draws=draws)
    result = calibration_parts(S)
    for chk in result['replication_checks'] + result['replication_checks_acc_mutual_info']:
        chk['uses_models_not_passed'] = sorted(roles_of(chk['configurations']) & set(not_passed))
    if not_passed:
        without = dict(excluded=not_passed, identical_to_main=False,
                       **calibration_parts(S, frozenset(not_passed), mutual_info=False))
    else:
        without = dict(excluded=[], identical_to_main=True)
    result.update(environment_checks={m: e.get('status') for m, e in env.items()}, models_not_passed=not_passed,
                  without_models_not_passed=without, pairs_read=sorted(f'{r}/{t}' for r, t in scores), seed=SEED,
                  draws=draws)
    if with_secondary:
        result['secondary'] = secondary_hypotheses(scores, mapping, table_path, draws=draws)
        for config, entry in result['secondary'].items():
            entry['uses_models_not_passed'] = sorted(set(C.CONFIGURATIONS[config]) & set(not_passed))
    return result


# --------------------------------------------------------------------------------------------------------- held-out
def classify(j, kind):
    """Judgement of a rule on a set (design section 10.3); an empty set is not evaluable."""
    if not j['n']:
        return dict(class_='not_evaluable', holds=None)
    if kind == 'zero':
        limit = math.floor(ZERO_GAP_MAX * j['n'] + TOL)
        return dict(holds=j['declared'] <= limit, limit=limit,
                    class_='holds' if j['declared'] <= limit else 'not_met')
    cov = j['coverage_evaluator_rate'] is not None and j['coverage_evaluator_rate'] >= COVERAGE_MIN - TOL
    err = j['opposite'] <= math.floor(ERROR_MAX * j['declared'] + TOL)
    dec = j['declaration_rate'] is not None and j['declaration_rate'] >= DECLARATION_FLOOR - TOL
    if cov and err and dec:
        cls = 'reliable_and_usable'
    elif cov and err:
        cls = 'reliable_but_too_conservative'
    else:
        cls = 'unreliable'
    return dict(coverage_holds=cov, error_rate_holds=err, declaration_rate_holds=dec, class_=cls,
                error_limit=math.floor(ERROR_MAX * j['declared'] + TOL))


def check_spillovers(S, metric, configs):
    """The calibration spillovers recomputed here must equal those of the calibration file."""
    gaps = [abs(q['sigma_X'].estimate() - configs[config][task]['sigma_X']['estimate'])
            for config, rows in configuration_series(S, metric).items() for task, q in rows.items()]
    if not gaps or max(gaps) > TOL:
        raise SystemExit('the calibration spillovers recomputed here differ from the calibration file')


def held_out_tests(S, metric, margins, b_star_value, exclude=frozenset(), with_timing=False):
    """C1, the test sets of section 10.3 and, with_timing, the contrasts of section 11 for one metric, with the
    margins of a calibration; the models in exclude are treated as missing (section 5)."""
    def has(role, task):
        m = metric(task)
        return m is not None and role not in exclude and S.has(role, task, m)

    Q = configuration_series(S, metric, exclude)
    clean_ref = C.CLEAN_REFERENCE
    others = [c for c in C.CONFIGURATIONS if c != '1B/100B' and c in Q]
    H = {}
    for m in C.HELD_OUT:
        for task in C.ROWS:
            if has(m, task) and has(clean_ref, task):
                H.setdefault(m, {})[task] = model_quantities(S, m, clean_ref, task, metric(task))
    models = {m: {t: summarize_quantities(q) for t, q in rows.items()} for m, rows in H.items()}

    def retained(role, task):
        return S.mean(role, task, metric(task), RETAINED)

    def sets_for(ms, sharing):
        p1, p3, p4 = [], [], []
        for m in ms:
            for task in C.ROWS:
                if task not in H.get(m, {}) or task not in margins:
                    continue
                qm = H[m][task]
                for b in others:
                    if task not in Q[b]:
                        continue
                    qb = Q[b][task]
                    d0 = REG.lin_diff(qm['clean'], qb['clean'])
                    p1.append(comparison(REG.lin_diff(qm['exposed'], qb['exposed']), d0,
                                         REG.lin_diff(qm['sigma_X'], qb['sigma_X']), task=task, A=m, B=b))
                    p3.append(comparison(REG.lin_diff(qm['exposed'], qb['clean']), d0, qm['sigma_X'], task=task,
                                         A=m, B=b))
                p4.append(comparison(qm['sigma_X'], None, qm['sigma_X'], zero_by_construction=True, task=task, A=m,
                                     B=clean_ref))
        p2 = []
        for task in C.ROWS:
            if task not in margins:
                continue
            group = [g for g in sharing if (g == 'P' and has('P', task)) or task in H.get(g, {})]
            for a, b in itertools.combinations(group, 2):
                gap = REG.lin_diff(retained(a, task), retained(b, task))
                p2.append(comparison(gap, None, gap, zero_by_construction=True, task=task, A=a, B=b))
        return p1, p2, p3, p4

    unk = lambda it: margins[it['task']]['unknown']    # noqa: E731
    task_m = lambda it: margins[it['task']]['task_margin']    # noqa: E731
    fixed = lambda b: (lambda it: b)    # noqa: E731
    p1, p2, p3, p4 = sets_for(C.TIMING, ('P',) + C.TIMING)
    k1, _, k3, k4 = sets_for(('k5',), ())
    k2 = []
    for task in C.ROWS:
        if task not in H.get('k5', {}) or task not in margins:
            continue
        for g in ('P',) + C.TIMING:
            if (g == 'P' and has('P', task)) or task in H.get(g, {}):
                gap = REG.lin_diff(retained('k5', task), retained(g, task))
                k2.append(comparison(gap, None, gap, zero_by_construction=True, task=task, A='k5', B=g))
    test_sets = dict(P1=(p1, 'gap', {'B=3': fixed(B_MAIN), 'B_unknown': unk}),
                     P2=(p2, 'zero', {'B=3': fixed(B_MAIN), 'B_unknown': unk}),
                     P3=(p3, 'gap', {'B_t': task_m, 'B_unknown': unk}),
                     P4=(p4, 'zero', {'B_t': task_m, 'B_unknown': unk}),
                     K5_both=(k1, 'gap', {'B=3': fixed(B_MAIN), 'B_unknown': unk}),
                     K5_sharing=(k2, 'zero', {'B=3': fixed(B_MAIN), 'B_unknown': unk}),
                     K5_one=(k3, 'gap', {'B_t': task_m, 'B_unknown': unk}),
                     K5_against_S=(k4, 'zero', {'B_t': task_m, 'B_unknown': unk}))
    judged = {}
    for name, (items, kind, rules) in test_sets.items():
        entry = dict(n=len(items), kind=kind, rules={}, reported={}, curve=curve(items), comparisons=items)
        for rule, margin in rules.items():
            j = judge(items, margin)
            entry['rules'][rule] = dict(judgement=j, classification=classify(j, kind))
        for rule, margin in (('B_star', fixed(b_star_value)), ('B=5.9625', fixed(B_CONSERVATIVE)),
                             ('B=3', fixed(B_MAIN))):
            if rule not in entry['rules']:
                entry['reported'][rule] = judge(items, margin)
        judged[name] = entry
    c1_cells = []
    for m in C.TIMING:
        for task in C.ROWS:
            if task not in models.get(m, {}) or task not in margins:
                continue
            s = models[m][task]['sigma_X']
            lo, hi = margins[task]['range']
            est, (l, u) = s['estimate'], s['interval']
            dist = est - hi if est > hi else (lo - est if est < lo else 0.0)
            se = float(np.std(H[m][task]['sigma_X'].sample(), ddof=1))
            c1_cells.append(dict(model=m, task=task, spillover=s, range=[lo, hi], meets=(l <= hi and u >= lo),
                                 point_inside=lo <= est <= hi, distance_outside=dist,
                                 distance_outside_in_se=dist / se if se else None))
    n_c1 = len(c1_cells)
    c1_needed = math.ceil(C1_MIN * n_c1 / 36 - TOL) if n_c1 else None   # 31 of 36, in proportion with fewer cells
    c1 = dict(cells=c1_cells, meeting=sum(c['meets'] for c in c1_cells), n=n_c1,
              point_inside=sum(c['point_inside'] for c in c1_cells), threshold=c1_needed,
              holds=(sum(c['meets'] for c in c1_cells) >= c1_needed) if n_c1 else None,
              by_task={t: sum(c['meets'] for c in c1_cells if c['task'] == t) for t in C.ROWS},
              by_model={m: sum(c['meets'] for c in c1_cells if c['model'] == m) for m in C.TIMING},
              k5=[dict(task=t, spillover=models['k5'][t]['sigma_X'], range=margins[t]['range'])
                  for t in C.ROWS if t in models.get('k5', {}) and t in margins])
    out = dict(models=models, c1=c1, test_sets=judged)
    if with_timing:
        timing = {}
        for name, (late, early) in C.TIMING_CONTRASTS.items():
            rows = {}
            for task in C.ROWS:
                if task not in H.get(late, {}) or task not in H.get(early, {}):
                    continue
                a, b = H[late][task], H[early][task]
                rows[task] = dict(tau=lin(REG.lin_diff(a['tau'], b['tau'])),
                                  sigma_X=lin(REG.lin_diff(a['sigma_X'], b['sigma_X'])),
                                  D=REG.abs_stat([a['sigma_X'], a['I'], b['sigma_X'], b['I']], [1, -1, -1, 1]),
                                  lambda_late=models[late][task]['lambda'], lambda_early=models[early][task]['lambda'],
                                  lambda_change=lambda_change(a['sigma_X'], a['tau'], b['sigma_X'], b['tau']))
            timing[name] = dict(late=late, early=early, rows=rows)
        out['timing'] = timing
    return out


def name_models_not_passed(tests, not_passed, calibration_not_passed):
    """Every result names the models it uses whose environment check was not passed (section 5); the calibration
    models enter every set and C1 through the margins and the calibration range."""
    base = set(calibration_not_passed)
    for entry in tests['test_sets'].values():
        used = roles_of([it['A'] for it in entry['comparisons']] + [it['B'] for it in entry['comparisons']])
        entry['uses_models_not_passed'] = sorted((used | base) & not_passed)
    tests['c1']['uses_models_not_passed'] = sorted((set(C.TIMING) | {'k5'} | base) & not_passed)
    for entry in tests.get('timing', {}).values():
        entry['uses_models_not_passed'] = sorted({entry['late'], entry['early']} & not_passed)


def held_out(scores_dir, registered_scores, mapping, calibration_path, calibration_sha256, env_dir, draws=DRAWS,
             check_pin=True):
    if C.sha256_file(calibration_path) != calibration_sha256:
        raise SystemExit('the calibration file differs from the SHA-256 recorded before the held-out stage')
    cal = json.loads(Path(calibration_path).read_text())
    if cal.get('draws') != draws:
        raise SystemExit('the held-out stage uses the draws of the calibration')
    calib_roles = [r for pair in C.CONFIGURATIONS.values() for r in pair]
    scores = dict(read_registered_scores(registered_scores, check_pin=check_pin))
    scores.update(read_model_scores(scores_dir, [r for r in calib_roles + list(C.HELD_OUT) if r not in ('P', 'S')]))
    S = Series(scores, mapping, calib_roles + list(C.HELD_OUT), draws=draws)
    check_spillovers(S, primary_metric, cal['primary']['configurations'])
    check_spillovers(S, mutual_info_metric, cal['acc_mutual_info']['configurations'])
    env = environment_records(env_dir, C.HELD_OUT)
    cal_not_passed = list(cal['models_not_passed'])
    not_passed = set(cal_not_passed) | set(not_passed_of(env))
    main = held_out_tests(S, primary_metric, cal['primary']['margins'], cal['primary']['b_star']['value'],
                          with_timing=True)
    name_models_not_passed(main, not_passed, cal_not_passed)
    mi = held_out_tests(S, mutual_info_metric, cal['acc_mutual_info']['margins'],
                        cal['acc_mutual_info']['b_star']['value'])
    name_models_not_passed(mi, not_passed, cal_not_passed)
    if not_passed:
        recal = cal['without_models_not_passed']
        if recal['excluded'] != cal_not_passed:
            raise SystemExit('the calibration without the models not passed does not match its record')
        primary = recal['primary'] if cal_not_passed else cal['primary']
        without = dict(excluded=sorted(not_passed), identical_to_main=False,
                       **held_out_tests(S, primary_metric, primary['margins'], primary['b_star']['value'],
                                        exclude=frozenset(not_passed), with_timing=True))
    else:
        without = dict(excluded=[], identical_to_main=True)
    return dict(calibration_sha256=calibration_sha256, **main, acc_mutual_info=mi, without_models_not_passed=without,
                environment_checks=env, models_not_passed=sorted(not_passed),
                pairs_read=sorted(f'{r}/{t}' for r, t in scores), seed=SEED, draws=draws)


# ------------------------------------------------------------------------------------------------------------ report
def rules_summary(test_sets):
    return {name: {rule: dict(classification=v['classification']['class_'], declared=v['judgement']['declared'],
                              n=v['judgement']['n'], opposite=v['judgement']['opposite'],
                              coverage=v['judgement']['coverage_evaluator_rate'])
                   for rule, v in entry['rules'].items()}
            for name, entry in test_sets.items()}


def c1_summary(c1):
    return dict(meeting=c1['meeting'], n=c1['n'], threshold=c1['threshold'], holds=c1['holds'])


def report(code, cal, held):
    def margins_of(primary):
        return {t: dict(task_margin=m['task_margin'], unknown=m['unknown'], range=m['range'])
                for t, m in primary['margins'].items()}

    def checks_of(checks):
        return {c['id']: c['status'] for c in checks}

    out = dict(code_check=code['status'],
               replication_checks=checks_of(cal['replication_checks']),
               b_star=cal['primary']['b_star']['value'],
               b_star_found_on_grid=cal['primary']['b_star']['found_on_grid'],
               margins=margins_of(cal['primary']),
               c1=c1_summary(held['c1']),
               rules=rules_summary(held['test_sets']),
               environment_checks=dict(cal['environment_checks'],
                                       **{m: e.get('status') for m, e in held['environment_checks'].items()}),
               models_not_passed=held['models_not_passed'],
               uses_models_not_passed=dict(
                   calibration=cal['models_not_passed'], C1=held['c1']['uses_models_not_passed'],
                   replication_checks={c['id']: c['uses_models_not_passed'] for c in cal['replication_checks']},
                   **{name: e['uses_models_not_passed'] for name, e in held['test_sets'].items()}),
               acc_mutual_info=dict(replication_checks=checks_of(cal['replication_checks_acc_mutual_info']),
                                    b_star=cal['acc_mutual_info']['b_star']['value'],
                                    b_star_found_on_grid=cal['acc_mutual_info']['b_star']['found_on_grid'],
                                    margins=margins_of(cal['acc_mutual_info']),
                                    c1=c1_summary(held['acc_mutual_info']['c1']),
                                    rules=rules_summary(held['acc_mutual_info']['test_sets'])))
    w = held['without_models_not_passed']
    if w['identical_to_main']:
        out['without_models_not_passed'] = dict(excluded=[], identical_to_main=True)
    else:
        recal = cal['without_models_not_passed']
        cal_w = recal if not recal['identical_to_main'] else cal
        out['without_models_not_passed'] = dict(
            excluded=w['excluded'], identical_to_main=False,
            replication_checks=checks_of(cal_w['replication_checks']), b_star=cal_w['primary']['b_star']['value'],
            b_star_found_on_grid=cal_w['primary']['b_star']['found_on_grid'],
            margins=margins_of(cal_w['primary']), c1=c1_summary(w['c1']), rules=rules_summary(w['test_sets']))
    return out


# -------------------------------------------------------------------------------------------------------------- main
def header(stage, **extra):
    return dict(analysis=ANALYSIS_VERSION, stage=stage, written_utc=utc_now(),
                analysis_sha256=C.sha256_file(Path(__file__)), numpy_version=np.__version__, **extra)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='stage', required=True)
    e = sub.add_parser('export')
    e.add_argument('--root', required=True)
    e.add_argument('--mapping', required=True)
    e.add_argument('--roles', required=True)
    e.add_argument('--out-dir', required=True)
    v = sub.add_parser('env-check')
    v.add_argument('--scores', required=True)
    v.add_argument('--role', required=True)
    v.add_argument('--mapping', required=True)
    v.add_argument('--table', required=True)
    v.add_argument('--out', required=True)
    k = sub.add_parser('code-check')
    k.add_argument('--registered-scores', required=True)
    k.add_argument('--registered-result', required=True)
    k.add_argument('--mapping', required=True)
    k.add_argument('--table', required=True)
    k.add_argument('--out', required=True)
    c = sub.add_parser('calibrate')
    c.add_argument('--scores-dir', required=True)
    c.add_argument('--registered-scores', required=True)
    c.add_argument('--mapping', required=True)
    c.add_argument('--table', required=True)
    c.add_argument('--env-checks', required=True)
    c.add_argument('--out', required=True)
    c.add_argument('--draws', type=int, default=DRAWS)
    h = sub.add_parser('held-out')
    h.add_argument('--scores-dir', required=True)
    h.add_argument('--registered-scores', required=True)
    h.add_argument('--mapping', required=True)
    h.add_argument('--calibration', required=True)
    h.add_argument('--calibration-sha256', required=True)
    h.add_argument('--env-checks', required=True)
    h.add_argument('--out', required=True)
    h.add_argument('--draws', type=int, default=DRAWS)
    r = sub.add_parser('report')
    r.add_argument('--code-check', required=True)
    r.add_argument('--calibration', required=True)
    r.add_argument('--held-out', required=True)
    r.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.stage == 'export':
        recs = export_scores(a.root, a.mapping, a.out_dir, a.roles.split(','))
        print(json.dumps({role: sum(s['complete'] for s in rec['sources'].values()) for role, rec in recs.items()}))
        return
    if a.stage == 'report':
        code, cal, held = (json.loads(Path(p).read_text()) for p in (a.code_check, a.calibration, a.held_out))
        out = dict(header('report', code_check_sha256=C.sha256_file(a.code_check),
                          calibration_sha256=C.sha256_file(a.calibration), held_out_sha256=C.sha256_file(a.held_out)),
                   **report(code, cal, held))
        C.write_json_atomic(a.out, out)
        print(json.dumps(out['rules'])[:3000])
        return
    mapping = R.load_mapping_with_hash(a.mapping)
    if a.stage == 'env-check':
        scores = {k: v for k, v in REG.read_scores(a.scores).items() if v}
        out = dict(header('env-check', role=a.role, scores_sha256=C.sha256_file(a.scores),
                          public_table_sha256=C.sha256_file(a.table)),
                   environment_check=environment_check(scores, a.role, mapping, a.table))
        C.write_json_atomic(a.out, out)
        print('environment check', a.role, out['environment_check']['status'])
    elif a.stage == 'code-check':
        out = dict(header('code-check', registered_scores_sha256=C.sha256_file(a.registered_scores),
                          registered_result_sha256=C.sha256_file(a.registered_result)),
                   **code_check(a.registered_scores, a.registered_result, mapping, a.table))
        C.write_json_atomic(a.out, out)
        print('code check', out['status'], out['n_differences'])
    elif a.stage == 'calibrate':
        out = dict(header('calibrate', mapping_manifest_sha256=mapping['manifest_sha256']),
                   **run_calibration(a.scores_dir, a.registered_scores, mapping, a.table, a.env_checks,
                                     draws=a.draws))
        C.write_json_atomic(a.out, out)
        print('calibration', {c['id']: c['status'] for c in out['replication_checks']},
              'B*', out['primary']['b_star']['value'], 'models not passed', out['models_not_passed'])
    elif a.stage == 'held-out':
        out = dict(header('held-out', mapping_manifest_sha256=mapping['manifest_sha256']),
                   **held_out(a.scores_dir, a.registered_scores, mapping, a.calibration, a.calibration_sha256,
                              a.env_checks, draws=a.draws))
        C.write_json_atomic(a.out, out)
        print('held-out C1', out['c1']['meeting'], 'of', out['c1']['n'])


if __name__ == '__main__':
    main()
