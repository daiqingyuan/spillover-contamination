"""Analysis of the Hubble 1B/100B evaluation (design v04, sections 5 to 7).

Stages
  export     reads the per-item outputs of every complete model-task pair (each pair re-verified as in the runner:
             manifest, SHA-256 of every file, completion check) and writes one compact file of item scores.
  env-check  section 5: the perturbed model P against the public table (12 rows, 72 level cells).
  full       sections 6 and 7 with the four models; also repeats the environment check.
Every stage writes one JSON file. env-check and full read the exported item scores and the frozen item mapping only.

    python -I scripts/hubble_eval_analysis_v02.py export --root <evaluation root> --mapping <mapping> --out SCORES.csv.gz
    python -I scripts/hubble_eval_analysis_v02.py env-check --scores SCORES.csv.gz --mapping <mapping> \
        --table <testset.csv> --out ENV_CHECK.json
    python -I scripts/hubble_eval_analysis_v02.py full --scores SCORES.csv.gz --mapping <mapping> \
        --table <testset.csv> --out RESULT.json
"""
import argparse
import csv
import datetime
import gzip
import io
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hubble_eval_common_v02 as C  # noqa: E402
import hubble_eval_runner_v02 as R  # noqa: E402

ANALYSIS_VERSION = 'hubble_eval_analysis_v02'
DRAWS = 10000
SEED = 20261221
ALPHA = 0.05
SCORE_COLUMNS = ('exact_match', 'acc', 'acc_norm', 'acc_mutual_info')
SERIES_MODELS = ('P', 'S', 'C1', 'C2', 'Asub')
CONTRASTS = {'P-S': ('P', 'S'), 'P-Asub': ('P', 'Asub'), 'S-Asub': ('S', 'Asub')}
BOOT_CONTRASTS = ('P-S', 'P-Asub')
H6_ROWS = ('popqa_hubble', 'mmlu_hubble', 'hellaswag_hubble', 'piqa_hubble', 'winogrande_hubble_infill',
           'winogrande_hubble_mcq')
H5_ROWS = ('mmlu_hubble', 'hellaswag_hubble', 'piqa_hubble', 'winogrande_hubble_mcq')
# Sensitivity analysis without hypotheses (design section 4): acc_norm for the two tasks tested as infill,
# acc_mutual_info for the four WinoGrande tasks; contrast P - S.
SENSITIVITY = {'winogrande_hubble_infill': ('acc_norm', 'acc_mutual_info'),
               'winogrande_hubble_infill_on_mcq': ('acc_norm', 'acc_mutual_info'),
               'winogrande_hubble_mcq': ('acc_mutual_info',),
               'winogrande_hubble_mcq_on_infill': ('acc_mutual_info',)}
K4_QUANTITIES = ('tau', 'sigma_X', 'I', 'D')
H6_SIGN_ROWS = ('winogrande_hubble_infill', 'winogrande_hubble_mcq')
ITEM_SETS = {'inserted_as_infill': ('winogrande_hubble_infill', 'winogrande_hubble_mcq_on_infill'),
             'inserted_as_mcq': ('winogrande_hubble_infill_on_mcq', 'winogrande_hubble_mcq')}
TOL = 1e-9


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def task_metrics(task):
    """Metrics analysed for a task: the registered one, then the sensitivity metrics."""
    return (C.TASKS[task]['metric'],) + SENSITIVITY.get(task, ())


# ------------------------------------------------------------------------------------------------------------ export
def export_scores(root, mapping_dir, out_path, roles=C.ROLE_ORDER):
    mapping = R.load_mapping_with_hash(mapping_dir)
    sources = {}
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator='\n')
    w.writerow(('role', 'task', 'doc_id') + SCORE_COLUMNS)
    for role in roles:
        spec = R.model_spec('hubble', role=role)
        for task in C.TASK_ORDER:
            rep = R.inspect_pair(root, role, task, mapping, spec)
            if len(rep['valid']) != 1:
                sources[f'{role}/{task}'] = dict(complete=False, reason='no single complete attempt; invalid: ' +
                                                 '; '.join(f"{e['attempt']}: {e['reason']}" for e in rep['invalid']))
                continue
            attempt = rep['valid'][0]['attempt']
            adir = R.pair_dir(root, role, task) / attempt
            manifest_path = R.pair_dir(root, role, task) / (attempt + '.manifest.json')
            out_dir = adir / 'lm_eval_output' / C.sanitize_model_name(R.model_name_from_args(spec['model_args']))
            sfile = sorted(out_dir.glob(f'samples_{task}_*.jsonl'))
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
    with open(out_path, 'wb') as f:
        f.write(gzip.compress(data, mtime=0))
    record = dict(analysis=ANALYSIS_VERSION, stage='export', written_utc=utc_now(),
                  mapping_manifest_sha256=mapping['manifest_sha256'], scores_file=Path(out_path).name,
                  scores_sha256=C.sha256_file(out_path), scores_csv_sha256=C.sha256_bytes(data), sources=sources)
    C.write_json_atomic(Path(str(out_path) + '.sources.json'), record)
    return record


def read_scores(path):
    """Returns {(role, task): {metric: float array in doc_id order}} for the pairs present in the file."""
    with gzip.open(path, 'rt', encoding='utf-8', newline='') as f:
        r = csv.reader(f)
        header = next(r)
        assert tuple(header) == ('role', 'task', 'doc_id') + SCORE_COLUMNS, header
        raw = {}
        for row in r:
            raw.setdefault((row[0], row[1]), []).append(row)
    out = {}
    for (role, task), rows in raw.items():
        n = C.TASKS[task]['n']
        if [int(x[2]) for x in rows] != list(range(n)):
            out[(role, task)] = None  # item count or order differs: reported, not analysed
            continue
        arrays = {}
        for j, m in enumerate(SCORE_COLUMNS):
            col = [x[3 + j] for x in rows]
            if all(v != '' for v in col):
                arrays[m] = np.array([float(v) for v in col])
        out[(role, task)] = arrays
    return out


def series_values(scores, task, metric, series):
    """Item values of a model, of A_sub (mean of C1 and C2) or of a contrast (in points). None if not available."""
    def acc(role):
        a = scores.get((role, task))
        if not a or metric not in a:
            return None
        return a[metric] * 100.0
    if series in ('P', 'S', 'C1', 'C2'):
        return acc(series)
    if series == 'Asub':
        c1, c2 = acc('C1'), acc('C2')
        return None if c1 is None or c2 is None else (c1 + c2) / 2.0
    left, right = CONTRASTS[series]
    a, b = series_values(scores, task, metric, left), series_values(scores, task, metric, right)
    return None if a is None or b is None else a - b


def missing_reason(scores, task, metric, series):
    roles = {'P': ['P'], 'S': ['S'], 'C1': ['C1'], 'C2': ['C2'], 'Asub': ['C1', 'C2'], 'P-S': ['P', 'S'],
             'P-Asub': ['P', 'C1', 'C2'], 'S-Asub': ['S', 'C1', 'C2']}[series]
    gone = [r for r in roles if not scores.get((r, task))]
    if gone:
        return 'not evaluable: no complete output with the frozen item count for ' + ', '.join(
            f'{r}/{task}' for r in gone)
    return f'not evaluable: metric {metric} missing in {task}'


# ------------------------------------------------------------------------------------------------- resampling family
class Family:
    """Units of one resampling family, their levels, and stratum sums of named per-unit vectors over the draws."""

    def __init__(self, name, mapping):
        self.name = name
        ref = next(t for t in C.TASK_ORDER if C.TASKS[t]['family'] == name)
        rows = mapping['rows'][ref]
        self.unit_kind = C.TASKS[ref]['unit']
        if self.unit_kind == 'item':
            self.first_doc = np.arange(len(rows))
            self.second_doc = None
            level = np.array([r['own_level'] for r in rows])
        else:
            first = [r for r in rows if r['member'] == 'first']
            second = [r for r in rows if r['member'] == 'second']
            assert [r['unit'] for r in first] == list(range(len(first))) == [r['unit'] for r in second]
            self.first_doc = np.array([r['doc_id'] for r in first])
            self.second_doc = np.array([r['doc_id'] for r in second])
            level = np.array([r['pair_level'] for r in first])
            assert all(r['pair_level'] == level[r['unit']] for r in second)
        self.level = level
        self.strata = [np.flatnonzero(level == d) for d in C.LEVELS]  # ascending unit order within a level
        self.n = [len(s) for s in self.strata]
        assert dict(zip(C.LEVELS, self.n)) == C.LEVEL_COUNTS, name
        for t in C.TASK_ORDER:
            if C.TASKS[t]['family'] == name:
                assert [r['doc_hash'] for r in mapping['rows'][t]] == [r['doc_hash'] for r in rows]
        self.vectors = {}
        self.est = {}
        self.draws = {}

    def unit_values(self, item_values, member):
        if self.unit_kind == 'item':
            return item_values
        return item_values[self.first_doc if member == 'first' else self.second_doc]

    def add(self, key, values):
        self.vectors[key] = values

    def resample(self, rng, draws):
        """One call of rng.integers per level, in level order; always consumed, whatever vectors are present."""
        keys = list(self.vectors)
        mat = np.stack([self.vectors[k] for k in keys], axis=1) if keys else None
        sums = np.zeros((len(C.LEVELS), draws, len(keys)))
        for s, units in enumerate(self.strata):
            n_s = len(units)
            idx = rng.integers(0, n_s, size=(draws, n_s))
            if keys:
                counts = np.zeros((draws, n_s))
                for start in range(0, draws, 1000):
                    block = idx[start:start + 1000]
                    off = block + (np.arange(block.shape[0])[:, None] * n_s)
                    counts[start:start + 1000] = np.bincount(off.ravel(), minlength=block.shape[0] * n_s).reshape(
                        block.shape[0], n_s)
                sums[s] = counts @ mat[units]
            del idx
        for j, k in enumerate(keys):
            self.draws[k] = sums[:, :, j]                                       # (levels, draws)
            self.est[k] = np.array([self.vectors[k][u].sum() for u in self.strata])  # (levels,)


class Lin:
    """A linear quantity: sum over (vector key, level index) of coefficient x stratum sum."""

    def __init__(self, fam, terms):
        self.fam, self.terms = fam, terms

    def estimate(self):
        return float(sum(c * self.fam.est[k][s] for (k, s), c in self.terms.items()))

    def sample(self):
        return sum(c * self.fam.draws[k][s] for (k, s), c in self.terms.items())


def lin_mean(fam, parts):
    """Mean over item groups; parts = list of (vector key, list of level indices)."""
    total = sum(fam.n[s] for _, ss in parts for s in ss)
    terms = {}
    for k, ss in parts:
        for s in ss:
            terms[(k, s)] = terms.get((k, s), 0.0) + 1.0 / total
    return Lin(fam, terms)


def lin_diff(a, b):
    assert a.fam is b.fam
    terms = dict(a.terms)
    for k, c in b.terms.items():
        terms[k] = terms.get(k, 0.0) - c
    return Lin(a.fam, terms)


# ---------------------------------------------------------------------------------------------------------- intervals
def percentile_interval(draws):
    lo, hi = np.percentile(draws, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    return [float(lo), float(hi)]


def rectangle_interval(est, draws, signs):
    """Range of sum_k signs[k] * |a_k| over the simultaneous 95% rectangle of the arguments a_k.

    est: (K,) estimates; draws: (B, K); c is the 95th percentile over the draws of max_k |a*_bk - est_k| / se_k,
    se_k the standard deviation of the draws (ddof 1); the rectangle is est_k +- c se_k."""
    est = np.asarray(est, float)
    draws = np.asarray(draws, float)
    se = draws.std(axis=0, ddof=1)
    dev = np.zeros_like(draws)
    nz = se > 0
    dev[:, nz] = np.abs(draws[:, nz] - est[nz]) / se[nz]
    c = float(np.percentile(dev.max(axis=1), 100 * (1 - ALPHA)))
    lo_k, hi_k = est - c * se, est + c * se
    amax = np.maximum(np.abs(lo_k), np.abs(hi_k))
    amin = np.where((lo_k <= 0) & (hi_k >= 0), 0.0, np.minimum(np.abs(lo_k), np.abs(hi_k)))
    signs = np.asarray(signs, float)
    low = float(np.sum(np.where(signs > 0, signs * amin, signs * amax)))
    high = float(np.sum(np.where(signs > 0, signs * amax, signs * amin)))
    return [low, high], c, [float(x) for x in se]


def abs_stat(args, signs):
    """Statistic sum signs*|arg| with its estimate, rectangle and percentile intervals."""
    est = np.array([a.estimate() for a in args])
    draws = np.stack([a.sample() for a in args], axis=1)
    value = float(np.sum(np.asarray(signs) * np.abs(est)))
    stat_draws = np.sum(np.asarray(signs)[None, :] * np.abs(draws), axis=1)
    rect, c, se = rectangle_interval(est, draws, signs)
    return dict(estimate=value, rectangle_interval=rect, percentile_interval=percentile_interval(stat_draws),
                c=c, arguments=[float(x) for x in est], argument_se=se)


def smooth(q):
    return dict(estimate=q.estimate(), percentile_interval=percentile_interval(q.sample()))


# ------------------------------------------------------------------------------------------------- environment check
def read_public_table(path):
    if C.sha256_file(path) != C.PUBLIC_TABLE_SHA256:
        raise SystemExit('public table differs from its pin')
    cells = {}
    with open(path, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['model'] == C.PUBLIC_TABLE_MODEL_P:
                key = (r['task'], int(r['duplicates']), r['metric'])
                assert key not in cells
                cells[key] = float(r['mean'])
    return cells


def environment_check(scores, mapping, table_path):
    cells = read_public_table(table_path)
    rows_out, cell_out, missing = [], [], []
    for task, table_task, member in C.table_rows():
        t = C.TASKS[task]
        metric = t['metric']
        values = series_values(scores, task, metric, 'P')
        if values is None:
            missing.append(f'P/{task}')
            continue
        mrows = mapping['rows'][task]
        sel = [r for r in mrows if (member == 'first' and r['member'] in ('item', 'first')) or
               (member == 'second' and r['member'] == 'second')]
        level_of = np.array([r['pair_level'] for r in sel])
        vals = values[[r['doc_id'] for r in sel]]
        ours_all = float(vals.mean())
        table_all = sum(C.LEVEL_COUNTS[d] * cells[(table_task, d, metric)] * 100.0 for d in C.LEVELS) / C.ROWS_PER_SET
        for d in C.LEVELS:
            ours = float(vals[level_of == d].mean())
            tab = cells[(table_task, d, metric)] * 100.0
            cell_out.append(dict(row=table_task, level=d, n=int((level_of == d).sum()), this_environment=ours,
                                 public_table=tab, difference=ours - tab, within_1_point=abs(ours - tab) <= 1.0 + TOL))
        rows_out.append(dict(row=table_task, task=task, metric=metric, n=len(sel), this_environment=ours_all,
                             public_table_item_weighted=table_all, difference=ours_all - table_all,
                             within_half_point=abs(ours_all - table_all) <= 0.5 + TOL))
    if missing:
        return dict(status='not_evaluable', reason='no complete output of ' + ', '.join(missing), rows=rows_out,
                    cells=cell_out)
    n_within = sum(c['within_1_point'] for c in cell_out)
    rows_ok = all(r['within_half_point'] for r in rows_out)
    passed = rows_ok and n_within >= 65
    return dict(status='passed' if passed else 'not_passed', rows_within_half_point=sum(
        r['within_half_point'] for r in rows_out), rows=len(rows_out), cells_within_1_point=n_within,
                cells=len(cell_out), rule='every row within 0.5 points (all items, the table item-weighted over '
                                          'levels) and at least 65 of the 72 level cells within 1.0 point',
                row_table=rows_out, cell_table=cell_out)


# ---------------------------------------------------------------------------------------------- three-valued logic
def cond(value, reason=''):
    """An elementary condition: True, False or None (not evaluable)."""
    return dict(value=value, reason=reason)


def status_of(conditions):
    vals = [c['value'] for c in conditions]
    if any(v is False for v in vals):
        return 'not_met'
    if any(v is None for v in vals):
        return 'not_evaluable'
    return 'holds'


# ------------------------------------------------------------------------------------------------------ full analysis
def full_analysis(scores, mapping, table_path, draws=DRAWS, seed=SEED):
    fams = {f: Family(f, mapping) for f in C.FAMILY_ORDER}
    avail = {}
    for task in C.TASK_ORDER:
        fam = fams[C.TASKS[task]['family']]
        members = ('item',) if fam.unit_kind == 'item' else ('first', 'second')
        for metric in task_metrics(task):
            contrasts = BOOT_CONTRASTS if metric == C.TASKS[task]['metric'] else ('P-S',)
            for series in contrasts:
                v = series_values(scores, task, metric, series)
                avail[(task, metric, series)] = v is not None
                if v is None:
                    continue
                for member in members:
                    fam.add((task, metric, series, member), fam.unit_values(v, member))
    rng = np.random.default_rng(seed)
    for f in C.FAMILY_ORDER:
        fams[f].resample(rng, draws)

    def quantities(task, metric, series):
        fam = fams[C.TASKS[task]['family']]
        first = (task, metric, series, 'item' if fam.unit_kind == 'item' else 'first')
        all_lv, ins_lv = list(range(6)), list(range(1, 6))
        q = dict(tau=lin_mean(fam, [(first, ins_lv)]), sigma_X=lin_mean(fam, [(first, [0])]),
                 I=lin_mean(fam, [(first, all_lv)]))
        q['levels'] = [lin_mean(fam, [(first, [s])]) for s in all_lv]
        if fam.unit_kind == 'pair':
            second = (task, metric, series, 'second')
            q.update(paired_levels=[lin_mean(fam, [(second, [s])]) for s in all_lv],
                     paired_all=lin_mean(fam, [(second, all_lv)]),
                     sigma_sib=lin_mean(fam, [(second, ins_lv)]),
                     sigma_far=lin_mean(fam, [(first, [0]), (second, [0])]),
                     I_full=lin_mean(fam, [(first, all_lv), (second, all_lv)]),
                     sigma_left=lin_mean(fam, [(second, all_lv), (first, [0])]))
        return q

    rows, sets, Q = [], [], {}
    for task in C.TASK_ORDER:
        for metric in task_metrics(task):
            for series in (BOOT_CONTRASTS if metric == C.TASKS[task]['metric'] else ('P-S',)):
                key = (task, metric, series)
                if not avail[key]:
                    rows.append(dict(task=task, metric=metric, contrast=series, row='ordinary',
                                     status=missing_reason(scores, task, metric, series)))
                    continue
                q = quantities(task, metric, series)
                Q[key] = q
                rows.append(dict(
                    task=task, metric=metric, contrast=series, row='ordinary', status='complete',
                    levels=[dict(level=d, n=fams[C.TASKS[task]['family']].n[s], **smooth(q['levels'][s]))
                            for s, d in enumerate(C.LEVELS)],
                    tau=smooth(q['tau']), sigma_X=smooth(q['sigma_X']), I=smooth(q['I']),
                    D=abs_stat([q['sigma_X'], q['I']], [1, -1])))
                if 'sigma_far' in q:
                    rows.append(dict(task=task, metric=metric, contrast=series, row='paired', status='complete',
                                     levels=[dict(level=d, n=fams[C.TASKS[task]['family']].n[s],
                                                  **smooth(q['paired_levels'][s])) for s, d in enumerate(C.LEVELS)],
                                     all_items=smooth(q['paired_all'])))
                    sets.append(dict(
                        task=task, metric=metric, contrast=series, n=dict(tau=4001, sigma_sib=4001, sigma_far=8000,
                                                                          I_full=16002, sigma_left=12001),
                        tau=smooth(q['tau']), sigma_sib=smooth(q['sigma_sib']), sigma_far=smooth(q['sigma_far']),
                        I_full=smooth(q['I_full']), sigma_left=smooth(q['sigma_left']),
                        D_inserted=abs_stat([q['sigma_left'], q['I_full']], [1, -1]),
                        D_pairs=abs_stat([q['sigma_far'], q['I_full']], [1, -1]),
                        D_pairs_minus_D_inserted=abs_stat([q['sigma_far'], q['sigma_left']], [1, -1])))
    fmt = []
    for set_name, (t_inf, t_mcq) in ITEM_SETS.items():
        for metric in ('acc', 'acc_mutual_info'):
            a, b = Q.get((t_inf, metric, 'P-S')), Q.get((t_mcq, metric, 'P-S'))
            if a is None or b is None:
                fmt.append(dict(item_set=set_name, metric=metric, contrast='P-S', status='not evaluable: '
                                'output of one of the two formats missing'))
                continue
            fmt.append(dict(item_set=set_name, metric=metric, contrast='P-S', status='complete',
                            tested_as_infill=t_inf, tested_as_mcq=t_mcq,
                            first_members=dict(n=4000, **smooth(lin_diff(a['sigma_X'], b['sigma_X']))),
                            both_members=dict(n=8000, **smooth(lin_diff(a['sigma_far'], b['sigma_far'])))))
    accuracies = model_accuracies(scores, mapping)
    hyp, h6 = hypotheses(Q, scores, mapping, fmt)
    env = environment_check(scores, mapping, table_path)
    return dict(rows=rows, sets=sets, format_differences=fmt, model_accuracies=accuracies, hypotheses=hyp,
                h6=h6, k4_reading=k4_reading(h6), environment_check=env)


def model_accuracies(scores, mapping):
    """Accuracy of every model and of A_sub by row and level (points), for every metric that a task lists."""
    out = []
    for task in C.TASK_ORDER:
        rows = mapping['rows'][task]
        groups = [('ordinary', [r for r in rows if r['member'] in ('item', 'first')])]
        if C.TASKS[task]['unit'] == 'pair':
            groups.append(('paired', [r for r in rows if r['member'] == 'second']))
        for metric in C.TASKS[task]['metrics']:
            if metric not in SCORE_COLUMNS:
                continue
            for series in SERIES_MODELS:
                v = series_values(scores, task, metric, series)
                if v is None:
                    continue
                for gname, sel in groups:
                    ids = np.array([r['doc_id'] for r in sel])
                    lv = np.array([r['pair_level'] for r in sel])
                    entry = dict(task=task, metric=metric, model=series, row=gname,
                                 all_items=float(v[ids].mean()),
                                 levels={str(d): float(v[ids[lv == d]].mean()) for d in C.LEVELS})
                    out.append(entry)
    return out


def point(scores, mapping, task, series, kind):
    """Point estimate (points) of a quantity of the ordinary row: never-inserted, all items, tau, sigma_X, I, D."""
    v = series_values(scores, task, C.TASKS[task]['metric'], series)
    if v is None:
        return None
    sel = [r for r in mapping['rows'][task] if r['member'] in ('item', 'first')]
    ids = np.array([r['doc_id'] for r in sel])
    lv = np.array([r['own_level'] for r in sel])
    sx, ii, tau = float(v[ids[lv == 0]].mean()), float(v[ids].mean()), float(v[ids[lv >= 1]].mean())
    return dict(never_inserted=sx, all_items=ii, sigma_X=sx, I=ii, tau=tau, D=abs(sx) - abs(ii))[kind]


def hypotheses(Q, scores, mapping, fmt):
    def q(task, series='P-S'):
        return Q.get((task, C.TASKS[task]['metric'], series))

    def na(task, series='P-S'):
        return missing_reason(scores, task, C.TASKS[task]['metric'], series)

    out = []

    def add(hid, role, statement, conditions, numbers):
        out.append(dict(id=hid, role=role, statement=statement, status=status_of(conditions),
                        conditions=conditions, numbers=numbers))

    # H1 PopQA
    p = q('popqa_hubble')
    if p is None:
        add('H1a', 'secondary', 'sigma_X(popqa) > 0, percentile interval above 0', [cond(None, na('popqa_hubble'))], {})
        add('H1b', 'secondary', '5 <= sigma_X(popqa) <= 14 points (point estimate)', [cond(None, na('popqa_hubble'))],
            {})
    else:
        sx = smooth(p['sigma_X'])
        add('H1a', 'secondary', 'sigma_X(popqa) > 0, percentile interval above 0',
            [cond(sx['estimate'] > 0 and sx['percentile_interval'][0] > 0)], dict(sigma_X=sx))
        add('H1b', 'secondary', '5 <= sigma_X(popqa) <= 14 points (point estimate)',
            [cond(5.0 - TOL <= sx['estimate'] <= 14.0 + TOL)], dict(sigma_X=sx))
    # H2 WinoGrande inserted and tested as infill
    w = q('winogrande_hubble_infill')
    if w is None:
        add('H2', 'primary', 'sigma_X(winogrande_infill) < 0 (percentile interval below 0) and D > 0 (rectangle '
            'interval above 0)', [cond(None, na('winogrande_hubble_infill'))], {})
    else:
        sx, d = smooth(w['sigma_X']), abs_stat([w['sigma_X'], w['I']], [1, -1])
        add('H2', 'primary', 'sigma_X(winogrande_infill) < 0 (percentile interval below 0) and D > 0 (rectangle '
            'interval above 0)', [cond(sx['estimate'] < 0 and sx['percentile_interval'][1] < 0),
                                  cond(d['estimate'] > 0 and d['rectangle_interval'][0] > 0)], dict(sigma_X=sx, D=d))
    # H3 test format
    m = q('winogrande_hubble_mcq_on_infill')
    if w is None or m is None:
        reason = na('winogrande_hubble_infill') if w is None else na('winogrande_hubble_mcq_on_infill')
        add('H3a', 'primary', 'D(winogrande_infill) - D(winogrande_mcq_on_infill) > 0, rectangle interval above 0',
            [cond(None, reason)], {})
        add('H3b', 'primary', 'Delta_format < 0 for the infill-inserted items, first members (4,000), percentile '
            'interval below 0', [cond(None, reason)], {})
    else:
        dd = abs_stat([w['sigma_X'], w['I'], m['sigma_X'], m['I']], [1, -1, -1, 1])
        add('H3a', 'primary', 'D(winogrande_infill) - D(winogrande_mcq_on_infill) > 0, rectangle interval above 0',
            [cond(dd['estimate'] > 0 and dd['rectangle_interval'][0] > 0)], dict(D_difference=dd))
        df = smooth(lin_diff(w['sigma_X'], m['sigma_X']))
        add('H3b', 'primary', 'Delta_format < 0 for the infill-inserted items, first members (4,000), percentile '
            'interval below 0', [cond(df['estimate'] < 0 and df['percentile_interval'][1] < 0)],
            dict(Delta_format_first_members=df))
    # H4
    x = q('winogrande_hubble_infill_on_mcq')
    if x is None:
        add('H4', 'secondary', 'sigma_X(winogrande_infill_on_mcq) < 0, percentile interval below 0',
            [cond(None, na('winogrande_hubble_infill_on_mcq'))], {})
    else:
        sx = smooth(x['sigma_X'])
        add('H4', 'secondary', 'sigma_X(winogrande_infill_on_mcq) < 0, percentile interval below 0',
            [cond(sx['estimate'] < 0 and sx['percentile_interval'][1] < 0)], dict(sigma_X=sx))
    # H5, row by row
    for task in H5_ROWS:
        r = q(task)
        hid = 'H5_' + C.TASKS[task]['table']
        if r is None:
            add(hid, 'secondary', f'D({C.TASKS[task]["table"]}) < 2.0 points, upper end of the rectangle interval',
                [cond(None, na(task))], {})
        else:
            d = abs_stat([r['sigma_X'], r['I']], [1, -1])
            add(hid, 'secondary', f'D({C.TASKS[task]["table"]}) < 2.0 points, upper end of the rectangle interval',
                [cond(d['rectangle_interval'][1] < 2.0)], dict(D=d))
    # H6
    h6 = h6_evaluate(scores, mapping)
    out.append(dict(id='H6', role='secondary', statement=h6['statement'], status=h6['status'],
                    conditions=h6['conditions'], numbers=dict(see='h6')))
    # H7
    mc = q('winogrande_hubble_mcq')
    if w is None:
        add('H7a', 'secondary', 'D_pairs > 0 for the infill-inserted items tested as infill, rectangle interval '
            'above 0', [cond(None, na('winogrande_hubble_infill'))], {})
        add('H7c', 'secondary', 'sigma_far < 0 for the infill-inserted items tested as infill (8,000 items), '
            'percentile interval below 0', [cond(None, na('winogrande_hubble_infill'))], {})
    else:
        dp = abs_stat([w['sigma_far'], w['I_full']], [1, -1])
        add('H7a', 'secondary', 'D_pairs > 0 for the infill-inserted items tested as infill, rectangle interval '
            'above 0', [cond(dp['estimate'] > 0 and dp['rectangle_interval'][0] > 0)], dict(D_pairs=dp))
        sf = smooth(w['sigma_far'])
        add('H7c', 'secondary', 'sigma_far < 0 for the infill-inserted items tested as infill (8,000 items), '
            'percentile interval below 0', [cond(sf['estimate'] < 0 and sf['percentile_interval'][1] < 0)],
            dict(sigma_far=sf))
    if mc is None:
        add('H7b', 'secondary', 'D_pairs - D_inserted < 0 for the items inserted and tested as multiple choice, '
            'rectangle interval below 0', [cond(None, na('winogrande_hubble_mcq'))], {})
    else:
        db = abs_stat([mc['sigma_far'], mc['sigma_left']], [1, -1])
        add('H7b', 'secondary', 'D_pairs - D_inserted < 0 for the items inserted and tested as multiple choice, '
            'rectangle interval below 0 (the common term |I_full| cancels: |sigma_far| - |sigma_left|)',
            [cond(db['estimate'] < 0 and db['rectangle_interval'][1] < 0)], dict(D_pairs_minus_D_inserted=db))
    order = ['H1a', 'H1b', 'H2', 'H3a', 'H3b', 'H4'] + ['H5_' + C.TASKS[t]['table'] for t in H5_ROWS] + \
        ['H6', 'H7a', 'H7b', 'H7c']
    out.sort(key=lambda h: order.index(h['id']))
    return out, h6


def sign(x):
    return (x > 0) - (x < 0)


def h6_evaluate(scores, mapping):
    """H6 with the per-row impact report. Rows: within / outside the criterion / not evaluable."""
    rows = []
    for task in H6_ROWS:
        name = C.TASKS[task]['table']
        need = [r for r in ('S', 'C1', 'C2') if not scores.get((r, task))]
        entry = dict(row=name, task=task, missing=[f'{r}/{task}' for r in C.ROLE_ORDER if not scores.get((r, task))])
        if need:
            entry.update(status='not_evaluable', reason='no complete output for ' + ', '.join(
                f'{r}/{task}' for r in need))
        else:
            a_s = {k: point(scores, mapping, task, 'S', k) for k in ('never_inserted', 'all_items')}
            a_sub = {k: point(scores, mapping, task, 'Asub', k) for k in ('never_inserted', 'all_items')}
            diff = {k: a_s[k] - a_sub[k] for k in a_s}
            within = all(abs(v) <= 1.5 + TOL for v in diff.values())
            entry.update(A_S=a_s, A_sub=a_sub, A_S_minus_A_sub=diff,
                         status='within' if within else 'outside',
                         reason='' if within else 'prespecified criterion |A_S - A_sub| <= 1.5 not met')
        if scores.get(('P', task)) and not need:
            readings = {}
            for ctl, series in (('S', 'P-S'), ('A_sub', 'P-Asub')):
                readings[ctl] = {k: point(scores, mapping, task, series, k) for k in ('tau', 'sigma_X', 'I', 'D')}
            entry['readings_with_each_control'] = readings
            entry['change_A_sub_minus_S'] = {k: readings['A_sub'][k] - readings['S'][k] for k in readings['S']}
            entry['same_sign'] = {k: sign(readings['S'][k]) == sign(readings['A_sub'][k])
                                  for k in ('tau', 'sigma_X', 'I', 'D')}  # H6 decides on sigma_X and D
        rows.append(entry)
    n_within = sum(r['status'] == 'within' for r in rows)
    n_out = sum(r['status'] == 'outside' for r in rows)
    part1 = (cond(True) if n_within >= 5 else cond(False, f'{n_out} rows outside 1.5 points') if n_out >= 2 else
             cond(None, f'{n_within} rows within, {n_out} outside, {6 - n_within - n_out} not evaluable: the count of '
                        'five cannot be decided'))
    part2 = []
    for task in H6_SIGN_ROWS:
        r = next(x for x in rows if x['task'] == task)
        if 'same_sign' not in r:
            part2.append(cond(None, f'{r["row"]}: signs not evaluable (no complete output for '
                                    f'{", ".join(r["missing"])})'))
        else:
            ok = r['same_sign']['sigma_X'] and r['same_sign']['D']
            part2.append(cond(ok, '' if ok else f'{r["row"]}: sign of sigma_X or D differs between the controls'))
    conditions = [part1] + part2
    return dict(statement='|A_S - A_sub| <= 1.5 points (point estimates) on the never-inserted items and on all '
                          'items for at least five of the six ordinary rows, and for winogrande_infill and '
                          'winogrande_mcq the same sign of sigma_X and of D with either control',
                status=status_of(conditions), conditions=conditions, rows_within=n_within, rows_outside=n_out,
                rows_not_evaluable=6 - n_within - n_out, rows=rows)


def k4_reading(h6):
    """How the K4 readings of the public-table reanalysis are reported (design v04, section 7). Row by row: a row
    outside the criterion has its K4 readings of tau, sigma_X, I and D marked as depending on the substitute control;
    a sign of sigma_X or D that differs between the controls (the two WinoGrande rows) is marked as not reproduced with
    the standard control; a row without the outputs it needs cannot yet be judged. When H6 is not evaluable, the
    robustness of the K4 readings to the choice of control cannot yet be judged."""
    rows = []
    for r in h6['rows']:
        affected = []
        if r['status'] == 'outside':
            affected += [f"K4 {q}({r['row']}) depends on the substitute control" for q in K4_QUANTITIES]
        if r['task'] in H6_SIGN_ROWS and 'same_sign' in r:
            affected += [f"sign of K4 {q}({r['row']}) not reproduced with the standard control"
                         for q in ('sigma_X', 'D') if not r['same_sign'][q]]
        signs_missing = r['task'] in H6_SIGN_ROWS and 'same_sign' not in r
        reason = r.get('reason', '')
        if signs_missing:
            reason = '; '.join(x for x in (reason, 'signs not evaluable: no complete output for ' +
                                           ', '.join(r['missing'])) if x)
        if affected:
            robustness = 'affected; signs cannot yet be judged' if signs_missing else 'affected'
        elif r['status'] == 'not_evaluable' or signs_missing:
            robustness = 'cannot yet be judged'
        else:
            robustness = 'within the prespecified criterion'
        rows.append(dict(row=r['row'], task=r['task'], status=r['status'], robustness=robustness,
                         affected_readings=affected, reason=reason))
    if h6['status'] == 'not_evaluable':
        missing = '; '.join(c['reason'] for c in h6['conditions'] if c['value'] is None)
        statement = ('the robustness of the K4 readings to the choice of control cannot yet be judged (H6 not '
                     f'evaluable: {missing})')
    elif h6['status'] == 'not_met':
        statement = ('H6 not met: the K4 readings named row by row under affected_readings depend on the substitute '
                     'control or are not reproduced with the standard control; the other rows are within the criterion '
                     'or cannot yet be judged, as stated for each')
    else:
        statement = 'H6 holds: the K4 readings agree with the standard control within the prespecified criterion'
        if any(x['affected_readings'] for x in rows):
            statement += '; the row outside the criterion is named under affected_readings'
        if any(x['robustness'] == 'cannot yet be judged' for x in rows):
            statement += '; rows that lack an output they need cannot yet be judged, as stated for each'
    return dict(h6_status=h6['status'], statement=statement, rows=rows)


def mapping_record(mapping_dir):
    mp = R.load_mapping_with_hash(mapping_dir)
    return mp


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='stage', required=True)
    e = sub.add_parser('export')
    e.add_argument('--root', required=True)
    e.add_argument('--mapping', required=True)
    e.add_argument('--out', required=True)
    e.add_argument('--roles', default=','.join(C.ROLE_ORDER))
    for name in ('env-check', 'full'):
        s = sub.add_parser(name)
        s.add_argument('--scores', required=True)
        s.add_argument('--mapping', required=True)
        s.add_argument('--table', required=True)
        s.add_argument('--out', required=True)
    s.add_argument('--draws', type=int, default=DRAWS)
    a = ap.parse_args()
    if a.stage == 'export':
        rec = export_scores(a.root, a.mapping, a.out, roles=a.roles.split(','))
        print(json.dumps({k: v for k, v in rec.items() if k != 'sources'}, indent=1))
        print('complete pairs:', sum(v['complete'] for v in rec['sources'].values()), 'of', len(rec['sources']))
        return
    mapping = mapping_record(a.mapping)
    scores = read_scores(a.scores)
    sources_path = Path(str(a.scores) + '.sources.json')
    header = dict(analysis=ANALYSIS_VERSION, stage=a.stage, written_utc=utc_now(),
                  scores_sha256=C.sha256_file(a.scores),
                  scores_sources_sha256=C.sha256_file(sources_path) if sources_path.exists() else None,
                  mapping_manifest_sha256=mapping['manifest_sha256'], public_table_sha256=C.sha256_file(a.table),
                  analysis_sha256=C.sha256_file(Path(__file__)), numpy_version=np.__version__,
                  pairs_present=sorted(f'{r}/{t}' for (r, t), v in scores.items() if v),
                  pairs_with_other_item_count=sorted(f'{r}/{t}' for (r, t), v in scores.items() if v is None))
    scores = {k: v for k, v in scores.items() if v}
    if a.stage == 'env-check':
        result = dict(header, environment_check=environment_check(scores, mapping, a.table))
    else:
        header.update(draws=a.draws, seed=SEED, alpha=ALPHA)
        result = dict(header, **full_analysis(scores, mapping, a.table, draws=a.draws))
    C.write_json_atomic(a.out, result)
    if a.stage == 'env-check':
        ec = result['environment_check']
        print('environment check:', ec['status'], {k: ec.get(k) for k in ('rows_within_half_point',
                                                                          'cells_within_1_point')})
    else:
        for h in result['hypotheses']:
            print(h['id'], h['status'])
        print('environment check:', result['environment_check']['status'])


if __name__ == '__main__':
    main()
