"""Independent recomputation of the confirmatory experiment of the language-model variants study (E9), written after the
frozen analysis ran; not part of the frozen analysis and no input of any reading.

Plain numpy and the standard library from the exported files of the twelve verified sessions, the worlds (metadata, texts,
masks), the token-piece tables and the exported files of the verified runs of the calculation without training. The frozen
scorer, the frozen analysis scripts, the answers module and the runners are not imported; the rules are written again from
the design (protocol/llm_variants_confirmatory_design_v01.json).

  unit values   primary loss: mean of the token losses of the target of a unit, recomputed from token_nll, token_offsets
                and target_start and compared with the stored loss_target; cell a, loss of the result tokens: the target
                tokens that overlap the number after '=' of a calculation <<...=n>>; accuracy of the generated answer,
                strict reading: the number read after '####' (cell a) or the first number (cell b) equals the answer
  per world     tau and sigma_X of Z and of Z_complement, Ghat of both from the released weights as reference, and their
                halves; tau, sigma_sib, sigma_far and sigma_X of Q; group means within the strata of the world metadata,
                the strata weighted equally; siblings by the pair of the world metadata
  per stratum   means over the worlds, ratios of sums, the exact sign-flip test, the readings E, B and S and the summary
                over the three families; the percentile intervals with the key of the design
  predictions   lambda_X at half saturation of the calculation without training, displacement times 1 and times 10, the
                ratio to the measured value and the criterion
  GSM-Symbolic  the pooled numbers of the primary loss and of the generated answer
Every number is compared with evidence/llm_variants_v01/confirmatory/analysis/RESULT.json.

Usage: python3 scripts/recompute_llm_variants_confirmatory_independent_v01.py
The record evidence/llm_variants_v01/confirmatory/analysis/independent_recomputation_v01.json is written once.
"""
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
import hashlib, json, math, re

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / 'evidence/llm_variants_v01/confirmatory'
WORLDS = ROOT / 'data/llm_variants_v01/confirmatory/worlds'
SYMBOLIC = ROOT / 'data/llm_variants_v01/confirmatory/symbolic_worlds_v02'
PIECES = ROOT / 'data/llm_variants_v01/pilot/token_pieces'
RESULT = EV / 'analysis/RESULT.json'
OUT = EV / 'analysis/independent_recomputation_v01.json'
FAMILIES = ('qwen3_17b', 'eurollm_17b', 'granite4_1b')
CELLS, RATES, INDEX, SYMBOLIC_INDEX = ('a', 'b'), ('r0', 'H'), tuple(range(11, 19)), (21, 22)
VALUES = dict(a=('primary', 'results', 'generated'), b=('primary', 'generated'))
LEVEL, MIN_WORLDS, FAMILIES_MIN, KEY, DRAWS = 0.05, 6, 2, (20261128, 9), 10000
RATIO_MIN, RATIO_MAX, SCALE = 0.5, 2.0, dict(r0=1, H=10)
NUMBER = r'-?[0-9][0-9,]*(?:\.[0-9]+)?'
CALCULATION, FINAL = re.compile(r'<<[^<>=]*=(-?[0-9]+)>>'), re.compile(r'####[ \t]*(-?[0-9]+)\s*$')
READ_A, READ_B = re.compile(r'[ \t]*(' + NUMBER + ')'), re.compile('(' + NUMBER + ')')
TOLERANCE = 1e-9
STATE = dict(loss_gap=0.0)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def jobs_of(session):
    rec = json.loads((EV / 'sessions' / f'{session}_verification.json').read_text())
    if not (rec['status'] == 'passed' and rec['complete'] is True and rec['test_mode'] is False):
        raise SystemExit('No passed verification record: ' + session)
    return EV / 'run_copies' / rec['run_id'] / 'out' / 'jobs'


def session_of(family, cell, w):
    part = 'symbolic' if w >= 20 else ('confirm_b' if cell == 'b' else 'confirm_a1' if w <= 14 else 'confirm_a2')
    return f'{family}_variants_{part}'


def world_of(folder, name, family, pieces):
    meta = json.loads((folder / name / 'world_metadata.json').read_text())
    texts = json.loads((folder / name / 'texts.json').read_text())['units']
    with np.load(folder / name / 'arrays.npz', allow_pickle=False) as z:
        ids, off, start = z[f'{family}__unit_ids'], z[f'{family}__unit_offsets'], z[f'{family}__unit_target_start']
        masks = {p: z['mask_' + p].astype(bool) for p in ('Z', 'Z_complement', 'Q')}
    units = meta['units']
    pair = np.array([u['pair_id'] for u in units])
    twin = np.array([next(j for j in range(64) if j != i and pair[j] == pair[i]) for i in range(64)])
    classes = []
    for i, u in enumerate(units):
        target, toks = texts[i][u['bounds'][0]:], [pieces[int(t)] for t in ids[off[i] + start[i]:off[i + 1]]]
        if ''.join(toks) != target:
            raise SystemExit('The pieces of a target do not give its text: ' + name)
        spans, pos, cls = [m.span(1) for m in CALCULATION.finditer(target)], 0, []
        for t in toks:
            lo, hi = pos, pos + len(t)
            pos = hi
            cls.append(any(lo < e and s < hi for s, e in spans))
        classes.append(np.array(cls, dtype=bool))
    return dict(stratum=np.array([u['stratum'] for u in units]), twin=twin, masks=masks, answers=[int(u['answer']) for u in units], result_tokens=classes, cell=meta['cell'])


def reads_answer(cell, text, answer):
    if cell == 'a':
        k = text.find('####')
        m = None if k < 0 else READ_A.match(text, k + 4)
    else:
        m = READ_B.search(text)
    if m is None:
        return 0.0
    whole, _, fraction = m.group(1).replace(',', '').partition('.')
    return float(fraction.strip('0') == '' and int(whole) == answer)


def unit_values(job, world, pieces, file='evaluation.npz', generated=True):
    if json.loads((job / 'result.json').read_text())['status'] != 'passed':
        raise SystemExit('A job did not pass: ' + job.name)
    with np.load(job / file, allow_pickle=False) as z:
        nll, off, start, stored = z['token_nll'].astype(np.float64), z['token_offsets'], z['target_start'], z['loss_target']
    out = dict(primary=np.empty(64), results=np.full(64, np.nan))
    for u in range(64):
        target = nll[off[u] + start[u] - 1:off[u + 1]]
        out['primary'][u] = target.mean()
        if world['cell'] == 'a' and world['result_tokens'][u].any():
            if len(target) != len(world['result_tokens'][u]):
                raise SystemExit('Token losses and target of a unit differ in length: ' + job.name)
            out['results'][u] = target[world['result_tokens'][u]].mean()
    STATE['loss_gap'] = max(STATE['loss_gap'], float(np.max(np.abs(out['primary'] - stored))))
    if generated:
        with np.load(job / 'generation.npz', allow_pickle=False) as z:
            gen, goff = z['gen_ids'], z['gen_offsets']
        text = lambda u: ''.join(pieces[int(t)] if 0 <= int(t) < len(pieces) else '' for t in gen[goff[u]:goff[u + 1]])
        out['generated'] = np.array([reads_answer(world['cell'], text(u), world['answers'][u]) for u in range(64)])
    return out


def group(values, select, stratum):
    return float(np.mean([values[(stratum == k) & select].mean() for k in sorted(set(stratum.tolist()))]))


def world_numbers(F, Y, world):
    """World-level numbers of one value; Y: {policy: 64 numbers} with C, Z, Z_complement, Q; F the released weights."""
    st, row = world['stratum'], {}
    for p, tag in (('Z', 'Z'), ('Z_complement', 'Z_complement')):
        m, d, ref = world['masks'][p], Y[p] - Y['C'], Y[p] - F
        row['tau_' + tag], row['sigma_X_' + tag] = group(d, m, st), group(d, ~m, st)
        row['Ghat_' + tag] = group(ref, m, st) - group(ref, ~m, st)
    row['tau_half'], row['sigma_X_half'] = (row['tau_Z'] + row['tau_Z_complement']) / 2, (row['sigma_X_Z'] + row['sigma_X_Z_complement']) / 2
    row['Ghat_half'] = (row['Ghat_Z'] + row['Ghat_Z_complement']) / 2
    m, d = world['masks']['Q'], Y['Q'] - Y['C']
    sib, far = ~m & m[world['twin']], ~m & ~m[world['twin']]
    row.update(tau_Q=group(d, m, st), sigma_sib=group(d, sib, st), sigma_far=group(d, far, st), sigma_X_Q=group(d, ~m, st))
    row['sib_minus_far'] = row['sigma_sib'] - row['sigma_far']
    return row


def total(rows, key):
    return math.fsum(r[key] for r in rows)


def share(rows, numer, denom):
    d = total(rows, denom)
    return None if d == 0 else total(rows, numer) / d


def pool(rows):
    n = len(rows)
    return dict(tau_half=total(rows, 'tau_half') / n, sigma_X_half=total(rows, 'sigma_X_half') / n, lambda_X=share(rows, 'sigma_X_half', 'tau_half'),
                G_over_tau=share(rows, 'Ghat_half', 'tau_half'), tau_Q=total(rows, 'tau_Q') / n, sigma_sib=total(rows, 'sigma_sib') / n, sigma_far=total(rows, 'sigma_far') / n,
                lambda_sib=share(rows, 'sigma_sib', 'tau_Q'), lambda_far=share(rows, 'sigma_far', 'tau_Q'), sib_minus_far_over_tau=share(rows, 'sib_minus_far', 'tau_Q'),
                lambda_X_Q=share(rows, 'sigma_X_Q', 'tau_Q'))


def flip(values):
    v = np.asarray(values, dtype=np.float64)
    m = v.mean()
    means = np.array([np.dot(s, v) / len(v) for s in product((1.0, -1.0), repeat=len(v))])
    return dict(mean=float(m), p=float(np.mean(np.abs(means) >= abs(m) * (1 - 1e-12))))


def readings(tests, benefit):
    side = lambda t: 'established' if t['p'] < LEVEL and t['mean'] * benefit > 0 else 'opposite' if t['p'] < LEVEL and t['mean'] * benefit < 0 else 'not established'
    out = dict(E_half=side(tests['tau_half']), E_quarter=side(tests['tau_Q']))
    out['B'] = 'undetermined' if out['E_half'] != 'established' else 'established' if tests['sigma_X_half']['p'] < LEVEL else 'not established'
    out['S'] = 'undetermined' if out['E_quarter'] != 'established' else 'established' if tests['sib_minus_far']['p'] < LEVEL else 'not established'
    out['B_under'] = None if out['B'] != 'established' else bool(tests['sigma_X_half']['mean'] * benefit > 0)
    out['S_sibling'] = None if out['S'] != 'established' else bool(tests['sib_minus_far']['mean'] * benefit > 0)
    return out


def intervals(rows):
    n = len(rows)
    draw = np.random.default_rng(np.random.SeedSequence(list(KEY) + [n])).integers(0, n, size=(DRAWS, n))
    def one(numer, denom):
        a, b = np.array([r[numer] for r in rows]), np.array([r[denom] for r in rows])
        d = b[draw].sum(axis=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            v = np.where(d != 0, a[draw].sum(axis=1) / d, np.nan)
        v = v[np.isfinite(v)]
        return None if v.size == 0 else [float(x) for x in np.quantile(v, [0.025, 0.975])]
    return dict(lambda_X=one('sigma_X_half', 'tau_half'), G_over_tau=one('Ghat_half', 'tau_half'), lambda_sib=one('sigma_sib', 'tau_Q'), lambda_far=one('sigma_far', 'tau_Q'),
                sib_minus_far_over_tau=one('sib_minus_far', 'tau_Q'))


def main():
    if OUT.exists():
        raise SystemExit('The record exists: ' + str(OUT))
    result = json.loads(RESULT.read_text())
    pieces = {f: json.loads((PIECES / f'{f}.json').read_text()) for f in FAMILIES}
    mine, flags, measured = {}, {}, {}

    def put(path, value):
        mine[path] = value

    for family in FAMILIES:
        for cell in CELLS:
            worlds = {w: world_of(WORLDS, f'{cell}_{w}', family, pieces[family]) for w in INDEX}
            F = {w: unit_values(jobs_of(session_of(family, cell, w)) / f'f_eval_{family}_{cell}_{w}', worlds[w], pieces[family]) for w in INDEX}
            for rate in RATES:
                Y = {w: {p: unit_values(jobs_of(session_of(family, cell, w)) / f'train_{family}_{cell}_{w}_{p}_{rate}', worlds[w], pieces[family]) for p in ('C', 'Z', 'Z_complement', 'Q')}
                     for w in INDEX}
                for value in VALUES[cell]:
                    rows = [world_numbers(F[w][value], {p: Y[w][p][value] for p in Y[w]}, worlds[w]) for w in INDEX]
                    base = f'families/{family}/cells/{cell}/{rate}/{value}'
                    for w, row in zip(INDEX, rows):
                        for k in ('tau_half', 'sigma_X_half', 'Ghat_half', 'tau_Z', 'tau_Z_complement', 'sigma_X_Z', 'sigma_X_Z_complement', 'tau_Q', 'sigma_sib', 'sigma_far', 'sigma_X_Q', 'sib_minus_far'):
                            put(f'{base}/by_world/{cell}_{w}/{k}', row[k])
                    pooled = pool(rows)
                    for k, v in pooled.items():
                        put(f'{base}/pooled/{k}', v)
                    tests = {k: flip([r[k] for r in rows]) for k in ('tau_half', 'tau_Q', 'sigma_X_half', 'sib_minus_far', 'sigma_sib', 'sigma_far')}
                    for k, t in tests.items():
                        put(f'{base}/tests/{k}/mean', t['mean'])
                        put(f'{base}/tests/{k}/p', t['p'])
                    r = readings(tests, 1 if value == 'generated' else -1)
                    for k in ('E_half', 'E_quarter', 'B', 'S'):
                        put(f'{base}/readings/{k}', r[k])
                    flags[(family, cell, rate, value)] = r
                    for k, v in intervals(rows).items():
                        put(f'{base}/intervals/{k}', v)
                    if value == 'primary':
                        put(f'{base}/mean_control_loss', float(np.mean([Y[w]['C']['primary'].mean() for w in INDEX])))
                        if cell == 'a':
                            measured[(family, rate)] = pooled
        # predictions: the calculation without training on the worlds of cell a
        emu = jobs_of(f'{family}_variants_emulation')
        worlds = {w: world_of(WORLDS, f'a_{w}', family, pieces[family]) for w in INDEX}
        for rate in RATES:
            file = 'evaluation.npz' if SCALE[rate] == 1 else 'evaluation_x10.npz'
            rows = []
            for w in INDEX:
                Y = {p: unit_values(emu / f'emu_{family}_a_{w}_{p}', worlds[w], pieces[family], file, generated=False)['primary'] for p in ('C', 'Z', 'Z_complement', 'Q')}
                rows.append(world_numbers(Y['C'], Y, worlds[w]))                     # the reference does not enter the numbers used here
            p, m = pool(rows), measured[(family, rate)]
            base = f'predictions/families/{family}/{rate}'
            put(f'{base}/lambda_X/predicted', p['lambda_X'])
            put(f'{base}/lambda_X/measured', m['lambda_X'])
            put(f'{base}/predicted_over_measured', p['lambda_X'] / m['lambda_X'])
            put(f'{base}/confirmed', bool(p['lambda_X'] * m['lambda_X'] > 0 and RATIO_MIN <= p['lambda_X'] / m['lambda_X'] <= RATIO_MAX))
            put(f'{base}/sib_minus_far_over_tau/predicted', p['sib_minus_far_over_tau'])
            put(f'{base}/tau_half/predicted', p['tau_half'])
        # GSM-Symbolic, descriptive, at H
        for cell in CELLS:
            worlds = {w: world_of(SYMBOLIC, f'{cell}_{w}', family, pieces[family]) for w in SYMBOLIC_INDEX}
            jobs = jobs_of(f'{family}_variants_symbolic')
            F = {w: unit_values(jobs / f'f_eval_{family}_{cell}_{w}', worlds[w], pieces[family]) for w in SYMBOLIC_INDEX}
            Y = {w: {p: unit_values(jobs / f'train_{family}_{cell}_{w}_{p}_H', worlds[w], pieces[family]) for p in ('C', 'Z', 'Z_complement', 'Q')} for w in SYMBOLIC_INDEX}
            for value in ('primary', 'generated'):
                rows = [world_numbers(F[w][value], {p: Y[w][p][value] for p in Y[w]}, worlds[w]) for w in SYMBOLIC_INDEX]
                for k, v in pool(rows).items():
                    put(f'symbolic/{family}/{cell}/{value}/pooled/{k}', v)

    # summary over the three families
    for cell in CELLS:
        for rate in RATES:
            for value in VALUES[cell]:
                for reading, key in (('E_half', None), ('E_quarter', None), ('B', 'B_under'), ('S', 'S_sibling')):
                    holds = [f for f in FAMILIES if flags[(f, cell, rate, value)][reading] == 'established']
                    put(f'summary/{cell}/{rate}/{value}/{reading}/k', len(holds))
                    if key is None:
                        stated = len(holds) >= FAMILIES_MIN
                    else:
                        sides = [flags[(f, cell, rate, value)][key] for f in holds]
                        stated = max(sides.count(True), sides.count(False)) >= FAMILIES_MIN
                    put(f'summary/{cell}/{rate}/{value}/{reading}/stated', stated)
    for rate in RATES:
        put(f'predictions/k_of_3/{rate}', sum(mine[f'predictions/families/{f}/{rate}/confirmed'] for f in FAMILIES))

    def get(obj, path):
        for part in path.split('/'):
            obj = obj[part]
        return obj

    worst, differ, numbers = 0.0, [], 0
    for path, v in mine.items():
        theirs = get(result, path)
        pairs = list(zip(v, theirs)) if isinstance(v, list) and isinstance(theirs, list) else [(v, theirs)]
        for a, b in pairs:
            if isinstance(a, float) and isinstance(b, (int, float)) and not isinstance(b, bool):
                numbers += 1
                gap = abs(a - b)
                worst = max(worst, gap)
                if gap > TOLERANCE * max(1.0, abs(b)):
                    differ.append(path)
            elif a != b:
                differ.append(path)
    directions = {}
    for (family, cell, rate, value), r in flags.items():
        theirs = result['families'][family]['cells'][cell][rate][value]['readings']
        if r['B'] == 'established' and ('underestimates' in theirs['B_direction']) != r['B_under']:
            differ.append(f'direction of B: {family} {cell} {rate} {value}')
        if r['S'] == 'established' and ('siblings favoured' in theirs['S_direction']) != r['S_sibling']:
            differ.append(f'direction of S: {family} {cell} {rate} {value}')
        directions[f'{family}/{cell}/{rate}/{value}'] = dict(B_underestimates=r['B_under'], S_siblings_favoured=r['S_sibling'])
    out = dict(record_id='llm_variants_confirmatory_independent_recomputation_v01', created_utc=datetime.now(timezone.utc).isoformat(),
               result='evidence/llm_variants_v01/confirmatory/analysis/RESULT.json', result_sha256=sha(RESULT), script_sha256=sha(__file__),
               entries_compared=len(mine), numbers_compared=numbers, tolerance=TOLERANCE, largest_difference=worst, different=sorted(set(differ))[:60],
               largest_gap_between_recomputed_and_stored_unit_loss=STATE['loss_gap'], directions=directions,
               not_recomputed='the loss by the other token classes, the second reading of a generated answer, the teacher-forced accuracies, the accuracies by group',
               agree=not differ)
    OUT.write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps({k: out[k] for k in ('entries_compared', 'numbers_compared', 'largest_difference', 'largest_gap_between_recomputed_and_stored_unit_loss', 'agree')}), out['different'][:8])


if __name__ == '__main__':
    main()
