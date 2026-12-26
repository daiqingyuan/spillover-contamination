#!/usr/bin/env python3
"""Tables of the registered re-analysis of the public Hubble evaluation table (https://osf.io/c457r).

Reads evidence/hubble_table_reanalysis_v01/RESULT.json and writes SUMMARY.md beside it: every number of the
summary is copied from the result, nothing is recomputed. Standard library only.

    python3 scripts/summarize_hubble_table_reanalysis_v01.py
"""
import hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC, OUT = 'evidence/hubble_table_reanalysis_v01/RESULT.json', 'evidence/hubble_table_reanalysis_v01/SUMMARY.md'
PRIMARY = ('K1', 'K2', 'K3', 'K4')
NAME = {'K1': '1B / 500B', 'K2': '8B / 100B', 'K3': '8B / 500B', 'K4': '1B / 100B'}
TASKS = ('popqa', 'mmlu', 'hellaswag', 'piqa', 'winogrande_infill', 'winogrande_mcq', 'ellie', 'munch')
LEVELS = ('1', 'all', 'high')


def num(x):
    return f'{x:+.1f}'.replace('-', '−')


def eff(e):
    return num(e['value']) + ('*' if e.get('exceeds_run_difference') else '') + f" ({e['se']:.1f})"


def ratio(d, key):
    r = d.get(key)
    if not d['ratios_reported'] or r is None:
        return '–'
    lo, hi = r['interval']
    s = f"{r['value']:.2f} [{lo:.2f}, {hi:.2f}]".replace('-', '−')
    return s + (' (imprecise)' if d['ratios_imprecise'] else '')


def main():
    R = json.loads((ROOT / SRC).read_text())
    L = ['# Re-analysis of the public Hubble evaluation table: summary', '',
         f"Registered design: https://osf.io/c457r. Source of every number: `{SRC}` (SHA-256 {hashlib.sha256((ROOT / SRC).read_bytes()).hexdigest()}).",
         'Accuracy points, positive = better. g, gain of the inserted items against the control model; s_far, change of the never-inserted items; '
         'G_far, inserted minus never-inserted items within the exposed model; share = G/g; λ = s/g. Standard errors under independence in parentheses; '
         '* the effect exceeds the difference between two training runs by the registered criterion. Ratios with 2.5% and 97.5% quantiles; '
         '– the gain is below 2 points or below twice its standard error.', '',
         '## Checks at the opening of the table', '',
         f"- Rows: {sum(v['status'] == 'confirmed' for v in R['row_checks'].values())} of {len(R['row_checks'])} confirmed; tasks set aside: {R['excluded_tasks'] or 'none'}; "
         f"rows with computed standard errors: {R['fallback_rows'] or 'none'}.",
         f"- Largest residual of the identities of Proposition 1: {R['largest_identity_residual']:.2e} points.",
         f"- X1: |b_far| within twice its standard error in {R['X1']['within_two_se']} of {R['X1']['cells']} cells ({100 * R['X1']['share']:.1f}%); holds: {R['X1']['holds']}.", '',
         '## Difference between two training runs (1B / 100B, all items of a row)', '', '| Row | placebo pair | exposed pair | δ_run |', '|---|---|---|---|']
    for row, v in R['run_scale'].items():
        L.append(f"| {row} | {num(v['delta_C'])} | {num(v['delta_E'])} | {v['delta_run']:.2f} |")
    L += ['', '## Ordinary held-out comparison, primary contrasts', '',
          '| Test set | Contrast | Level | g | s_far | G_far | share G_far/g | λ_far | benchmark-wide change |', '|---|---|---|---|---|---|---|---|---|']
    for task in TASKS:
        for K in PRIMARY:
            t = R['contrasts'][K]['tasks'][task]
            infl = t['inflation']['value'] if isinstance(t['inflation'], dict) else t['inflation']
            for lv in LEVELS:
                d = t['levels'].get(lv)
                if d is None:
                    continue
                L.append(f"| {task} | {NAME[K]} | {lv} | {eff(d['g'])} | {eff(t['s_far'])} | {num(d['G_far']['value'])} ({d['G_far']['se']:.1f}) | {ratio(d, 'share_far')} | {ratio(d, 'lambda_far')} | {num(infl)} |")
    L += ['', '## Comparison with the minimal pair of opposite answer (WinoGrande), primary contrasts', '',
          '| Format | Contrast | Level | g | s_pair | G_pair | share G_pair/g | λ_sib | share G_star/g |', '|---|---|---|---|---|---|---|---|---|']
    for task in ('winogrande_infill', 'winogrande_mcq'):
        for K in PRIMARY:
            t = R['contrasts'][K]['tasks'][task]
            for lv in ('1', '4', '16', '64', '256', 'all', 'high'):
                d = t['levels'][lv]
                L.append(f"| {task} | {NAME[K]} | {lv} | {eff(d['g'])} | {eff(d['s_pair'])} | {num(d['G_pair']['value'])} ({d['G_pair']['se']:.1f}) | {ratio(d, 'share_pair')} | {ratio(d, 'lambda_sib')} | {ratio(d, 'share_star')} |")
    L += ['', '## Other relatives, primary contrasts (pooled over all inserted items)', '', '| Relative | Contrast | change of the relative | λ |', '|---|---|---|---|']
    for K in PRIMARY:
        for rel, d in R['other_relatives'][K].items():
            x = d['all']
            key = next(k for k in x if k.startswith('s_'))
            lam = next((x[k] for k in x if k.startswith('lambda')), None)
            lam = lam['value'] if isinstance(lam, dict) else lam
            L.append(f"| {rel} | {NAME[K]} | {eff(x[key])} | {'–' if lam is None else f'{lam:.2f}'.replace('-', chr(0x2212))} |")
    (ROOT / OUT).write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('written', OUT, len(L), 'lines', hashlib.sha256((ROOT / OUT).read_bytes()).hexdigest()[:16])


if __name__ == '__main__':
    main()
