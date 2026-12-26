#!/usr/bin/env python3
"""Table of the analysis of ELLie with exact_match (not registered). Every number is copied from the result file.

    python3 scripts/summarize_hubble_ellie_exact_match_posthoc_v02.py
"""
import hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC, OUT = 'evidence/hubble_ellie_exact_match_posthoc_v02/RESULT.json', 'evidence/hubble_ellie_exact_match_posthoc_v02/SUMMARY.md'
NAME = {'K1': '1B / 500B', 'K2': '8B / 100B', 'K3': '8B / 500B'}


def num(x):
    return f'{x:+.1f}'.replace('-', '−')


def eff(e):
    return num(e['value']) + ('*' if e.get('exceeds_run_difference') else '') + f" ({e['se']:.1f})"


def ratio(d, key):
    if not d['ratios_reported']:
        return '–'
    lo, hi = d[key]['interval']
    return f"{d[key]['value']:.2f} [{lo:.2f}, {hi:.2f}]".replace('-', '−') + (' (imprecise)' if d['ratios_imprecise'] else '')


def main():
    R = json.loads((ROOT / SRC).read_text())
    rc, rs, w = R['row_checks']['ellie'], R['run_scale']['ellie'], R['within_model_only']
    L = ['# ELLie with exact_match of the generation task: summary (not registered)', '',
         f"{R['status'][0].upper() + R['status'][1:]}. Rules: `{R['rules']}`. Source of every number: `{SRC}` (SHA-256 {hashlib.sha256((ROOT / SRC).read_bytes()).hexdigest()}).",
         'The registered result of ELLie (metric acc: at the floor, no ratio) stands beside this one in `evidence/hubble_table_reanalysis_v01/`.', '',
         'Accuracy points, positive = better. The row of level 0 of ELLie holds minimal variants of inserted items (nearly the same wording, the same answer). '
         'g, gain of the inserted items against the standard model; s(0), change of the never-inserted variants; G, inserted minus never-inserted items within the exposed model; '
         'share = G/g; λ = s(0)/g. Standard errors under independence in parentheses; ratios with 2.5% and 97.5% quantiles.', '',
         f"- Row check: {rc['status']} ({rc['eligible_cells']} cells in the range, share consistent {rc['consistent_share']:.2f}); models with the metric: {len(R['models_with_metric'])}.",
         f"- * the effect exceeds a difference between two training runs of {rs['delta_run']:.2f} points; {rs['source']}.",
         f"- Largest residual of the identity of Proposition 1: {R['largest_identity_residual']:.2e} points.", '',
         '| Contrast | Level | Items | exposed | standard | g | s(0) | G | share G/g | λ | benchmark-wide change |', '|---|---|---|---|---|---|---|---|---|---|---|']
    for K, c in R['contrasts'].items():
        t = c['tasks']['ellie']
        for lv in ('1', '16', '256', 'all'):
            d = t['levels'][lv]
            L.append(f"| {NAME[K]} | {lv} | {d['items']} | {d['P']:.1f} | {d['S']:.1f} | {eff(d['g'])} | {eff(t['s_far'])} | {num(d['G_far']['value'])} ({d['G_far']['se']:.1f}) | "
                     f"{ratio(d, 'share_far')} | {ratio(d, 'lambda_far')} | {num(t['inflation'])} |")
    L += ['', f"## Inside the perturbed 1B / 100B model (its controls lack the metric)", '', f"Never-inserted items: {w['P0']['value']:.1f} ({w['P0']['se']:.1f}).", '',
          '| Level | exposed | G |', '|---|---|---|']
    for lv in ('1', '16', '256', 'all'):
        x = w['levels'][lv]
        L.append(f"| {lv} | {x['P']:.1f} | {num(x['G_far']['value'])} ({x['G_far']['se']:.1f}) |")
    L += ['', '## Background terms of the standard models, S(d) − S(0)', '', '| Model | Level | b | SE |', '|---|---|---|---|']
    for b in R['background_terms']:
        L.append(f"| {b['model']} | {b['level']} | {num(b['b_far'])} | {b['se']:.1f} |")
    (ROOT / OUT).write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('written', OUT, hashlib.sha256((ROOT / OUT).read_bytes()).hexdigest()[:16])


if __name__ == '__main__':
    main()
