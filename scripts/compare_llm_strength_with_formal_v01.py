"""Descriptive comparison of E4 (the language-model module with ten times the learning rates) with the formal run. Runs after
the training sessions of E4 are analysed and decides nothing (protocol/llm_module_strength_design_v01.json, comparison_with_formal).

Per family, primary loss: tau at Q and at half saturation; lambda_sib and lambda_far at Q, overall; (sigma_sib - sigma_far) / tau
at Q (the quantity of R1); Ghat / tau at half saturation (R2); lambda_sib at Q, stratum_3 minus stratum_0 (R3); lambda_sib at half
saturation per stratum (the cells of the prediction comparison). For each: the E4 value, the formal value and the difference
E4 minus formal, with 95% intervals of the world bootstrap of the analysis. The two designs have the same master seed and the
same 16 worlds, so that every draw takes the same worlds in both runs; the difference is recomputed in every draw. The inputs
are the verified training sessions of both runs, read and pooled by their own frozen analyses; every pooled value used must
equal the value in the RESULT.json of its run.
Written once: evidence/llm_strength_v01/analysis/COMPARISON_WITH_FORMAL.json.
Usage (project root): python3 scripts/compare_llm_strength_with_formal_v01.py
"""
import json

import analyze_llm_module_formal_v01 as A0
import analyze_llm_module_strength_v01 as A4

R, MA = A4.R, A4.MA
ROOT = R.ROOT
OUT = A4.OUT_ROOT / 'COMPARISON_WITH_FORMAL.json'
GROUPS = (('Q', 'overall'), ('Q', 'stratum_0'), ('Q', 'stratum_3'), ('half_pooled', 'overall')) + tuple(('half_pooled', f'stratum_{k}') for k in range(4))
QUANTITIES = (('tau_Q', 'Q', 'overall', 'tau'), ('tau_half_pooled', 'half_pooled', 'overall', 'tau'), ('lambda_sib_Q', 'Q', 'overall', 'lambda_sib'),
              ('lambda_far_Q', 'Q', 'overall', 'lambda_far'), ('R1_sib_minus_far_over_tau_Q', 'Q', 'overall', 'sib_minus_far_over_tau'),
              ('R2_recovery_G_half_pooled', 'half_pooled', 'overall', 'recovery_G')) + tuple(
              (f'lambda_sib_half_pooled_stratum_{k}', 'half_pooled', f'stratum_{k}', 'lambda_sib') for k in range(4))
R3 = 'R3_lambda_sib_Q_stratum_3_minus_stratum_0'
require = R.require


def pooled(A, family, world_keys, masks, losses, master_seed):
    """{(group, scope): (summaries, draws)} of the primary loss, by the frozen pooling functions of analysis module A."""
    index = A.bootstrap_index(master_seed, len(world_keys))
    rows = [r for i, world in enumerate(world_keys) for r in A.world_records(family, world, i, masks[world], losses[world])]
    by_key = {(r['world'], r['metric'], r['policy'], r['scope']): r for r in rows}
    out = {}
    with A.main_analysis(world_keys) as ma:
        for group, scope in GROUPS:
            res, _, draws = ma.pooled_group(by_key, group, scope, A.PRIMARY, {A.SET: index})
            out[(group, scope)] = (res[A.SET]['quantities'], draws[A.SET])
    return out


def check_against_result(p, result):
    """Every pooled value used equals the value of the RESULT.json of its run (point, interval, dropped draws)."""
    saved = result['pooled'][A4.PRIMARY]
    for (group, scope), (summaries, _) in p.items():
        for q, v in summaries.items():
            require(v == saved[group][scope]['quantities'][q], f'A pooled value differs from the result of its run: {group} {scope} {q}')


def values(p):
    """{name: (summary, draws)}; R3 is lambda_sib at Q of stratum_3 minus stratum_0, recomputed in every draw."""
    out = {name: (p[(g, s)][0][q], p[(g, s)][1][q]) for name, g, s, q in QUANTITIES}
    (top, dt), (bottom, db) = ((p[('Q', s)][0]['lambda_sib'], p[('Q', s)][1]['lambda_sib']) for s in ('stratum_3', 'stratum_0'))
    draws = dt - db
    out[R3] = (MA.summarize_draws(None if top['point'] is None or bottom['point'] is None else top['point'] - bottom['point'], draws), draws)
    return out


def compare(e4, formal):
    """The E4 value, the formal value and the difference E4 minus formal (per draw) of every quantity."""
    out = {}
    for name in e4:
        (se, de), (sf, df) = e4[name], formal[name]
        point = None if se['point'] is None or sf['point'] is None else se['point'] - sf['point']
        out[name] = dict(e4=se, formal=sf, difference=MA.summarize_draws(point, de - df))
    return out


def compare_family(family, inputs_e4, inputs_formal, master_seed, results=None):
    """inputs_*: (world_keys, masks, losses); the worlds must be the same and in the same order. results: (E4 RESULT, formal RESULT) or None."""
    require(list(inputs_e4[0]) == list(inputs_formal[0]), 'The two runs do not have the same worlds in the same order')
    p4, p0 = pooled(A4, family, *inputs_e4[:3], master_seed), pooled(A0, family, *inputs_formal[:3], master_seed)
    if results is not None:
        check_against_result(p4, results[0])
        check_against_result(p0, results[1])
    return compare(values(p4), values(p0))


def main(argv=None):
    require(not R.TEST_MODE, 'No test mode')
    require(not OUT.exists(), 'The comparison with the formal run exists')
    fr4, fr0 = json.loads(A4.FREEZE_RECORD.read_text()), json.loads(A0.FREEZE_RECORD.read_text())
    require(fr4['design']['sha256'] == A4.X.DESIGN_SHA and fr4['with_formal_sha256'] == R.file_sha(__file__) and fr4['analysis_sha256'] == R.file_sha(A4.__file__),
            'Design, analysis or this script differ from the freeze record of E4')
    require(fr0['design']['sha256'] == A0.X.DESIGN_SHA and fr0['analysis_sha256'] == R.file_sha(A0.__file__), 'The formal design or analysis differs from its freeze record')
    d4, d0 = A4.X.design(), A0.X.design()
    require(d4['master_seed'] == d0['master_seed'] and d4['worlds'] == d0['worlds'] and list(d4['families']) == list(d0['families']), 'The designs differ in master seed, worlds or families')
    man0 = A0.X.open_worlds(d0)
    man4 = A4.X.open_worlds(d4)
    require(man4 == man0, 'The two runs read different worlds')
    families = {}
    for f in d4['families']:
        paths = [A.OUT_ROOT / 'train' / f / 'RESULT.json' for A in (A4, A0)]
        require(all(p.is_file() for p in paths), 'A training result is missing: ' + f)
        results = [json.loads(p.read_text()) for p in paths]
        require(all(r['kind'] == 'train' and r['design_sha256'] == R.file_sha(A.X.DESIGN) for r, A in zip(results, (A4, A0))), 'A result is not a training result of its design')
        inputs = [(man4['world_keys'],) + A.family_inputs(f, 'train', d, man4)[:2] for A, d in ((A4, d4), (A0, d0))]
        families[f] = dict(learning_rate=d4['families'][f]['learning_rate'], learning_rate_formal=d0['families'][f]['learning_rate'],
                           result_sha256=R.file_sha(paths[0]), formal_result_sha256=R.file_sha(paths[1]),
                           quantities=compare_family(f, inputs[0], inputs[1], d4['master_seed'], results))
    rec = dict(result_id='llm_strength_comparison_with_formal_v01', role='descriptive: decides nothing', created_utc=R.now(), primary_loss=A4.PRIMARY,
               design_sha256=R.file_sha(A4.X.DESIGN), formal_design_sha256=R.file_sha(A0.X.DESIGN), script_sha256=R.file_sha(__file__),
               bootstrap=dict(draws=A4.DRAWS, key=[int(d4['master_seed']), A4.BOOT_KEY], unit='world', paired='every draw takes the same worlds in both runs'),
               families=families)
    R.write_json(OUT, rec)
    print(json.dumps({f: {k: v['difference'] for k, v in x['quantities'].items()} for f, x in families.items()}, indent=1)[:4000])


if __name__ == '__main__':
    main()
