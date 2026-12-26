"""Collects the values of the station domains (USGS daily discharge, GHCN-Daily TMAX) that the manuscript reports
(internal helper; reads results, changes none).

Every number comes from an output of a frozen analysis: the family analyses of the two domains, the comparison with the
predictions registered before training, the cross-family files, the auditor-method evaluation, and, for context, the
Wikipedia main grid and the language-model module. The reading rules are applied with the registered wording
(replication_criteria of protocol/tpami_domain_analysis_plan_v01.json) and checked against
evidence/tpami_domain_v01/G2_READING_v01.json where that file reads the same item. Written after the results were known.

Usage: python3 paper/build_station_values_v01.py [--overwrite]
Output: paper/STATION_VALUES_v01.json
"""
from pathlib import Path
import hashlib, json, statistics, sys

P = Path(__file__).resolve().parent
ROOT = P.parent
OUT = P / 'STATION_VALUES_v01.json'
FAMILIES = ('chronos2', 'timesfm25', 'moirai2', 'tirex')
LLMS = ('qwen3_17b', 'eurollm_17b', 'granite4_1b')
DOMAINS = ('usgs', 'ghcn')
POLICIES = ('Q', 'L', 'S', 'T')
INPUTS = {}


def load(rel):
    path = ROOT / rel
    data = path.read_bytes()
    INPUTS[rel] = hashlib.sha256(data).hexdigest()
    return json.loads(data)


def q(node):
    """Point estimate and 95% interval of a pooled quantity."""
    assert node.get('draws_dropped', 0) in (0, None) or node['draws_dropped'] >= 0
    return {'point': node['point'], 'lo': node['interval'][0], 'hi': node['interval'][1], 'draws_dropped': node.get('draws_dropped', 0)}


def excludes_zero(v):
    return v['lo'] > 0 or v['hi'] < 0


def world_facts(domain, result):
    keys = result['batch_sets']['all']
    units, dist, sims, stations = 0, [], [], set()
    for key in keys:
        meta = load(f'data/domains_v02/{domain}/worlds/{key}/world_metadata.json')
        assert len(meta['units']) == 64
        units += 64
        for u in meta['units']:
            stations.add(u['station'])
            if u['unit_id'] % 2 == 0:
                dist.append(u['distance_km'])
                sims.append(u['similarity'])
    assert len(stations) == units and len(dist) == units // 2
    qs = statistics.quantiles(dist, n=4, method='inclusive')
    out = {'worlds': len(keys), 'world_keys': keys, 'units': units, 'pairs': len(dist),
           'distance_km': {'min': min(dist), 'q1': qs[0], 'median': qs[1], 'q3': qs[2], 'max': max(dist)},
           'similarity': {'min': min(sims), 'median': statistics.median(sims), 'max': max(sims)}}
    if domain == 'ghcn':
        out['country_codes'] = len({s[:2] for s in stations})
    return out


def family_values(domain, fam):
    r = load(f'evidence/tpami_domain_v01/{domain}/{fam}/RESULT.json')
    assert r['status'] == 'passed_tpami_domain_descriptive_analysis' and r['test_mode'] is False
    assert r['record_count'] == r['defined_record_count']
    pooled = r['pooled']['scaled_mae']
    half = pooled['half_pooled']['overall']['all']
    assert half['records_excluded_nonfinite'] == []
    hq = half['quantities']
    out = {'worlds': r['worlds']['W'], 'records': r['record_count'], 'learning_rate': r['learning_rate'],
           'half': {k: q(hq[k]) for k in ('tau', 'I', 'sigma_X', 'lambda_X', 'lambda_sib', 'recovery_G', 'recovery_T_near', 'recovery_T_far',
                                         'recovery_Theta_near', 'recovery_Theta_far', 'lambda_T_near', 'lambda_T_far')},
           'strata': [q(pooled['half_pooled'][f'stratum_{s}']['all']['quantities']['lambda_sib']) for s in range(4)],
           'policies': {}, 'tau_ratio_wikipedia': q(r['cross_domain']['tau_ratio']['half_pooled']['wikipedia_all16']),
           'saturation': {g: r['saturation'][g] for g in POLICIES}}
    for g in POLICIES:
        pq = pooled[g]['overall']['all']['quantities']
        sb = r['spatial_bootstrap']['quantities'][g]
        out['policies'][g] = {'lambda_sib': q(pq['lambda_sib']), 'lambda_far': q(pq['lambda_far']), 'contrast': q(pq['sib_minus_far_over_tau']),
                              'contrast_cluster': q(sb['sib_minus_far_over_tau']), 'recovery_G': q(pq['recovery_G']), 'tau': q(pq['tau'])}
        assert abs(sb['sib_minus_far_over_tau']['point'] - pq['sib_minus_far_over_tau']['point']) < 1e-12
    out['clusters'] = {'rule': r['spatial_bootstrap']['clusters']['rule'], 'K': r['spatial_bootstrap']['clusters']['K']}
    # registered readings (unit: overall scope, scaled MAE, batch set all, world-bootstrap interval; cluster interval beside it)
    c, cc = out['policies']['Q']['contrast'], out['policies']['Q']['contrast_cluster']
    near = c['point'] > 0 and c['lo'] > 0
    far = out['policies']['Q']['lambda_far']
    out['readings'] = {
        'near_spillover': near, 'world_resampling_only': bool(near and not cc['lo'] > 0),
        'supporting': {g: bool(out['policies'][g]['contrast']['point'] > 0 and out['policies'][g]['contrast']['lo'] > 0) for g in ('L', 'S', 'T')},
        'far_spillover': {g: ('consistent with Wikipedia (interval includes 0)' if not excludes_zero(out['policies'][g]['lambda_far'])
                              else ('positive' if out['policies'][g]['lambda_far']['lo'] > 0 else 'negative')) for g in POLICIES},
        'audit_bias': bool(out['half']['recovery_G']['hi'] < 1)}
    assert far == out['policies']['Q']['lambda_far']
    # control bridge (descriptive: mean over the bridge worlds, no interval)
    cb = r['control_bridge']['scaled_mae']
    out['bridge'] = {'worlds': cb['Z_vs_Z_sd']['n_worlds']}
    for g, name in (('Z', 'Z_vs_Z_sd'), ('Q', 'Q_vs_Q_sd')):
        m = cb[name]['mean_over_worlds']
        assert cb[name]['n_worlds'] == out['bridge']['worlds']
        row = {k: {'same_date': m[k]['same_date'], 'previous_year': m[k]['previous_year']} for k in m}
        for kind in ('same_date', 'previous_year'):
            row.setdefault('lambda_sib', {})[kind] = m['sigma_sib'][kind] / m['tau'][kind]
            row.setdefault('DE_over_tau', {})[kind] = m['DE'][kind] / m['tau'][kind]
            if 'sigma_far' in m:
                row.setdefault('lambda_far', {})[kind] = m['sigma_far'][kind] / m['tau'][kind]
        out['bridge'][g] = row
    # sensitivity metrics
    out['sensitivity'] = {}
    for metric in ('mae', 'scaled_mae_lag1', 'scaled_mae_flag_masked'):
        mq = r['pooled'][metric]
        out['sensitivity'][metric] = {'contrast_Q': q(mq['Q']['overall']['all']['quantities']['sib_minus_far_over_tau']),
                                      'recovery_G_half': q(mq['half_pooled']['overall']['all']['quantities']['recovery_G']),
                                      'lambda_sib_half': q(mq['half_pooled']['overall']['all']['quantities']['lambda_sib'])}
    # distance of far units to the nearest exposed non-sibling unit (Q)
    dc = r['bins']['scaled_mae']['Q']['all']['distance_covariate']['bins']
    out['distance_Q'] = {k: {'n_far': v['n_far'], 'ratio': (q(v['sigma_far_over_pooled_tau']) if v['sigma_far_over_pooled_tau'] and v['sigma_far_over_pooled_tau'].get('point') is not None else None)}
                         for k, v in dc.items()}
    sm = r['diagnostics']['strata_by_measure']['all']
    out['_strata'] = {'bounds': r['stratum_upper_bounds'],
                      'stratification_mean': [sm[f'stratum_{s}']['stratification_similarity']['mean'] for s in range(4)],
                      'common_measure_mean': [sm[f'stratum_{s}']['first_difference_measure']['mean'] for s in range(4)],
                      'bin_counts': [sm[f'stratum_{s}']['bin_counts'] for s in range(4)]}
    eng = r['engineering']
    out['engineering'] = {k: {'jobs': v['jobs'], 'passed': v['passed'], 'nonfinite': len(v['nonfinite']), 'gpus': v['gpus'],
                              'repeats': len(v['repeats']), 'repeats_bitwise_identical': all(x['bitwise_identical_predictions'] for x in v['repeats']),
                              'first_job_started_utc': v['first_job_started_utc'], 'last_job_finished_utc': v['last_job_finished_utc']} for k, v in eng.items()}
    out['freeze_before_first_job'] = r['freeze_before_first_job']
    return out, r


def comparison(domain):
    c = load(f'evidence/gradpred_domain_v01/{domain}/COMPARISON.json')
    assert c['status'] == 'comparison_complete' and c['p_values'] is None
    s = c['statement']
    out = {'statement': s['statement'], 'cells': s['cells_used'], 'rho': s['rho'], 'informative_cells': s['informative_cells'],
           'within_factor_2': s['within_factor_2'], 'S': s['ranking_stability']['S'], 'mae': s['mean_absolute_error'],
           'references': {k: {'rho': v['rho'], 'within_factor_2': v['within_factor_2'], 'mae': v['mean_absolute_error']} for k, v in c['references'].items()},
           'beyond': {k: {'mae_reference': v['mae_reference'], 'difference': v['difference'], 'lo': v['interval'][0], 'hi': v['interval'][1], 'claim': v['claim']}
                      for k, v in c['beyond_references']['differences'].items()},
           'paired_rho': {'median': c['descriptive']['paired_rho']['median'], 'lo': c['descriptive']['paired_rho']['interval'][0], 'hi': c['descriptive']['paired_rho']['interval'][1]},
           'family_assignments': {k: c['descriptive']['family_assignments'][k] for k in ('assignments', 'rank_of_true_assignment', 'smallest', 'median', 'largest')},
           'cells_table': [{'family': x['family'], 'stratum': x['stratum'], 'measured': x['measured'], 'lo': x['interval'][0], 'hi': x['interval'][1], 'predicted': x['predicted']} for x in c['cells']],
           'deposited_equal_recomputed': all(x['equal'] for x in c['deposited_and_recomputed']),
           'order': {k: c['order'][k] for k in ('archive_manifest_created_utc', 'first_training_job_started_utc', 'first_training_session_started_utc')},
           'secondary': {}}
    for k in c['beyond_references']:
        if k != 'differences':
            out.setdefault('beyond_statements', {})[k] = c['beyond_references'][k]
    ratios = [x['predicted'] / x['measured'] for x in out['cells_table'] if x['lo'] > 0 or x['hi'] < 0]
    assert len(ratios) == out['informative_cells']
    out['ratio_range_informative'] = [min(ratios), max(ratios)]
    out['max_abs_difference'] = max(abs(x['predicted'] - x['measured']) for x in out['cells_table'])
    for fam, sec in c['secondary'].items():
        out['secondary'][fam] = {k: {'measured': q(v['measured']), 'predicted': q(v['predicted']), 'difference': q(v['predicted_minus_measured'])} for k, v in sec.items()
                                 if isinstance(v, dict) and 'measured' in v and 'predicted' in v and 'predicted_minus_measured' in v}
    reg = load(f'protocol/gradpred_osf_registration_{domain}_v01.json')
    out['registration'] = {'url': reg['url'], 'registered_utc': reg['registered_utc']}
    assert reg['registered_utc'] < out['order']['first_training_session_started_utc']
    return out


def cross_family(domain):
    c = load(f'evidence/tpami_domain_v01/{domain}/CROSS_FAMILY_v01.json')
    out = {}
    for pair, v in c['paired_differences'].items():
        d = v['scaled_mae']['half_pooled']
        out[pair] = {k: q(d[k]) for k in ('lambda_sib', 'recovery_G') if k in d}
    return out


def auditor():
    r = load('evidence/auditor_methods_v03/RESULT.json')
    assert r['status'] == 'auditor_methods_evaluation' and r['test_mode'] is False
    out = {'created_utc': r['created_utc'], 'protocol_frozen_utc': r['freeze_record']['created_utc'], 'constants': {k: r['constants'][k] for k in ('control_r', 'min_controls', 'c_refuse', 'd_refuse')}}
    for d in DOMAINS:
        x = r['readings'][d]
        a = {f: {'point': v['point'], 'lo': v['interval']['interval'][0], 'hi': v['interval']['interval'][1]} for f, v in x['A']['recovery'].items()}
        b = {}
        for f in FAMILIES:
            v = r['B']['Q'][d][f]
            b[f] = {'refused': v['refused'], 'worlds_answering': v['worlds_answering'], 'worlds_included': v['worlds_included'], 'reduces_bias': v['reduces_bias'],
                    'error_B': v.get('error_B'), 'error_baseline': v.get('error_baseline'),
                    'difference_interval': (v['abs_error_difference']['interval'] if v.get('abs_error_difference') else None)}
        out[d] = {'A': {'established': x['A']['established'], 'recovery': a},
                  'B': {'statement': x['B']['statement'], 'families': b},
                  'C': {'established': x['C']['established'], 'covered': x['C']['covered'], 'refusing': x['C']['refusing'], 'relative_width': x['C']['relative_width']},
                  'D': {'established': x['D']['established'], 'answering': x['D']['answering'], 'refusing': x['D']['refusing']}}
    return out


def context():
    out = {'wikipedia': {}, 'language': {}}
    for fam in FAMILIES:
        r = load(f'evidence/tpami_main_wiki_v01/{fam}/RESULT.json')
        hq = r['pooled']['scaled_mae']['half_pooled']['overall']['all16']['quantities']
        sm = r['diagnostics']['strata_by_measure']['all16']
        out['wikipedia'][fam] = {'lambda_X': q(hq['lambda_X']), 'recovery_G': q(hq['recovery_G']), 'tau': q(hq['tau']),
                                 'common_measure_mean': [sm[f'stratum_{s}']['first_difference_measure']['mean'] for s in range(4)]}
    for fam in LLMS:
        r = load(f'evidence/llm_module_v01/formal/analysis/train/{fam}/RESULT.json')
        hq = r['pooled']['loss_target']['half_pooled']['overall']['quantities']
        out['language'][fam] = {'lambda_X': q(hq['lambda_X']), 'recovery_G': q(hq['recovery_G'])}
    return out


def main():
    assert '--overwrite' in sys.argv or not OUT.exists(), f'{OUT.name} exists'
    g2 = load('evidence/tpami_domain_v01/G2_READING_v01.json')
    values = {'note': 'values of the station domains for the manuscript; computed from the outputs of the frozen analyses after the results were known',
              'domains': {}, 'context': context(), 'auditor': auditor()}
    for d in DOMAINS:
        fams, first = {}, None
        for fam in FAMILIES:
            fams[fam], r = family_values(d, fam)
            first = first or r
        strata = fams[FAMILIES[0]]['_strata']
        for fam in FAMILIES:
            assert fams[fam].pop('_strata') == strata
        acq = load(('data/domains_v01/usgs' if d == 'usgs' else 'data/domains_v02/ghcn') + '/acquisition/acquisition_report.json')
        adm = load(f'protocol/station_second_attempt_admission_{d}_v01.json')
        dom = {'facts': world_facts(d, first), 'strata': strata, 'families': fams,
               'acquisition': {k: acq[k] for k in ('stations', 'candidate_pairs', 'screened', 'passed', 'shift_days')},
               'admission': {'worlds_constructed': adm['worlds_constructed'], 'worlds_left_out': adm['worlds_left_out'], 'shift_days': adm['shift_days'], 'created_utc': adm['created_utc']},
               'comparison': comparison(d), 'cross_family': cross_family(d)}
        assert dom['facts']['worlds'] == fams['chronos2']['worlds'] == len(adm['world_keys'])
        k = sum(fams[f]['readings']['near_spillover'] for f in FAMILIES)
        only = [f for f in FAMILIES if fams[f]['readings']['world_resampling_only']]
        dom['statements'] = {'near_spillover_families': k, 'world_resampling_only': only,
                             'audit_bias_families': sum(fams[f]['readings']['audit_bias'] for f in FAMILIES),
                             'far_spillover_Q': {f: fams[f]['readings']['far_spillover']['Q'] for f in FAMILIES}}
        # the same items as read in the G2 reading
        gd = g2['domains'][d]
        assert gd['near_spillover_families'] == k and gd['audit_bias_families'] == dom['statements']['audit_bias_families']
        for f in FAMILIES:
            assert abs(gd['recovery_points'][f] - fams[f]['half']['recovery_G']['point']) < 1e-12
            assert abs(gd['families'][f]['near_spillover']['point'] - fams[f]['policies']['Q']['contrast']['point']) < 1e-12
        jobs = sum(v['jobs'] for f in FAMILIES for v in fams[f]['engineering'].values())
        passed = sum(v['passed'] for f in FAMILIES for v in fams[f]['engineering'].values())
        dom['engineering_totals'] = {'sessions': sum(len(fams[f]['engineering']) for f in FAMILIES), 'jobs': jobs, 'passed': passed,
                                     'nonfinite': sum(v['nonfinite'] for f in FAMILIES for v in fams[f]['engineering'].values()),
                                     'repeats': sum(v['repeats'] for f in FAMILIES for v in fams[f]['engineering'].values()),
                                     'repeats_bitwise_identical': all(v['repeats_bitwise_identical'] for f in FAMILIES for v in fams[f]['engineering'].values()),
                                     'gpus': sorted({g for f in FAMILIES for v in fams[f]['engineering'].values() for g in v['gpus']}),
                                     'first_job_started_utc': min(v['first_job_started_utc'] for f in FAMILIES for v in fams[f]['engineering'].values()),
                                     'last_job_finished_utc': max(v['last_job_finished_utc'] for f in FAMILIES for v in fams[f]['engineering'].values())}
        values['domains'][d] = dom
    reg = load('protocol/station_second_attempt_registration_v01.json')
    values['second_attempt_registration'] = {'url': reg['url'], 'registered_utc': reg['registered_utc'], 'effective_utc': reg['effective_utc']}
    values['inputs_sha256'] = dict(sorted(INPUTS.items()))
    OUT.write_text(json.dumps(values, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print('written', OUT.name, hashlib.sha256(OUT.read_bytes()).hexdigest(), '| inputs', len(INPUTS))
    for d in DOMAINS:
        dom = values['domains'][d]
        print(d, dom['facts']['worlds'], 'worlds', dom['facts']['units'], 'units', '| median distance km', round(dom['facts']['distance_km']['median'], 1),
              '| near', dom['statements']['near_spillover_families'], dom['statements']['world_resampling_only'], '| audit bias', dom['statements']['audit_bias_families'],
              '| far Q', dom['statements']['far_spillover_Q'], '| jobs', dom['engineering_totals'])


if __name__ == '__main__':
    main()
