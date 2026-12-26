# Public copy (2026-12-23); the original, SHA-256 dc5f6378ebe6a04e5fedacd893fad39ee5d4b0d9fd498a5f2dded84743535e75, is not part of this release.
# The labels of the two branches of the plan are replaced by numbers, in the text and in the two labels that the script writes; nothing else is changed.
"""Reading of gate G2 of the project plan from the frozen analyses of the two station domains. Computes no estimate.

Written on 2026-11-21, after the station results existed. It applies wording that was fixed before the station data:
  - the reading rules of the replication (replication_criteria of protocol/tpami_domain_analysis_plan_v01.json; registered
    as the first addendum, https://osf.io/dyg8e, 2026-11-09): near_spillover, cluster_check and audit_bias;
  - gate G2 of the project plan (protocol/NMI_UPGRADE_PLAN_v01.md, section 3; thresholds 0.6 and 0.8 fixed on 2026-11-10;
    the SHA-256 of that document is pinned by protocol/gradpred_wiki_freeze_record_v01.json of 2026-11-10, and the
    document must still equal that pin). The rules of the second attempt (protocol/station_second_attempt_v01.json,
    g2_and_reporting) leave the criteria and thresholds unchanged and read G2 when both station domains are decided and
    the analyses of the admitted ones are complete.
Every number is read from the RESULT.json of a family and domain as the frozen analysis wrote it
(scripts/analyze_tpami_domain_v01.py); nothing is recomputed and no threshold is defined here.

Read per family and domain (overall scope, scaled MAE, batch set all):
  near spillover   pooled.scaled_mae.Q.overall.all.quantities.sib_minus_far_over_tau: replicated when the point is positive
                   and the world-bootstrap 95% interval lies above 0; L, S and T under the same rule as supporting items
  cluster check    spatial_bootstrap.quantities.Q.sib_minus_far_over_tau: when the world interval lies above 0 and the
                   world x cluster interval includes 0, the statement adds 'under world resampling only'
  audit bias       pooled.scaled_mae.half_pooled.overall.all.quantities.recovery_G: replicated when the world-bootstrap
                   interval lies below 1
  recovery point   the point of that recovery fraction (gate G2, criterion b)
The far-spillover item of the reading rules is not part of G2 and is not read here.

Gate G2 (plan, section 3), in the words of the plan, its two branches numbered:
  branch 1          (a) near spillover replicated, by the registered reading rule, in at least 3 families in both station
                    domains, and (b) in at least one station domain at least 2 families with a recovery point <= 0.6
  branch 2          in both station domains at least 3 families with a recovery point >= 0.8, or (a) holds in neither domain
  otherwise         decided on the data
Usage (project root): python3 scripts/read_station_g2_v01.py     writes evidence/tpami_domain_v01/G2_READING_v01.json once
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
PLAN = 'protocol/tpami_domain_analysis_plan_v01.json'
RUN_RECORD = 'protocol/tpami_domain_runs_freeze_record_v01.json'
PROJECT_PLAN = 'protocol/NMI_UPGRADE_PLAN_v01.md'
PROJECT_PLAN_PIN = 'protocol/gradpred_wiki_freeze_record_v01.json'
RULES = 'protocol/station_second_attempt_v01.json'
OUT = 'evidence/tpami_domain_v01/G2_READING_v01.json'
DOMAINS = ('usgs', 'ghcn')
FAMILIES = ('chronos2', 'timesfm25', 'moirai2', 'tirex')
STATUS = 'passed_tpami_domain_descriptive_analysis'
SUPPORTING = ('L', 'S', 'T')
LOW, HIGH, MIN_FAMILIES_A, MIN_FAMILIES_B, MIN_FAMILIES_HIGH = 0.6, 0.8, 3, 2, 3     # the numbers of the plan, section 3


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(ok, msg):
    if not ok:
        raise SystemExit('STOP: ' + msg)


def above_zero(q):
    return q['point'] is not None and q['point'] > 0 and q['interval'][0] > 0


def read_family(domain, family, plan_sha, analysis_sha):
    path = ROOT / 'evidence/tpami_domain_v01' / domain / family / 'RESULT.json'
    r = json.loads(path.read_text())
    require(r['status'] == STATUS and r['domain'] == domain and r['family'] == family and not r.get('test_mode'), f'Not a formal result: {domain} {family}')
    require(r['plan_sha256'] == plan_sha and r['analysis_script_sha256'] == analysis_sha, f'Result of another plan or script: {domain} {family}')
    pooled = r['pooled']['scaled_mae']
    near = pooled['Q']['overall']['all']['quantities']['sib_minus_far_over_tau']
    cluster = r['spatial_bootstrap']['quantities']['Q']['sib_minus_far_over_tau']
    require(r['spatial_bootstrap']['metric'] == 'scaled_mae' and r['spatial_bootstrap']['scope'] == 'overall', 'Spatial bootstrap of another metric or scope')
    rec = pooled['half_pooled']['overall']['all']['quantities']['recovery_G']
    replicated = above_zero(near)
    cluster_includes_zero = not (cluster['interval'][0] > 0 or cluster['interval'][1] < 0)
    return dict(result=dict(path=path.relative_to(ROOT).as_posix(), sha256=sha(path)),
                near_spillover=dict(quantity='pooled.scaled_mae.Q.overall.all.quantities.sib_minus_far_over_tau', point=near['point'], world_interval=near['interval'],
                                    world_cluster_interval=cluster['interval'], replicated=replicated,
                                    under_world_resampling_only=bool(replicated and cluster_includes_zero),
                                    supporting={g: dict(point=pooled[g]['overall']['all']['quantities']['sib_minus_far_over_tau']['point'],
                                                        world_interval=pooled[g]['overall']['all']['quantities']['sib_minus_far_over_tau']['interval'],
                                                        meets_the_rule=above_zero(pooled[g]['overall']['all']['quantities']['sib_minus_far_over_tau'])) for g in SUPPORTING}),
                audit_bias=dict(quantity='pooled.scaled_mae.half_pooled.overall.all.quantities.recovery_G', point=rec['point'], world_interval=rec['interval'],
                                replicated=rec['interval'][1] < 1),
                recovery_point=rec['point'])


def statement(k):
    return 'replicated in all four families' if k == 4 else 'not replicated' if k == 0 else f'replicated in {k} of four families'


def main():
    out = ROOT / OUT
    require(not out.exists(), 'The reading of G2 exists: ' + OUT)
    import station_domains_v02 as AM
    for d in DOMAINS:
        require((ROOT / AM.admission_record(d)).is_file(), f'{d} is not admitted: G2 cannot be evaluated in full')
    pin = json.loads((ROOT / PROJECT_PLAN_PIN).read_text())
    require(pin['files'][PROJECT_PLAN] == sha(ROOT / PROJECT_PLAN), 'The project plan differs from its pin of 2026-11-10')
    run = json.loads((ROOT / RUN_RECORD).read_text())
    require(run['plan_sha256'] == sha(ROOT / PLAN), 'The analysis plan differs from the frozen one')
    criteria = json.loads((ROOT / PLAN).read_text())['replication_criteria']
    domains = {}
    for d in DOMAINS:
        fams = {f: read_family(d, f, run['plan_sha256'], run['analysis_script_sha256']) for f in FAMILIES}
        k = sum(v['near_spillover']['replicated'] for v in fams.values())
        only_world = sorted(f for f, v in fams.items() if v['near_spillover']['under_world_resampling_only'])
        domains[d] = dict(families=fams, near_spillover_families=k,
                          near_spillover_statement=statement(k) + (' (under world resampling only: ' + ', '.join(only_world) + ')' if only_world else ''),
                          audit_bias_families=sum(v['audit_bias']['replicated'] for v in fams.values()),
                          recovery_points={f: v['recovery_point'] for f, v in fams.items()},
                          families_with_recovery_at_most_0_6=sorted(f for f, v in fams.items() if v['recovery_point'] <= LOW),
                          families_with_recovery_at_least_0_8=sorted(f for f, v in fams.items() if v['recovery_point'] >= HIGH))
    a_by_domain = {d: domains[d]['near_spillover_families'] >= MIN_FAMILIES_A for d in DOMAINS}
    a = all(a_by_domain.values())
    b_by_domain = {d: len(domains[d]['families_with_recovery_at_most_0_6']) >= MIN_FAMILIES_B for d in DOMAINS}
    b = any(b_by_domain.values())
    high = all(len(domains[d]['families_with_recovery_at_least_0_8']) >= MIN_FAMILIES_HIGH for d in DOMAINS)
    a_in_neither = not any(a_by_domain.values())
    branch = 'branch 1' if a and b else 'branch 2' if high or a_in_neither else 'decided on the data'
    result = dict(reading='gate G2 of the project plan, read from the frozen analyses of the two station domains', created_utc=datetime.now(timezone.utc).isoformat(),
                  written_after_the_results=True,
                  sources=dict(reading_rules=dict(path=PLAN, sha256=sha(ROOT / PLAN), block='replication_criteria', registered='https://osf.io/dyg8e',
                                                  near_spillover=criteria['near_spillover'], cluster_check=criteria['cluster_check'], audit_bias=criteria['audit_bias']),
                               project_plan=dict(path=PROJECT_PLAN, sha256=sha(ROOT / PROJECT_PLAN), pinned_by=PROJECT_PLAN_PIN, pinned_utc=pin['created_utc'], section='3, gate G2'),
                               second_attempt_rules=dict(path=RULES, sha256=sha(ROOT / RULES)),
                               script=dict(path='scripts/read_station_g2_v01.py', sha256=sha(Path(__file__)))),
                  domains=domains,
                  g2=dict(criterion_a=dict(text='near spillover replicated by the registered reading rule in at least 3 families in both station domains', by_domain=a_by_domain, met=a),
                          criterion_b=dict(text='in at least one station domain at least 2 families with a half-saturation group-comparison recovery point <= 0.6', by_domain=b_by_domain, met=b),
                          branch_2_condition=dict(text='in both station domains at least 3 families with a recovery point >= 0.8, or criterion (a) holds in neither domain',
                                               recovery_at_least_0_8_in_both=high, a_in_neither_domain=a_in_neither, met=bool(high or a_in_neither)),
                          branch_of_the_plan=branch),
                  not_read_here='the far-spillover item of the reading rules; the before/after and difference-in-differences recovery fractions', p_values=None)
    out.write_text(json.dumps(result, indent=1) + '\n')
    print(json.dumps(dict(branch_of_the_plan=branch, criterion_a=a, criterion_b=b,
                          **{d: dict(near_spillover=domains[d]['near_spillover_statement'], recovery_points={f: round(v, 4) for f, v in domains[d]['recovery_points'].items()}) for d in DOMAINS}), indent=1))


if __name__ == '__main__':
    main()
