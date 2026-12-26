"""Verify correction delivery, independent CSV reductions, and structural fixtures."""
import csv
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'evidence/SPILLOVER_CORRECTION_VERIFICATION_v01.json'


def load(relative):
    return json.loads((ROOT / relative).read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_map(mapping):
    for relative, expected in mapping.items():
        assert sha(ROOT / relative) == expected, relative


def local_and_global_fixtures(masks):
    masks = np.array(masks, dtype=np.float64)
    z = np.tile([1., 0.], 32)
    constants = np.linspace(1., 2., 64)
    twin = np.arange(64) ^ 1
    cases = []
    for global_strength in (0., .4):
        def losses(a):
            return constants - .3*a - .2*a[twin] - .1*a*a[twin] + global_strength*a.mean()
        a, b, c = losses(z), losses(1-z), losses(np.zeros(64))
        own = float(np.mean(z*a+(1-z)*b))
        pre_only = float(np.mean((2*z-1)*(a-b)))
        local00 = np.zeros(64)
        for i in range(64):
            candidates = [m for m in masks if m[i] == m[twin[i]] == 0]
            assert len(candidates) == 1
            local00[i] = losses(candidates[0])[i]
        corrected = own-float(local00.mean())
        reference = own-float(c.mean())
        assert np.isclose(corrected, -.3)
        assert np.isclose(corrected-reference, -global_strength/2)
        if global_strength == 0:
            assert abs(corrected-reference) < 1e-12
            assert abs(pre_only-reference) > .1
        else:
            assert abs(corrected-reference) > .19
        cases.append(dict(global_strength=global_strength, pre_only=pre_only,
                          local00_corrected=corrected, reference=reference,
                          correction_bias=corrected-reference,
                          within_half_saturation_same_state_variation=0.0))
    return cases


def main():
    assert not OUTPUT.exists(), 'Never overwrite a final verification receipt.'
    baseline = load('evidence/SPILLOVER_CORRECTION_BASELINE_v01.json')
    check_map(baseline['sha256'])
    assert len(baseline['sha256']) == 3492
    result = load('evidence/SPILLOVER_CORRECTION_RESULT_v01.json')
    obs = load('evidence/SPILLOVER_CORRECTION_OBSERVABLE_v01.json')
    design = load('evidence/SPILLOVER_CORRECTION_DESIGN_CHECK_v01.json')
    seal = load('evidence/SPILLOVER_CORRECTION_OBSERVABLE_SEAL_v01.json')
    assert sha(ROOT / 'evidence/SPILLOVER_CORRECTION_OBSERVABLE_v01.json') == seal['sha256']
    assert datetime.fromisoformat(result['created_utc']) >= datetime.fromisoformat(seal['created_utc'])
    for item, script in [(result, 'diagnose_spillover_correction_v01.py'),
                         (obs, 'diagnose_spillover_correction_v01.py'),
                         (design, 'check_spillover_correction_design_v01.py')]:
        check_map(item['input_sha256'])
        assert item['script_sha256'] == sha(ROOT / 'scripts' / script)
    assert len(obs['input_sha256']) == 82
    assert sum(p.endswith('/predictions.npz') for p in obs['input_sha256']) == 32
    assert all('/evaluation/C/' not in p and '/evaluation/F/' not in p
               and '/evaluation/E_random/' not in p and not p.endswith('/result.json') for p in obs['input_sha256'])
    assert result['parameter_fitting'] is result['model_execution'] is result['statistical_confirmation_claimed'] is False
    assert result['checks']['numeric_comparisons'] == 2560
    with (ROOT/'evidence/SPILLOVER_CORRECTION_WORLDS_v01.csv').open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(result['rows']) == len(obs['rows']) == 320
    assert len(result['grid']) == 40
    numeric = []
    for summary in result['grid']:
        group = [r for r in rows if (r['group'],r['metric'],int(r['G']),r['T']) ==
                 (summary['group'],summary['metric'],summary['G'],summary['T'])]
        assert {r['base_world'] for r in group} == {f'base_{i:02}' for i in range(1,9)}
        old = [float(r['original_bias']) for r in group]
        new = [float(r['pre_only_bias']) for r in group]
        old_rms = math.sqrt(math.fsum(v*v for v in old)/8)
        new_rms = math.sqrt(math.fsum(v*v for v in new)/8)
        checks = {'original_rmse':old_rms, 'pre_only_rmse':new_rms,
                  'rmse_change_percent':100*(new_rms/old_rms-1),
                  'original_mean_absolute_error':math.fsum(map(abs,old))/8,
                  'pre_only_mean_absolute_error':math.fsum(map(abs,new))/8,
                  'original_mean_bias':math.fsum(old)/8,
                  'pre_only_mean_bias':math.fsum(new)/8}
        for key,value in checks.items():
            error=abs(value-summary[key]); numeric.append(error)
            assert error < 2e-12
        assert summary['pre_only_better_worlds'] == sum(b*b < a*a for a,b in zip(old,new))
        assert summary['pre_only_worse_worlds'] == sum(b*b > a*a for a,b in zip(old,new))
    for row in result['rows']:
        mate = next(r for r in result['rows'] if all(r[k] == row[k] for k in ('base_world','G','group','metric')) and r['T'] != row['T'])
        assert row['pre_only_audit'] == mate['pre_only_audit'] and row['reference'] == mate['reference']
    additional_fixtures = local_and_global_fixtures(design['illustrative_four_state_masks'])
    proposal = load('protocol/spillover_correction_next_experiment_v01.json')
    assert proposal['trained_models'] == 4*2*9 == 72
    assert proposal['total_scientific_updates'] == 72*96 == 6912
    assert proposal['new_worlds_generated'] is proposal['new_model_execution'] is proposal['drive_uploaded'] is False
    reports = ['evidence/SPILLOVER_CORRECTION_FEASIBILITY_v01.md',
               'evidence/SPILLOVER_CORRECTION_IDENTIFIABILITY_v01.md',
               'evidence/SPILLOVER_CORRECTION_RELATED_WORK_v01.md',
               'protocol/SPILLOVER_CORRECTION_NEXT_EXPERIMENT_v01.md']
    local_links = 0
    for relative in reports:
        path=ROOT/relative
        for link in re.findall(r'\]\(([^)]+)\)',path.read_text()):
            if not link.startswith(('https:', 'http:')):
                target=(path.parent/link).resolve()
                assert target == OUTPUT or target.is_file(), str(target)
                local_links += 1
    artifacts = {ROOT/p for p in ['README.md','evidence/STATUS.json','evidence/RUN_LOG.md',*reports]}
    for pattern in ('evidence/SPILLOVER_CORRECTION*_v01.*','protocol/*spillover_correction*_v01.json',
                    'scripts/*spillover_correction*_v01.py'):
        artifacts.update(p for p in ROOT.glob(pattern) if p.is_file())
    hashes={str(p.relative_to(ROOT)):sha(p) for p in sorted(artifacts)}
    receipt=dict(status='passed_correction_feasibility_and_next_design_delivery',
                 verified_utc=datetime.now(timezone.utc).isoformat(), prior_frozen_files_preserved=3492,
                 observable_input_files=82, observable_prediction_arrays=32,
                 observable_stage_C_or_F_access=False, outcome_stage_reference_access=True,
                 original_numeric_checks=result['checks'], independent_grid_numeric_checks=len(numeric),
                 independent_grid_maximum_absolute_difference=max(numeric),
                 first_six_math_fixtures=design['fixtures']['passed'],
                 additional_local_and_global_fixtures=additional_fixtures,
                 source_baseline=result['interpretation'],
                 world_rows=320, grid_rows=40, independent_base_worlds=8,
                 post_hoc_development=True, independent_scientific_validation=False,
                 new_model_execution=False, new_worlds_generated=False, drive_uploaded=False,
                 next_design_status=proposal['status'], local_report_links_verified=local_links,
                 artifact_sha256=hashes)
    with OUTPUT.open('x') as handle:
        json.dump(receipt,handle,indent=2,ensure_ascii=False);handle.write('\n')
    check_map(load(str(OUTPUT.relative_to(ROOT)))['artifact_sha256'])
    print(json.dumps({k:receipt[k] for k in ['status','prior_frozen_files_preserved','independent_grid_numeric_checks',
                                          'independent_grid_maximum_absolute_difference','local_report_links_verified']}))
    print(json.dumps({'additional_structural_fixtures':additional_fixtures}))


if __name__=='__main__':
    main()
