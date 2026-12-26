"""CPU-only preflight of intended controlled batches using pinned Chronos code.

This constructs tensors. It does not instantiate a model or Trainer, call a
forward/backward pass, or claim that any optimizer consumed these examples.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np
import torch
import chronos.chronos2.dataset as dataset_module
from chronos.chronos2.dataset import Chronos2Dataset, DatasetMode

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'protocol/controlled_exposure_config_v0.1.json'
DATA = ROOT / 'data/controlled/development_v01'
OUTPUT = ROOT / 'evidence/CONTROLLED_DATASET_PREFLIGHT.json'
PINNED = {
    'pipeline.py': '9fad1e4fb7251471463a40408a32d25d31b23b7afb88069911f095071b9b0599',
    'dataset.py': '90b34b05af99069972a33aa780019ab2fca7514e907b68921a2d5c9205584e0a',
    'trainer.py': '3868aaefd2477eb0d6a68b2b0c7309ad0f00d1d3b02fb8deb4f8f211afecbd88',
    'model.py': '2aaab2f90cc9bb486d69483cb1f0d11b593643ce54c97f4902958a7776905782',
    'preprocess.py': 'a6da6192bc3e51a24d7adee4398c7436ce56f532fbdcf8dcef4c0c366ee02246',
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def array_hash(a):
    # Matches the manifest hash contract. It includes dtype and shape.
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode() + json.dumps(a.shape).encode() + a.tobytes()).hexdigest()


def tensor_hash(t):
    assert t.device.type == 'cpu' and not t.requires_grad
    return array_hash(t.numpy())


def same(a, b):
    if isinstance(a, torch.Tensor):
        torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)
    else:
        assert a == b


def main():
    config = json.loads(CONFIG.read_text())
    manifest = json.loads((DATA / 'manifest.json').read_text())
    schedule = json.loads((DATA / 'schedule.json').read_text())
    assert sha(CONFIG) == manifest['config_sha256'] and config == manifest['config']
    assert sha(ROOT / 'scripts/prepare_controlled_exposure.py') == manifest['script_sha256']
    for name, expected in manifest['files'].items():
        assert sha(DATA / name) == expected, name
    assert version('chronos-forecasting') == '2.3.2'
    library_dir = Path(dataset_module.__file__).parent
    for name, expected in PINNED.items():
        assert sha(library_dir / name) == expected, name
    c, h, batch_size = config['context_length'], config['prediction_length'], config['batch_size']
    assert (c, h, batch_size) == (128, 16, 8)
    assert config['gradient_accumulation_steps'] == 1
    assert config['training_executed'] is False and manifest['training_executed'] is False
    trains = {}
    for arm in ['C', 'E']:
        with np.load(DATA / f'train_{arm}.npz', allow_pickle=False) as source:
            trains[arm] = source['fragments'].copy()
    with np.load(DATA / 'evaluation.npz', allow_pickle=False) as source:
        evaluation = {k: source[k].copy() for k in source.files}
    n = len(evaluation['assigned_target'])
    assert n == 64 and all(a.shape == (3*n, c+h) and a.dtype == np.float32 for a in trains.values())
    assert len(schedule['batches']) == 96
    tensors = {arm: [torch.from_numpy(row.copy()) for row in arr] for arm, arr in trains.items()}
    datasets = {
        arm: Chronos2Dataset(inputs=records, context_length=c, prediction_length=h,
                            batch_size=batch_size, output_patch_size=16, min_past=c, mode=DatasetMode.TRAIN)
        for arm, records in tensors.items()
    }
    assert all(len(d.inputs) == 192 and d.num_output_patches == 1 and d.min_past == c for d in datasets.values())
    expected_changed = {2*n+i for i, z in enumerate(evaluation['assigned_target']) if z}
    full_targets = defaultdict(list)
    scalar_targets = defaultdict(list)
    for period in ['pre', 'post']:
        for unit, values in enumerate(evaluation[period+'_target']):
            full_targets[values.tobytes()].append((period, unit))
            for offset, value in enumerate(values):
                scalar_targets[value.tobytes()].append((period, unit, offset))
    rows = []
    fragment_counts = Counter()
    horizon_hits = {arm: Counter() for arm in ['C', 'E']}
    unexpected_scalar_hits = {arm: Counter() for arm in ['C', 'E']}
    observed_label_differences = 0
    with torch.no_grad():
        for step, scheduled in enumerate(schedule['batches']):
            assert scheduled['optimizer_step'] == step
            ids = scheduled['fragment_ids']
            assert len(ids) == len(set(ids)) == batch_size
            fragment_counts.update(ids)
            built = {arm: datasets[arm]._build_batch(ids) for arm in ['C', 'E']}
            assert built['C'].keys() == built['E'].keys()
            for field in built['C']:
                if field != 'future_target':
                    same(built['C'][field], built['E'][field])
            info = dict(planned_optimizer_step=step, round=scheduled['round'], fragment_ids=ids,
                        tensors_constructed_on='cpu', cut_per_record=c, group_ids=scheduled['group_ids'],
                        actual_optimizer_consumption=False)
            for arm, batch in built.items():
                assert batch['context'].shape == (batch_size, c)
                assert batch['future_target'].shape == batch['future_covariates'].shape == (batch_size, h)
                assert torch.isfinite(batch['context']).all() and torch.isfinite(batch['future_target']).all()
                assert torch.isnan(batch['future_covariates']).all()
                assert batch['group_ids'].tolist() == scheduled['group_ids'] == list(range(batch_size))
                assert batch['target_idx_ranges'] == [(i, i+1) for i in range(batch_size)]
                assert batch['num_output_patches'] == 1 and batch['num_output_patches'] * 16 == h
                actual = torch.cat([batch['context'], batch['future_target']], dim=-1).numpy()
                assert np.array_equal(actual, trains[arm][ids])
                assert array_hash(actual) == scheduled[arm+'_target_hash']
                info[arm] = dict(context_hash=tensor_hash(batch['context']), future_target_hash=tensor_hash(batch['future_target']),
                                 full_fragment_hash=array_hash(actual), future_covariates_hash=tensor_hash(batch['future_covariates']),
                                 effective_target_mask_hash=array_hash(np.ones((batch_size,h), dtype=bool)),
                                 valid_label_scalars=batch_size*h, output_span=h, output_padding_needed=0)
                for i, fragment in enumerate(ids):
                    segment = actual[i]
                    for start in range(c+h-h+1):
                        for period, unit in full_targets.get(segment[start:start+h].tobytes(), []):
                            horizon_hits[arm][period, unit, fragment, start] += 1
                    for position, value in enumerate(segment):
                        for period, unit, offset in scalar_targets.get(value.tobytes(), []):
                            intended = (arm=='E' and fragment in expected_changed and position>=c
                                        and (period, unit, offset)==('pre',fragment-2*n,position-c))
                            if not intended:
                                unexpected_scalar_hits[arm][fragment,position,period,unit,offset] += 1
            changed = torch.any(built['C']['future_target'] != built['E']['future_target'], dim=-1).tolist()
            assert changed == [i in expected_changed for i in ids]
            observed_label_differences += sum(changed)
            info['changed_label_record_ids'] = [i for i in ids if i in expected_changed]
            rows.append(info)
    assert fragment_counts == Counter({i:config['schedule_rounds'] for i in range(192)})
    assert not horizon_hits['C']
    expected_horizon_hits = Counter({('pre', i-2*n, i, c):config['schedule_rounds'] for i in expected_changed})
    assert horizon_hits['E'] == expected_horizon_hits
    assert observed_label_differences == 32 * config['schedule_rounds'] == 128
    # A scalar collision is not silently treated as proof of copying or ignored.
    assert unexpected_scalar_hits['C'] == unexpected_scalar_hits['E']
    scalar_collisions = [dict(fragment_id=f,position_in_fragment=p,matched_evaluation_period=period,
                              matched_evaluation_unit=unit,matched_target_offset=offset,
                              presentation_count_per_arm=count)
                         for (f,p,period,unit,offset),count in sorted(unexpected_scalar_hits['C'].items())]
    inputs = {str(CONFIG.relative_to(ROOT)):sha(CONFIG),
              'scripts/prepare_controlled_exposure.py':sha(ROOT/'scripts/prepare_controlled_exposure.py')}
    inputs.update({str(p.relative_to(ROOT)):sha(p) for p in sorted(DATA.iterdir()) if p.is_file()})
    result = dict(status='passed_for_window_level_dataset_preflight_with_scalar_collision_caveat',
                  verified_utc=datetime.now(timezone.utc).isoformat(), verifier_sha256=sha(Path(__file__)),
                  scope='Pinned official CPU batch construction from the intended schedule; no model, Trainer, forward, backward or optimizer execution.',
                  input_sha256=inputs, official_chronos_commit='0aba28e9360b6355d5a919596c90b16c25939f02',
                  official_source_sha256=PINNED, python=platform.python_version(),
                  package_versions={p:version(p) for p in ['chronos-forecasting','torch','numpy','transformers']},
                  units=n, batch_count_per_arm=len(rows), total_batch_constructions=2*len(rows), batch_size=batch_size,
                  planned_fragment_presentations_per_arm=sum(fragment_counts.values()),
                  planned_label_scalars_per_arm=sum(fragment_counts.values())*h,
                  canonical_pre_window_presentations_in_constructed_C_batches=0,
                  canonical_pre_window_presentations_in_constructed_E_batches=sum(horizon_hits['E'].values()),
                  canonical_pre_scalar_labels_in_constructed_E_batches=sum(horizon_hits['E'].values())*h,
                  checks=dict(config_and_generator_and_artifact_hashes=True, pinned_official_source=True,
                              unique_cut_128_and_exact_context_target=True, non_future_target_fields_identical_C_E=True,
                              one_group_per_univariate_window=True, future_covariates_all_nan=True,
                              all_labels_finite_and_16_step_output_no_padding=True, all_schedule_fragment_hashes=True,
                              exact_horizon_exposure_only_at_intended_E_label_slots=True, no_post_horizon_in_any_batch=True,
                              four_presentations_per_fragment=True, scalar_collisions_identical_in_C_E=True),
                  scalar_uniqueness=False if scalar_collisions else True,
                  scalar_collision_scope='Exact float32 scalar matches; not exact whole-window copies. These 7 matches are shared by C/E and must not be described as zero scalar overlap.',
                  unexpected_scalar_collision_locations=scalar_collisions,
                  actual_optimizer_steps=0, actual_consumed_training_examples=0, model_forward_calls=0,
                  scheduled_hash_field_semantics='schedule C_target_hash/E_target_hash cover all 144 fragment values; separate context/label hashes are recorded here.',
                  future_required_checks=['Instrumented sampler/Trainer consumed batches equal schedule',
                                          'Forward/backward/update completion and resume semantics',
                                          'Actual MPS/CUDA device, trainable parameters and initialization hashes'],
                  batches=rows)
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ['status','batch_count_per_arm','planned_fragment_presentations_per_arm',
                     'canonical_pre_window_presentations_in_constructed_E_batches','scalar_uniqueness','actual_optimizer_steps']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
