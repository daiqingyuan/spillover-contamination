"""Loss levels in the calculation without training of the language-model variants study (E9). Descriptive; written after
the frozen analysis; not part of it and not part of any rule.

Per family, cell and displacement scale (1: the learning rate of the family; 10: ten times the displacement), over the three
worlds of the cell, primary loss (mean negative log-likelihood of the target tokens):

  levels          mean loss over the 64 units of a world: released weights F, emulated control C, emulated Z and Q
  control_ratio   the statistic of the learning-rate rule of the module: mean of s_C over all units of the worlds divided
                  by the mean of s_F
  tau_rel         the statistic of the same rule: sum over the worlds and over the units exposed under Z of [s_Z - s_C]
                  divided by the sum over the same units of s_C
  emulation       per world, control job: mean training loss of the 96 steps, median gradient norm before clipping and
                  the norm of the displacement

For reference the record repeats the control ratio and tau_rel that the learning-rate selection of the module measured with
training on Wikipedia passages at the learning rate of each family (evidence/llm_module_v01/lr_extension/SELECTION.json).

Usage: python3 scripts/describe_llm_variants_precheck_v01.py
The record evidence/llm_variants_v01/precheck/analysis/DESCRIPTIVE_v01.json is written once.
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, statistics

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / 'evidence/llm_variants_v01/precheck'
WORLDS = ROOT / 'data/llm_variants_v01/precheck/worlds'
SELECTION = ROOT / 'evidence/llm_module_v01/lr_extension/SELECTION.json'
OUT = EV / 'analysis/DESCRIPTIVE_v01.json'
FAMILIES = ('qwen3_17b', 'eurollm_17b', 'granite4_1b')
CELLS = ('a', 'b', 'c', 'd')
INDEX = ('01', '02', '03')
FILES = {'1': 'evaluation.npz', '10': 'evaluation_x10.npz'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def loss(path):
    with np.load(path, allow_pickle=False) as z:
        return z['loss_target'].astype(np.float64)


def main():
    if OUT.exists():
        raise SystemExit('The record exists: ' + str(OUT))
    selection = json.loads(SELECTION.read_text())
    out = {}
    for family in FAMILIES:
        rec = json.loads((EV / 'sessions' / f'{family}_precheck_verification.json').read_text())
        if not (rec['status'] == 'passed' and rec['complete'] is True):
            raise SystemExit('No passed verification record: ' + family)
        jobs = EV / 'run_copies' / rec['run_id'] / 'out' / 'jobs'
        out[family] = {}
        for cell in CELLS:
            by_scale, emulation = {}, []
            for scale, name in FILES.items():
                levels, num, den, c_sum, f_sum = [], 0.0, 0.0, 0.0, 0.0
                for w in INDEX:
                    world = f'{cell}_{w}'
                    with np.load(WORLDS / world / 'arrays.npz', allow_pickle=False) as z:
                        exposed = z['mask_Z'].astype(bool)
                    F = loss(jobs / f'f_eval_{family}_{world}' / 'evaluation.npz')
                    C, Z, Q = (loss(jobs / f'emu_{family}_{world}_{p}' / name) for p in ('C', 'Z', 'Q'))
                    levels.append(dict(world=world, F=float(F.mean()), C=float(C.mean()), Z=float(Z.mean()), Q=float(Q.mean())))
                    num, den = num + float((Z[exposed] - C[exposed]).sum()), den + float(C[exposed].sum())
                    c_sum, f_sum = c_sum + float(C.sum()), f_sum + float(F.sum())
                by_scale[scale] = dict(levels=levels, control_ratio=c_sum / f_sum, tau_rel=num / den)
            for w in INDEX:
                r = json.loads((jobs / f'emu_{family}_{cell}_{w}_C' / 'result.json').read_text())
                emulation.append(dict(world=f'{cell}_{w}', mean_training_loss=float(np.mean(r['losses'])),
                                      median_gradient_norm_before_clipping=float(statistics.median(r['grad_norms_before_clipping'])),
                                      displacement_norm=r['displacement_norm']))
            out[family][cell] = dict(scales=by_scale, control_emulation=emulation)
    module = {}
    for family in FAMILIES:
        fam = selection['families'][family]
        row = next(r for r in fam['table'] if r['lr'] == fam['selected_lr'])
        module[family] = dict(learning_rate=fam['selected_lr'], control_ratio=row['control_ratio'], tau_rel=row['tau_rel'])
    record = dict(record_id='llm_variants_precheck_descriptive_v01', created_utc=datetime.now(timezone.utc).isoformat(),
                  role='descriptive, written after the frozen analysis; not part of it and not part of any rule; not evidence',
                  script_sha256=sha(__file__), result_sha256=sha(EV / 'analysis/RESULT.json'), selection_sha256=sha(SELECTION),
                  verification_records_sha256={f: sha(EV / 'sessions' / f'{f}_precheck_verification.json') for f in FAMILIES},
                  primary_loss='loss_target', module_with_training_on_wikipedia=module, families=out)
    OUT.write_text(json.dumps(record, indent=1) + '\n')
    for family in FAMILIES:
        m = module[family]
        print(f'{family}: module (training, Wikipedia) control ratio {m["control_ratio"]:.4f}, tau_rel {m["tau_rel"]:+.4f}')
        for cell in CELLS:
            s = out[family][cell]['scales']
            print(f'  cell {cell}: control ratio {s["1"]["control_ratio"]:.3f} (x10: {s["10"]["control_ratio"]:.3f}); tau_rel {s["1"]["tau_rel"]:+.5f} (x10: {s["10"]["tau_rel"]:+.5f})')


if __name__ == '__main__':
    main()
