# E4 copy of scripts/compare_llm_module_formal_predictions_v01.py (the formal run of the language-model module with ten times the learning rates). Every difference from scripts/compare_llm_module_formal_predictions_v01.py is listed in protocol/llm_strength_derivation_v01.json and checked by scripts/test_llm_strength_derivation_v01.py.
"""Prediction archive and comparison of predicted with measured spillover, formal run of the language-model module.
Draft; frozen with the formal design. The decision functions are those of the registered station prediction design
(scripts/gradpred_domain_criteria_v01.py), called unchanged.

archive   after the emulation sessions are verified and analysed (analysis --kind emu of every family) and before any
          training session: REFERENCES.json (predictions that use no gradient) and ARCHIVE_MANIFEST.json (SHA-256 of the
          predictions, their records, the verification records of the emulation sessions, the design, the worlds pin and
          the scripts). The manifest is registered and goes into the training bundle. Written once.
compare   after the training sessions are analysed: the 12 cells (family x similarity stratum) of lambda_sib pooled at
          half saturation, predicted and measured; the statement of the criteria; the comparison with the references;
          descriptive statistics. Written once to COMPARISON.json. Before anything is computed: the training bundle
          (its manifest in dist/) holds the archive manifest, and every verified training run used that bundle.
Cells: measured = the frozen analysis of the training sessions; predicted = the same analysis of the emulation sessions,
recomputed over exactly the world-and-policy records that are defined on the measured side (a non-finite training job
removes the emulated record as well; the archived and the recomputed predictions are both reported). Binding: an emulation
job and the training job of the same family, world and policy must have used the same batches and world arrays, and the
F evaluations of the two kinds of session must agree (relative L2 difference of the unit losses at most 0.01).
References, fixed before any formal result: R1 the pilot lambda_sib at Q of the same family and stratum; R2 its mean over
the families; R3 per family the least-squares line of the four pilot values on the mean target coverage of the pilot
strata, evaluated at the mean target coverage of the formal strata (inputs only).
"""
from pathlib import Path
import argparse, json

import numpy as np

import analyze_llm_module_strength_v01 as A
import gradpred_domain_criteria_v01 as K

X, Y, R = A.X, A.Y, A.R
ROOT = R.ROOT
ARCHIVE = Y.EVIDENCE / 'predictions'
PILOT_RESULTS = ROOT / 'evidence/llm_module_v01/pilot/analysis'
PILOT_WORLDS = ROOT / 'data/llm_module_v01/pilot/worlds'
ARCHIVE_FILE = 'evidence/llm_strength_v01/predictions/ARCHIVE_MANIFEST.json'          # the path of the archive manifest inside the training bundle
F_TOLERANCE = 0.01
require = R.require


def stratum_coverage(worlds_dir, world_keys):
    """Mean target coverage of the evaluation pairs of every stratum over the given worlds (inputs only)."""
    sums, counts = np.zeros(4), np.zeros(4)
    for world in world_keys:
        meta = json.loads((Path(worlds_dir) / world / 'world_metadata.json').read_text())
        for u in meta['units'][::2]:                         # one member per pair
            sums[u['stratum']] += u['target_coverage']
            counts[u['stratum']] += 1
    return [float(s / c) for s, c in zip(sums, counts)]


def references(families, pilot_values, pilot_coverage, formal_coverage):
    """R1, R2, R3 per family and stratum. pilot_values: {family: four pilot lambda_sib values}."""
    r1 = {f: [float(v) for v in pilot_values[f]] for f in families}
    r2 = [float(np.mean([r1[f][k] for f in families])) for k in range(4)]
    r3 = {}
    for f in families:
        slope, intercept = np.polyfit(np.asarray(pilot_coverage, dtype=np.float64), np.asarray(r1[f], dtype=np.float64), 1)
        r3[f] = [float(intercept + slope * c) for c in formal_coverage]
    return dict(R1=r1, R2={f: r2 for f in families}, R3=r3, pilot_stratum_coverage=list(pilot_coverage), formal_stratum_coverage=list(formal_coverage))


def pilot_reference_inputs(d):
    values = {}
    for f in d['families']:
        res = json.loads((PILOT_RESULTS / f / 'RESULT.json').read_text())
        values[f] = [res['stage_b']['loss_target'][f'stratum_{k}']['lambda_sib']['point'] for k in range(4)]
    man = json.loads((PILOT_WORLDS / 'manifest.json').read_text())
    return values, stratum_coverage(PILOT_WORLDS, man['world_keys'])


def archive(d, man, out=None, analysis_root=None, evidence=None):
    out = Path(out or ARCHIVE)
    require(not out.exists(), 'The prediction archive exists')
    root, evidence = Path(analysis_root or A.OUT_ROOT), Path(evidence or Y.EVIDENCE)
    require(not (root / 'train').exists() and not any((evidence / 'sessions').glob('*_train_*')), 'The predictions are archived before any training session is verified or analysed')
    files, predictions = {}, {}
    for f in d['families']:
        for name in ('RESULT.json', 'RECORDS.csv'):
            files[f'analysis/emu/{f}/{name}'] = R.file_sha(root / 'emu' / f / name)
        res = json.loads((root / 'emu' / f / 'RESULT.json').read_text())
        require(res['kind'] == 'emu' and res['design_sha256'] == R.file_sha(X.DESIGN) and res['analysis_sha256'] == R.file_sha(A.__file__), 'A prediction is not an emulation result of the frozen design and analysis')
        cells = res['pooled'][A.PRIMARY]['half_pooled']
        predictions[f] = [cells[f'stratum_{k}']['quantities']['lambda_sib']['point'] for k in range(4)]
        for session in sorted(res['sessions']):
            for part in res['sessions'][session]:
                rel = f"sessions/{part['run']}_verification.json"
                files[rel] = R.file_sha(evidence / rel)
    values, pilot_cov = pilot_reference_inputs(d)
    refs = references(list(d['families']), values, pilot_cov, stratum_coverage(R.STATE['worlds_dir'], man['world_keys']))
    out.mkdir(parents=True)
    R.write_json(out / 'REFERENCES.json', dict(result_id='llm_module_strength_references_v01', note='predictions that use no gradient; fixed before any formal training result', **refs))
    manifest = dict(record_id='llm_module_strength_prediction_archive_v01', created_utc=R.now(), design_sha256=R.file_sha(X.DESIGN), worlds_manifest_sha256=R.file_sha(R.STATE['worlds_dir'] / 'manifest.json'),
                    cells='lambda_sib, half_pooled, stratum_0..3, primary loss', predictions=predictions, files=files, references_sha256=R.file_sha(out / 'REFERENCES.json'),
                    scripts={p: R.file_sha(ROOT / p) for p in ('scripts/analyze_llm_module_strength_v01.py', 'scripts/compare_llm_module_strength_predictions_v01.py', 'scripts/gradpred_domain_criteria_v01.py',
                                                             'scripts/llm_module_emulation_v01.py', 'scripts/run_llm_module_strength_v01.py', 'scripts/verify_llm_module_strength_session_v01.py')},
                    no_training_result_exists=True)
    R.write_json(out / 'ARCHIVE_MANIFEST.json', manifest)
    return manifest


def binding(family, d, man, evidence=None, copies=None):
    """The emulation and the training of a family used the same batches and worlds; their F evaluations agree."""
    worst, identical = 0.0, True
    for half, worlds in X.parts(man).items():
        e, _ = Y.session_jobs(f'{family}_emu_{half}', d, man, evidence, copies)
        t, _ = Y.session_jobs(f'{family}_train_{half}', d, man, evidence, copies)
        for world in worlds:
            fe, ft = e[f'f_eval_{family}_{world}'], t[f'f_eval_{family}_{world}']
            a, b = A.read_losses(fe[0], f'f_eval_{family}_{world}', fe[1])[A.PRIMARY], A.read_losses(ft[0], f'f_eval_{family}_{world}', ft[1])[A.PRIMARY]
            worst = max(worst, float(np.linalg.norm(a - b) / np.linalg.norm(b)))
            identical = identical and fe[1]['evaluation']['arrays'] == ft[1]['evaluation']['arrays']
            for p in d['policies']:
                je, jt = e[f'emu_{family}_{world}_{p}'][1], t[f'train_{family}_{world}_{p}'][1]
                require(je['intended_batches'] == jt['intended_batches'] and je['world_arrays_sha256'] == jt['world_arrays_sha256'] and je['training_seed'] == jt['training_seed']
                        and je['job']['lr'] == jt['job']['lr'], f'Emulation and training of {family} {world} {p} did not use the same batches, world, seed and learning rate')
    require(worst <= F_TOLERANCE, f'The F evaluations of the emulation and training sessions of {family} differ')
    return dict(f_evaluation_relative_l2_max=worst, f_evaluation_identical=bool(identical))


def cells_of(families, measured, predicted, draws_m, draws_p):
    """The cells in the form of the criteria module, with the draws of the measured and predicted values (draws x cells)."""
    cells, dm, dp = [], [], []
    for f in families:
        for k in range(4):
            m = measured[f][A.PRIMARY]['half_pooled'][f'stratum_{k}']['quantities']['lambda_sib']
            p = predicted[f][A.PRIMARY]['half_pooled'][f'stratum_{k}']['quantities']['lambda_sib']
            cells.append(dict(family=f, stratum=k, measured=m['point'], interval=m['interval'], predicted=p['point']))
            dm.append(draws_m[f][k])
            dp.append(draws_p[f][k])
    return cells, np.stack(dm, axis=1), np.stack(dp, axis=1)


def compare_from_inputs(families, inputs_train, inputs_emu, master_seed, refs, archived):
    """inputs_*: {family: (world_keys, masks, losses, coverage, strata)}. The emulated records whose training record is undefined are left out."""
    measured, predicted, dm, dp, removed = {}, {}, {}, {}, {}
    for f in families:
        keys, masks, lt, cov, strata = inputs_train[f]
        le = {w: dict(v) for w, v in inputs_emu[f][2].items()}
        removed[f] = []
        for w in keys:
            for m, v in lt[w].items():
                if v is None and le[w].get(m) is not None:
                    le[w][m] = None
                    removed[f].append(f'{w}:{m}')
        dm[f], dp[f] = {}, {}
        measured[f] = A.result_from_losses(f, keys, masks, lt, cov, strata, master_seed, cell_draws=dm[f])[0]['pooled']
        predicted[f] = A.result_from_losses(f, keys, masks, le, cov, strata, master_seed, cell_draws=dp[f])[0]['pooled']
    cells, draws_m, draws_p = cells_of(families, measured, predicted, dm, dp)
    fixed = {name: [refs[name][c['family']][c['stratum']] for c in cells] for name in K.FIXED_REFERENCES}
    statement = K.evaluate(cells, draws_m)
    out = dict(cells=[dict(c, archived_prediction=archived[c['family']][c['stratum']] if archived else None) for c in cells], emulated_records_left_out=removed, statement=statement,
               beyond_references=None, references=None, paired_rho=None, family_assignments=None)
    if statement['evaluable']:                              # fewer than three complete families: the cells are described and nothing else is computed
        out.update(beyond_references=K.beyond_references(cells, draws_m, draws_p, fixed), references={name: K.reference_statistics(cells, values) for name, values in fixed.items()},
                   paired_rho=K.paired_rho(cells, draws_m, draws_p), family_assignments=K.family_assignments(cells))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=('archive', 'compare'))
    a = ap.parse_args(argv)
    require(not R.TEST_MODE, 'No test mode')
    d = X.design()
    man = X.open_worlds(d)
    fr = json.loads(Y.FREEZE_RECORD.read_text())
    require(fr['design']['sha256'] == X.DESIGN_SHA and fr['comparison_sha256'] == R.file_sha(__file__) and fr['criteria_sha256'] == R.file_sha(K.__file__) and fr['analysis_sha256'] == R.file_sha(A.__file__),
            'Design, comparison, criteria or analysis differ from the freeze record')
    if a.command == 'archive':
        print(json.dumps(archive(d, man), indent=1))
        return
    require(not (ARCHIVE / 'COMPARISON.json').exists(), 'The comparison exists')
    manifest, refs = json.loads((ARCHIVE / 'ARCHIVE_MANIFEST.json').read_text()), json.loads((ARCHIVE / 'REFERENCES.json').read_text())
    require(manifest['design_sha256'] == X.DESIGN_SHA and manifest['references_sha256'] == R.file_sha(ARCHIVE / 'REFERENCES.json'), 'The archive is not the archive of this design')
    for rel, digest in manifest['files'].items():
        require(R.file_sha((A.OUT_ROOT.parent if rel.startswith('analysis/') else Y.EVIDENCE) / rel) == digest, 'An archived file changed: ' + rel)
    families = list(d['families'])
    bundle = json.loads(Y.MANIFESTS['train'].read_text())
    require(ARCHIVE / 'ARCHIVE_MANIFEST.json' == ROOT / ARCHIVE_FILE and bundle['design_sha256'] == X.DESIGN_SHA and bundle['files'].get(ARCHIVE_FILE) == R.file_sha(ARCHIVE / 'ARCHIVE_MANIFEST.json'),
            'The training bundle does not hold the archive manifest of the predictions')
    for f in families:
        for part in 'ab':
            require(all(r['bundle_zip_sha256'] == bundle['zip_sha256'] for r in Y.session_jobs(f'{f}_train_{part}', d, man)[1]), 'A training run did not use the training bundle of the manifest')
    bind = {f: binding(f, d, man) for f in families}
    inputs = {kind: {f: (man['world_keys'],) + A.family_inputs(f, kind, d, man)[:4] for f in families} for kind in ('train', 'emu')}
    result = compare_from_inputs(families, inputs['train'], inputs['emu'], d['master_seed'], refs, manifest['predictions'])
    result.update(result_id='llm_module_strength_prediction_comparison_v01', created_utc=R.now(), design_sha256=X.DESIGN_SHA, archive_manifest_sha256=R.file_sha(ARCHIVE / 'ARCHIVE_MANIFEST.json'), training_bundle_zip_sha256=bundle['zip_sha256'],
                  binding=bind, comparison_sha256=R.file_sha(__file__), criteria_sha256=R.file_sha(K.__file__))
    R.write_json(ARCHIVE / 'COMPARISON.json', result)
    print(json.dumps(dict(statement=result['statement'], references=result['references']), indent=1, default=str)[:3000])


if __name__ == '__main__':
    main()
