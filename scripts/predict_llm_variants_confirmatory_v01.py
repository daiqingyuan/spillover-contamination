"""Prediction record of cell a of the confirmatory experiment of the language-model variants study (E9;
protocol/llm_variants_confirmatory_design_v01.json). Draft; frozen with that design.

The record is written once, after the freeze of the design and before any training of the design, from the verified runs of
the calculation without training on the eight worlds of cell a (verification records of
scripts/verify_llm_variants_emulation_session_v01.py). Per family and learning rate of the experiment:
  r0   the released weights plus the displacement of the emulation at r0 (displacement scale 1)
  H    the released weights plus ten times that displacement (displacement scale 10; in cell a, H is ten times r0)
The numbers are those of the analysis of the experiment for the primary loss (its functions context, predicted, stratum and
interval, unchanged), with the emulated models in the place of the trained ones: one row per world, and over the eight
worlds the predicted lambda_X at half saturation (Z and Z_complement merged, ratio of sums), which is the registered
quantity, with the range of the measured lambda_X that confirms it (same sign, predicted / measured in [ratio_min,
ratio_max]); the predicted (sigma_sib - sigma_far)/tau and the other pooled values are reported beside it. A scale at which
a job has no finite losses gives no prediction (available: false), and the prediction counts as not confirmed.
The analysis recomputes the world-level numbers from the same runs and requires that they equal this record.

Usage: python3 scripts/predict_llm_variants_confirmatory_v01.py [--out FILE]
FILE (default: the path that the design names) is written once. In the CPU test mode of the runner (tests and the rehearsal
of this chain; not evidence) the run folders are given: --emulation FAMILY=DIR for every family, --worlds DIR, --pieces DIR,
--out FILE.
"""
from pathlib import Path
import argparse, json, sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_llm_variants_confirmatory_v01 as AN            # context, predicted, stratum, interval, bootstrap_rows (unchanged)
import run_llm_variants_emulation_v01 as G
import verify_llm_variants_emulation_session_v01 as EV

K, R = G.K, G.R
X, CV = K.X, AN.CV
ROOT = R.ROOT
require = R.require


def entry(rows, scale, rule):
    """The prediction of one family at one displacement scale; rows = {world: world_row} or None."""
    if rows is None:
        return dict(displacement_scale=scale, available=False)
    s = AN.stratum(rows, -1, test=False)
    lam = s['pooled']['lambda_X']
    col = lambda k: [rows[w][k] for w in s['worlds']]
    return dict(displacement_scale=scale, available=True, worlds=s['worlds'], lambda_X=lam,
                measured_lambda_X_that_confirms=None if not lam else sorted([lam / rule['ratio_max'], lam / rule['ratio_min']]),
                interval_lambda_X=AN.interval(col('sigma_X_half'), col('tau_half'), AN.bootstrap_rows(len(rows))),
                sib_minus_far_over_tau=s['pooled']['sib_minus_far_over_tau'], pooled=s['pooled'], by_world=s['by_world'])


def predictions(emulation=None, worlds_dir=None, pieces_dir=None):
    d = G.design()
    require(emulation is None or R.TEST_MODE, 'Run folders are given in the test mode only; otherwise the verified runs are read')
    records = None
    if emulation is None:
        require(not any(CV.record_path(s).exists() for s in K.sessions(d)), 'A training session of the design has been verified; the prediction record is written before any training')
        emulation = EV.verified_runs(d)
        records = {f: R.file_sha(EV.record_path(f + G.SUFFIX)) for f in emulation}
    rule = d['predictions']
    require(set(emulation) == set(d['families']) and {k: rule[k] for k in AN.PREDICTION} == AN.PREDICTION and AN.PREDICTION['cell'] == G.CELL,
            'One run folder per family is required, and the rule of the design must be the rule of the analysis')
    G.open_worlds(d, worlds_dir)
    keys, families = G.worlds(d), {}
    for family in d['families']:
        pieces, _, _ = X.open_pieces(d, family, pieces_dir)
        ctxs = {w: AN.context(w, family, G.CELL, pieces) for w in keys}
        rows = AN.predicted(emulation[family], family, ctxs, keys)
        families[family] = {rate: entry(rows[scale], scale, rule) for rate, scale in AN.PREDICTION['scales'].items()}
    return dict(record_id='llm_variants_confirmatory_predictions_v01', created_utc=R.now(),
                role='predictions of cell a of the confirmatory experiment of the language-model variants study, from the calculation without training; written before any training of the design',
                design_sha256=R.file_sha(K.DESIGN), design_frozen=K.DESIGN_SHA is not None, test_mode=R.TEST_MODE, worlds_manifest_sha256=R.file_sha(R.STATE['worlds_dir'] / 'manifest.json'),
                verification_records_sha256=records, verifier_sha256=R.file_sha(EV.__file__), analysis_sha256=R.file_sha(AN.__file__), script_sha256=R.file_sha(__file__),
                verified_training_sessions_of_the_design=0, cell=G.CELL, quantity=rule['quantity'], criterion=rule['criterion'], rule=AN.PREDICTION, intervals=AN.INTERVALS,
                families=families)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--emulation', action='append', help='FAMILY=DIR (test mode only)')
    ap.add_argument('--worlds')
    ap.add_argument('--pieces')
    ap.add_argument('--out', type=Path)
    a = ap.parse_args(argv)
    require(a.out is not None or not R.TEST_MODE, 'In the test mode --out is required')
    out = a.out if a.out is not None else ROOT / json.loads(K.DESIGN.read_text())['emulation']['prediction_record']['path']
    require(not out.exists(), 'Output exists: ' + str(out))
    split = lambda items: None if items is None else {k: Path(p) for k, p in (x.split('=', 1) for x in items)}
    record = predictions(split(a.emulation), a.worlds, a.pieces)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1) + '\n')
    print(json.dumps({f: {rate: dict(lambda_X=e.get('lambda_X'), measured_lambda_X_that_confirms=e.get('measured_lambda_X_that_confirms'), sib_minus_far_over_tau=e.get('sib_minus_far_over_tau'))
                          for rate, e in v.items()} for f, v in record['families'].items()}, indent=1))


if __name__ == '__main__':
    main()
