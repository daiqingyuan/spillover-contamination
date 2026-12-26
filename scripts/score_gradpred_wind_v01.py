"""Prediction scoring and archive of the wind-domain gradient predictions (non-blind supplementary domain); once.

Design: protocol/gradpred_domain_prediction_design_v01.json (item wind) and protocol/wind_runs_design_v01.json
(predictions_before_training: emulation, later_scripts, archive, registration): the same procedure as for the station
domains, before any wind training, reported as a supplementary, non-blind and non-confirmatory item. This is the wind
variant of the station scoring script (later_scripts): the scoring code is scripts/score_gradpred_domain_v01.py, called
unchanged; its file is not edited. Inside the block wind() its module names read the wind inputs, as the wind emulation
runner does for the frozen emulation code (scripts/run_gradpred_wind_v01.wind_loaders, which is entered as well, so the
frozen emulation runner reads the wind worlds: sessions, job lists, input checks, batch digests):
  D                  the wind runner scripts/run_tpami_wind_v01.py (world and evaluation pins, frozen wind-run design);
  AD                 analysis_names(): the wind analysis scripts/analyze_tpami_wind_v01.py where it differs from the station
                     analysis (freeze check, domain and world inputs, losses with the low-information metric, records with
                     the label, status, plan), otherwise the station analysis functions the wind analysis itself calls
                     (bootstrap_index, pooled_group, world_models; session_run and verify_session inside its block
                     wind_names());
  freeze records     the wind-run freeze record (DOMAIN_FREEZE) and the wind chain of
                     scripts/freeze_gradpred_domain_later_v01.py (CONFIG = WIND: this file, the wind bundle builder and
                     the wind comparison file, each frozen with its own record); the wind bundle and its manifest;
  source_files       the station list plus this domain's emulation runner file (wind_emulation_runner_sha256);
  check_emulation    the station check plus the label of the domain in every passed emulation record;
  stratum_similarity R3 at the mean of the weekday-removed first-difference measure of the wind diagnostics
                     (SIMILARITY_KEY; the measure of the base plan, similarity_bins.measure, which the station diagnostics
                     name first_difference_measure);
  OUTPUT_FIELDS      the label of the domain, confirmatory 'none', and this file and the wind comparison file with their
                     SHA-256, in PREDICTIONS.json, REFERENCES.json and ARCHIVE_MANIFEST.json.
When the block ends every name is as it was. The archive is evidence/gradpred_domain_v01/wind/; its manifest names the
station scoring and comparison code (the code that runs) with the freeze records of the wind chain, and the two wind files.
Usage: python3 scripts/score_gradpred_wind_v01.py --run DIR [--run DIR ...]
"""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import argparse, json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import analyze_tpami_domain_v01 as AD     # station analysis: the functions the wind analysis calls itself
import analyze_tpami_wind_v01 as AW       # wind analysis
import freeze_gradpred_domain_later_v01 as FZ
import run_gradpred_wind_v01 as RW        # wind emulation runner: wind_loaders
import run_tpami_wind_v01 as W            # wind runner: loaders and pins
import score_gradpred_domain_v01 as SC    # station scoring code, called unchanged

DOMAIN = 'wind'
LABEL = W.LABEL
DOMAIN_FREEZE = ROOT / FZ.WIND['domain_freeze']
BUNDLE_MANIFEST = ROOT / 'dist/gradpred_wind_bundle_manifest_v01.json'
BUNDLE_ZIP = ROOT / 'dist/pretraining_exposure_gradpred_wind_v01.zip'
BUNDLE_FREEZE = ROOT / FZ.WIND['records']['bundle']
SCORING_FREEZE = ROOT / FZ.WIND['records']['scoring']
COMPARISON_FREEZE = ROOT / FZ.WIND['records']['comparison']
WIND_COMPARISON = ROOT / FZ.WIND['scripts']['comparison']
SIMILARITY_KEY = 'weekday_removed_measure'
STATION_SOURCE_FILES, STATION_CHECK_EMULATION = SC.source_files, SC.check_emulation
require = SC.require


def analysis_names():
    """The names of the station analysis that the station scoring and comparison code use, read from the wind analysis."""
    def in_wind_names(f):
        def run(*args, **kwargs):
            with AW.wind_names():
                return f(*args, **kwargs)
        return run

    def domain_inputs(domain, d):
        require(domain == DOMAIN, 'The wind variant runs on the wind domain only')
        return dict(AW.domain_inputs(d), transform=AW.IDENTITY)
    return SimpleNamespace(__file__=AW.__file__, A=AD.A, S=AD.S, HALF=AD.HALF, DRAWS=AD.DRAWS, MAIN_KEY=AD.MAIN_KEY,
                           STATUS=AW.STATUS, PLAN_SHA=AW.PLAN_SHA, verify_frozen=AW.verify_frozen, domain_inputs=domain_inputs,
                           world_inputs=AW.world_inputs, losses_of=AW.losses_of, world_records=AW.world_records,
                           bootstrap_index=AD.bootstrap_index, pooled_group=AD.pooled_group, world_models=AD.world_models,
                           session_run=in_wind_names(AD.session_run), verify_session=in_wind_names(AD.verify_session))


def source_files():
    """The files whose SHA-256 every wind emulation record holds: the station list (domain_runner_sha256 is the wind
    runner inside the block) and the wind emulation runner."""
    return dict(STATION_SOURCE_FILES(), wind_emulation_runner_sha256=Path(RW.__file__))


def check_emulation(r, job, fs, world_pins, base_states, equivalence, sources):
    require(r.get('label') == LABEL, 'Emulation record without the label of the wind domain: ' + job['id'])
    return STATION_CHECK_EMULATION(r, job, fs, world_pins, base_states, equivalence, sources)


def stratum_similarity(Wd, worlds, dom):
    """Mean pair similarity of every stratum over the wind worlds: the wind diagnostics (frozen wind analysis)."""
    strata = AW.diagnostics(Wd, worlds, dom)['strata_by_measure']['all']
    return [strata[s][SIMILARITY_KEY]['mean'] for s in SC.STRATA]


def output_fields():
    return dict(label=LABEL, confirmatory='none',
                wind_scoring_script=dict(path=SC.rel(Path(__file__)), sha256=SC.file_sha(Path(__file__))),
                wind_comparison_script=dict(path=SC.rel(WIND_COMPARISON), sha256=SC.file_sha(WIND_COMPARISON)))


@contextmanager
def wind():
    """Inside this block the station scoring code reads the wind inputs; afterwards every name is restored."""
    values = dict(D=W, AD=analysis_names(), DOMAIN_FREEZE=DOMAIN_FREEZE, BUNDLE_MANIFEST=BUNDLE_MANIFEST, BUNDLE_ZIP=BUNDLE_ZIP,
                  BUNDLE_FREEZE=BUNDLE_FREEZE, SCORING_FREEZE=SCORING_FREEZE, COMPARISON_FREEZE=COMPARISON_FREEZE,
                  source_files=source_files, check_emulation=check_emulation, stratum_similarity=stratum_similarity,
                  SIMILARITY_KEY=SIMILARITY_KEY, OUTPUT_FIELDS=output_fields())
    saved, config = {k: getattr(SC, k) for k in values}, FZ.CONFIG
    with RW.wind_loaders():
        try:
            for k, v in values.items():
                setattr(SC, k, v)
            FZ.CONFIG = FZ.WIND
            yield SC
        finally:
            for k, v in saved.items():
                setattr(SC, k, v)
            FZ.CONFIG = config


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', action='append', required=True, type=Path, help='an export folder or a run folder mirrored to Drive (repeatable)')
    a = ap.parse_args(argv)
    with wind():
        m = SC.archive(DOMAIN, a.run)
        digest = SC.file_sha(SC.OUT_ROOT / DOMAIN / 'ARCHIVE_MANIFEST.json')
    print(json.dumps(dict(domain=DOMAIN, label=LABEL, status=m['status'], attempts=len(m['attempts']), chosen=len(m['chosen']),
                          complete_families=m['completeness']['complete_families'], incomplete=m['completeness']['incomplete_families'],
                          manifest_sha256=digest), indent=1))


if __name__ == '__main__':
    main()
