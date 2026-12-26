"""Comparison of the registered wind-domain predictions with the measured values (non-blind supplementary domain); once.

Design: protocol/gradpred_domain_prediction_design_v01.json (item wind) and protocol/wind_runs_design_v01.json
(predictions_before_training, comparison): predicted quantities, references and comparison as in the prediction design,
computed with the same frozen functions (scripts/gradpred_domain_criteria_v01.py) from the wind predictions and the
results of the wind analysis (evidence/tpami_domain_v01/wind/<family>/RESULT.json); reported with the label of the domain
as a supplementary, non-blind and non-confirmatory item that enters no statement about the predictor; the eight worlds
share most pairs, so the world-bootstrap intervals describe calendar variation, which is stated with the result. This is
the wind variant of the station comparison script (later_scripts): the comparison code is
scripts/analyze_gradpred_domain_v01.py, called unchanged; its file is not edited. Inside the block wind() the scoring
names are those of the wind scoring variant (scripts/score_gradpred_wind_v01.wind: wind runner, wind analysis, freeze
records of the wind chain, R3 measure, label), and the comparison module's own names read the wind inputs as well:
D (the wind runner), AD (the same wind analysis names), COMPARISON_FREEZE (the wind chain), recorded_extra (the two wind
files that the archive manifest records must be the current ones) and OUTPUT_FIELDS (label, confirmatory 'none', the
statement on calendar variation, this file). When the block ends every name is as it was.
Output: evidence/gradpred_domain_v01/wind/COMPARISON.json, created new.
Usage: python3 scripts/analyze_gradpred_wind_v01.py --registration FILE [--violations-explained FILE]
"""
from contextlib import contextmanager
from pathlib import Path
import argparse, json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import analyze_gradpred_domain_v01 as CMP   # station comparison code, called unchanged
import score_gradpred_wind_v01 as SW        # the wind scoring variant: its block and names

SC, W = SW.SC, SW.W
DOMAIN, LABEL = SW.DOMAIN, SW.LABEL
CALENDAR = ('The eight wind worlds share most pairs, so the world-bootstrap intervals describe calendar variation '
            '(protocol/wind_design_v01.json worlds.overlap; protocol/wind_runs_design_v01.json predictions_before_training.comparison).')
require = SC.require


def recorded_extra(man):
    """The wind files the archive manifest records, against the current ones."""
    return {'wind scoring script': (man['wind_scoring_script']['sha256'], SC.file_sha(Path(SW.__file__))),
            'wind comparison script': (man['wind_comparison_script']['sha256'], SC.file_sha(Path(__file__)))}


def output_fields():
    return dict(label=LABEL, confirmatory='none', enters_no_statement_about_the_predictor=True, intervals=CALENDAR,
                wind_comparison_script=dict(path=SC.rel(Path(__file__)), sha256=SC.file_sha(Path(__file__))))


@contextmanager
def wind():
    """Inside this block the station comparison code reads the wind inputs; afterwards every name is restored."""
    with SW.wind():
        values = dict(D=W, AD=SC.AD, COMPARISON_FREEZE=SW.COMPARISON_FREEZE, recorded_extra=recorded_extra, OUTPUT_FIELDS=output_fields())
        saved = {k: getattr(CMP, k) for k in values}
        try:
            for k, v in values.items():
                setattr(CMP, k, v)
            yield CMP
        finally:
            for k, v in saved.items():
                setattr(CMP, k, v)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--registration', required=True, type=Path, help='JSON record of the OSF registration of the wind archive')
    ap.add_argument('--violations-explained', type=Path, help='JSON record explaining the binding violations recorded for the wind domain')
    a = ap.parse_args(argv)
    target = SC.OUT_ROOT / DOMAIN / 'COMPARISON.json'
    require(not target.exists(), 'The comparison runs once; its output exists')
    with wind():
        result = CMP.compare(DOMAIN, a.registration, a.violations_explained)
        SC.write_json(target, result)
    print(json.dumps(dict(domain=DOMAIN, label=LABEL, statement=result['statement'].get('statement'), rho=result['statement'].get('rho')), indent=1))


if __name__ == '__main__':
    main()
