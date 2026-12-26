#!/usr/bin/env python3
"""Freeze of the design of the re-analysis of the public Hubble evaluation table (stage 1).

Writes the machine-readable design (protocol/hubble_table_reanalysis_design_v01.json) from the constants of the analysis
script, checks that the independent recomputation script states the same constants, runs the tests on synthetic tables
and the independent recomputation of their results in a directory outside the project, checks the words of every file,
and writes the freeze record with the SHA-256 of every file. No value of the real table is read: the script does not
open it. Both files are written once.

Standard library only.   python3 scripts/freeze_hubble_table_reanalysis_v01.py --work <empty directory outside the project>
"""
import argparse, hashlib, importlib.util, json, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESIGN, RECORD = 'protocol/hubble_table_reanalysis_design_v01.json', 'protocol/hubble_table_reanalysis_freeze_record_v01.json'
TEXT_EN, TEXT_ZH = 'protocol/HUBBLE_TABLE_REANALYSIS_DESIGN_v01_en.md', 'protocol/HUBBLE_TABLE_REANALYSIS_DESIGN_DRAFT_v02.md'
ANALYSIS, TEST = 'scripts/hubble_table_reanalysis_v01.py', 'scripts/test_hubble_table_reanalysis_v01.py'
RECOMPUTE, METADATA_SCRIPT = 'scripts/recompute_hubble_table_reanalysis_independent_v01.py', 'scripts/hubble_metadata_check_v01.py'
METADATA, FEASIBILITY, SELF = 'evidence/hubble_table_reanalysis_v01/METADATA_CHECK.json', 'protocol/HUBBLE_FEASIBILITY_v01.md', 'scripts/freeze_hubble_table_reanalysis_v01.py'
TABLE = dict(repository='allegro-lab/hubble', commit='f9abf4b7cf75eef99053f9325a94ca1d20628d74', path='plotting_data/testset.csv', bytes=534900, rows=4560,
             sha256='48a9b1727b7cfe3eac1f88a7443641e9534c1c2565f60eb66585b9f72fb8b679', licence='Apache-2.0')


def module(rel, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def sha(rel):
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', required=True)
    a = ap.parse_args()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    assert not any(work.iterdir()) and ROOT not in work.resolve().parents, 'the work directory must be empty and outside the project'
    for rel in (DESIGN, RECORD):
        assert not (ROOT / rel).exists(), f'{rel} exists'
    hub, rec = module(ANALYSIS, 'hub'), module(RECOMPUTE, 'rec')
    meta = json.loads((ROOT / METADATA).read_text(encoding='utf-8'))

    # the two scripts state the same design
    assert {k: (v['exposed'], v['control']) for k, v in hub.CONTRASTS.items()} == {k: (v[0], v[1]) for k, v in rec.K.items()}
    assert {t: c for t, (m, c) in hub.TASKS.items()} == rec.N and {t: m for t, (m, c) in hub.TASKS.items()} == {t: rec.METRIC.get(t, 'acc') for t in rec.N}
    assert hub.CROSS == rec.OTHER_FORMAT and set(hub.PAIRED) == set(rec.PAIR_ROWS) and hub.PARAPHRASED == rec.PARA and hub.STANDARDS == rec.STD
    assert hub.PLACEBO_PAIR == (rec.C1, rec.C2) and hub.EXPOSED_PAIR == (rec.E1, rec.E2)
    # the numbers of items are those of the files of unique items
    for task, (metric, counts) in hub.TASKS.items():
        key = 'testset_' + task.replace('winogrande_', 'winogrande-')
        assert {int(k): v for k, v in meta['levels'][key].items()} == counts, task
    for ds in ('testset_winogrande-infill', 'testset_winogrande-mcq'):
        w = meta['winogrande'][ds]
        assert w['paired_examples_that_are_rows'] == 0 and w['rows_with_even_index_and_pair_at_next_index'] == w['rows'] == w['pairs_with_different_answers'] == 8001

    # tests on synthetic tables, and the independent recomputation of their results
    t = subprocess.run([sys.executable, '-B', str(ROOT / TEST), '--work', str(work)], capture_output=True, text=True)
    assert t.returncode == 0 and t.stdout.strip().endswith('all tests passed'), t.stdout + t.stderr
    recomputed = {}
    for tag in ('fraction', 'percent', 'double', 'scramble'):
        out = work / f'RECOMPUTATION_{tag}.json'
        r = subprocess.run([sys.executable, '-B', str(ROOT / RECOMPUTE), '--table', str(work / f'table_{tag}.csv'), '--result', str(work / f'RESULT_{tag}.json'), '--out', str(out)],
                           capture_output=True, text=True)
        x = json.loads(out.read_text())
        assert r.returncode == 0 and x['agree'], (tag, r.stdout, r.stderr)
        recomputed[tag] = dict(values_compared=x['values_compared'], largest_difference=x['largest_difference'], ratios=x['ratios_recomputed'])

    words = module('release/check_registered_words_v02.py', 'words')
    for rel in (TEXT_EN, TEXT_ZH, ANALYSIS, TEST, RECOMPUTE, METADATA_SCRIPT, METADATA, FEASIBILITY, SELF):
        assert words.first_hit((ROOT / rel).read_text(encoding='utf-8')) is None, rel

    design = dict(
        id='hubble_table_reanalysis_design_v01', status='fixed_before_any_value_of_the_table_was_read',
        text=dict(english=TEXT_EN, english_sha256=sha(TEXT_EN), working_text_chinese=TEXT_ZH, working_text_sha256=sha(TEXT_ZH)),
        table=TABLE, test_sets=meta['files'], models_in_table=22, model_name=dict(prefix=hub.PFX, suffix=hub.SFX),
        contrasts=hub.CONTRASTS, placebo_pair=list(hub.PLACEBO_PAIR), exposed_pair=list(hub.EXPOSED_PAIR), paraphrased=hub.PARAPHRASED, standard_models_of_X1=hub.STANDARDS,
        tasks={t: dict(metric=m, items_per_level={str(k): v for k, v in c.items()}) for t, (m, c) in hub.TASKS.items()},
        paired_rows={t: t + '_paired' for t in hub.PAIRED}, cross_format_rows=hub.CROSS,
        pooled_levels=dict(all='every level of at least 1, weighted by the numbers of items', high='levels 64 and 256 (level 256 for ELLie and MUNCH)'),
        sign_convention='Y = minus the official metric in points; reported as changes in accuracy, positive = better; the ratios lambda and the recovered share are unchanged',
        quantities=dict(g='P(d) - S(d)', s_far='P(0) - S(0)', s_pair='P_pair(d) - S_pair(d)', b_far='S(d) - S(0)', b_pair='S(d) - S_pair(d)', G_far='P(d) - P(0)',
                        G_pair='P(d) - P_pair(d)', G_star='[P(d) - P_pair(d)] - [P(0) - P_pair(0)]', lambda_far='s_far / g(d)', lambda_sib='s_pair(d) / g(d)',
                        recovered_share='G / g', inflation='mean of P - S over all items of the test set', lambda_format='[P_x(d) - S_x(d)] / g(d)',
                        lambda_paraphrase='[P_para(d) - S(d)] / g_MMLU(d)'),
        rules=dict(ratio_min_gain_points=hub.MIN_GAIN, ratio_min_gain_in_standard_errors=hub.MIN_SE, imprecise_below_standard_errors=hub.PRECISE_SE,
                   run_scale='root mean square of the differences of the placebo pair and of the exposed pair over all items of a row',
                   exceeds_run_difference=f'abs(effect) > {hub.RUN_FACTOR} * sqrt(delta_run^2 + SE^2)', interval_draws=hub.DRAWS, seed=hub.SEED,
                   standard_error_of_a_difference='independent value sqrt(se1^2 + se2^2), with the bounds from the margins for one control model',
                   control_of_two_models='mean of the two, with the mean of their standard errors'),
        opening_checks=dict(units='a metric whose largest value is at most 1 is a fraction and is multiplied by 100', p_range=[hub.P_LO, hub.P_HI], sem_tolerance=hub.SEM_TOL,
                            consistent_share=hub.SHARE_OK, implied_items_spread=hub.COUNT_SPREAD,
                            outcomes=['confirmed', 'another number of items: the task is set aside', 'not an item-level standard error: standard errors computed from p and n',
                                      'no cell in the range of the check: as the third outcome']),
        check_X1='abs(b_far(d)) <= 2 standard errors in at least 90% of the cells of the five standard models, the eight ordinary rows and the levels of at least 1 (descriptive)',
        readings=['R1 two comparisons of an audit for WinoGrande', 'R2 ELLie', 'R3 other test sets', 'R4 other format and paraphrase', 'R5 difference between runs',
                  'R6 benchmark-wide change', 'R7 differences between scales (description)'],
        not_used=['the six models with insertions in one part of training', 'the rows of the copyright and privacy domains'],
        scripts=dict(analysis=ANALYSIS, test=TEST, independent_recomputation=RECOMPUTE, metadata_check=METADATA_SCRIPT, freeze=SELF))
    (ROOT / DESIGN).write_text(json.dumps(design, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    assert words.first_hit((ROOT / DESIGN).read_text(encoding='utf-8')) is None
    record = dict(
        id='hubble_table_reanalysis_freeze_record_v01', frozen_utc=datetime.now(timezone.utc).isoformat(), status=design['status'],
        statement=('At this time no value of the columns mean and sem of the table had been read for this study, the figures of the appendix of the paper had not been read, '
                   'and no model had been run. Read before: the text of the paper, the lists and licences of models and datasets, the metadata of the items, the evaluation '
                   'tasks, the code cells of the plotting notebook, and the column names of the table with its tasks, models, levels and metrics. The table is opened after the '
                   'registration of this design.'),
        design=DESIGN, design_sha256=sha(DESIGN), table=TABLE,
        files={rel: sha(rel) for rel in (TEXT_EN, TEXT_ZH, ANALYSIS, TEST, RECOMPUTE, METADATA_SCRIPT, METADATA, FEASIBILITY, SELF)},
        tests=dict(synthetic_tables=t.stdout.strip().split('\n'), independent_recomputation_of_the_synthetic_results=recomputed, python=sys.version.split()[0]))
    (ROOT / RECORD).write_text(json.dumps(record, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(record['frozen_utc'], 'design', record['design_sha256'][:16], 'record', sha(RECORD)[:16])
    print(json.dumps(record['tests'], indent=1)[:900])


if __name__ == '__main__':
    main()
