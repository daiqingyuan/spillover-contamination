#!/usr/bin/env python3
"""Builds the package of the twenty-fourth addendum to https://osf.io/f8up7: the design, the code and the frozen materials of
the comparison of Hubble models after deletion (17 further public models, margin rules tested on held-out models),
registered before any of these models is evaluated.

Writes osf_addendum_hubble_comparison_eval_v02/: the archive to upload, README.md (uploaded beside it), the text for the OSF
form and MANIFEST.json. The bundle that the notebooks read is uploaded beside the archive as the file itself, from dist/. The
archive holds every file that the freeze manifest lists, at the path it lists, except the bundle and the files that the
bundle holds with their SHA-256; the design and the lock file are in it as well. Every file is written once. With --check the
script runs every check, prints the texts and writes nothing. Version 2 of the package replaces version 1, built on 2026-12-19
and never uploaded, in one phrase of the data access statement: no per-item output of the 17 models has been produced.

Standard library only.   python3 -I -B scripts/build_osf_addendum_hubble_comparison_eval_v02.py [--check]
"""
import sys

sys.dont_write_bytecode = True
import ast, hashlib, importlib.util, json, re, types, zipfile  # noqa: E401,E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / 'osf_addendum_hubble_comparison_eval_v02'
ZIP = FOLDER / 'Hubble_comparison_eval_addendum_v02.zip'
SELF = 'scripts/build_osf_addendum_hubble_comparison_eval_v02.py'
PREVIOUS_BUILDER = 'scripts/build_osf_addendum_hubble_standard_control_eval_v01.py'
PREVIOUS_RECORD = 'protocol/hubble_standard_control_eval_registration_record_v01.json'
FREEZE = 'protocol/HUBBLE_COMPARISON_EVAL_FREEZE_MANIFEST_v01.json'
FREEZE_SHA256 = 'bb6d125c10bce491e5fff14032ffafc45f4e0b5af83db5ff130f93e812249fd1'
REGISTERED_FREEZE = 'protocol/HUBBLE_STANDARD_CONTROL_EVAL_FREEZE_MANIFEST_v02.json'
REGISTERED_BUNDLE = 'dist/pretraining_exposure_hubble_eval_v02.zip'
REGISTERED_DESIGN = 'protocol/HUBBLE_STANDARD_CONTROL_EVAL_DESIGN_v04_en.md'
PREP = 'evidence/hubble_comparison_v01_preparation'
COLAB = PREP + '/colab_self_check_v01'
COLAB_RUN = 'hubble_comparison_self_check_20261219T003821_446648Z_35e8'
WIKI_REPORT = PREP + '/wiki_tests/WIKI_TESTS_REPORT.json'
HUBBLE_COMMIT = 'f9abf4b7cf75eef99053f9325a94ca1d20628d74'
TABLE_DIR = f'data/hubble_table_reanalysis_v01/raw/github/allegro-lab__hubble/{HUBBLE_COMMIT}'
LICENSE = TABLE_DIR + '/LICENSE'
LICENSE_BLOB = '261eeb9e9f8b2b4b0d119366dda99c6fd7d35c64'
TABLE_BLOB = '6571a1492290032f06e312d99cb64fa7b39a3865'
TASK_DIR = 'data/hubble_eval_v01/task_config/hubble-lm-eval-tasks'
TASK_RECORD = 'data/hubble_eval_v01/TASK_CONFIG_RECORD.json'
TASK_CONFIGS = 'data/hubble_eval_v01/mapping/TASK_CONFIGS.json'
EARLIER = ('dyg8e', 'hkcs6', 'gfn5z', 'twqfg', '2pk5x', 'fgmcu', 'suy6g', 'bm6k2', 'btqaw', '2eqj4', '9e4ng', 'y42m7', '5dcxg', 'urhs2', 'sqxjg', 'vsk3w',
           'ej7da', 'x5wv8', 'bmzn6', 'x5uw2', 'p9rxs', 'c457r', 'c9y82')
TITLE = ('Addendum to registration osf.io/f8up7: Hubble models compared after deletion, with margin rules tested prospectively on held-out models; '
         'design, code and frozen materials registered before any of the 17 models was evaluated')
NOTEBOOK_ROLES = {
    '103': 'the self-check notebook',
    '104': 'the evaluation notebook of batch 1, the 13 models of 1B parameters; only the registration address is filled in at run time',
    '105': 'the evaluation notebook of batch 2, the four models of 8B parameters; only the registration address is filled in at run time',
}
OUTSIDE_ROLES = {
    'scripts/hubble_comparison_build_bundle_v01.py': 'the script that built the bundle, the notebooks and the freeze manifest',
    'scripts/hubble_comparison_fetch_refs_v02.py': 'the script that wrote the records of the Hugging Face API',
    'scripts/wiki_model_comparison_v01.py': 'the Wikipedia comparison of section 12, run once after registration on the stored predictions',
    'scripts/test_wiki_model_comparison_v01.py': 'the tests of the Wikipedia comparison',
}
PREP_ROLES = {
    PREP + '/hf_model_refs/': 'a record of the Hugging Face API of 2026-12-18 for one model: its refs, its file tree at the pinned commit or at main',
    PREP + '/wiki_tests/': 'the report of the tests of the Wikipedia comparison, run on the project machine with the station predictions on 2026-12-19',
    COLAB + '/': 'a record of the self-check in Colab on 2026-12-19, copied unchanged from the storage of the notebook',
}
TOKEN = re.compile(r'hf_[A-Za-z0-9]{20,}')
HOME = '/' + 'home' + '/'


def sha(rel):
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def git_blob(b):
    return hashlib.sha1(b'blob %d\0' % len(b) + b).hexdigest()


def colab_path(*parts):
    return '/'.join((COLAB,) + parts)


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def constant(rel, name):
    """A literal constant of a script, read without running the script."""
    for node in ast.parse((ROOT / rel).read_text(encoding='utf-8')).body:
        if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(name)


def third_party(zip_path):
    """The bytes of the third-party files of a bundle: the public table and the copied task directories."""
    with zipfile.ZipFile(ROOT / zip_path) as z:
        return {n.split('/', 1)[1]: z.read(n) for n in z.namelist()
                if n.endswith(f'allegro-lab__hubble/{HUBBLE_COMMIT}/plotting_data/testset.csv') or '/hubble-lm-eval-tasks/' in n}


def members_of(m):
    """(path, role) of every archive member, in a fixed order; a file listed in two groups keeps its first role."""
    out = [(FREEZE, 'the freeze manifest: the SHA-256 of every frozen file and the pins of the 17 models'),
           (m['design']['path'], 'the design, the registered text'),
           (m['design_reading_copy']['path'], 'the Chinese reading copy of the design'),
           (m['lock_file']['path'], 'the lock file of the environment, that of the twenty-third addendum')]
    out += [(f, NOTEBOOK_ROLES[Path(f).name[:3]]) for f in m['notebooks']]
    out += [(f, OUTSIDE_ROLES[f]) for f in m['scripts_outside_the_notebooks']]
    for f in m['registered_materials_used_unchanged']:
        out.append((f, 'a material of the twenty-third addendum (https://osf.io/c9y82), used unchanged: its design, freeze manifest or bundle'
                    if f in (REGISTERED_DESIGN, REGISTERED_FREEZE, REGISTERED_BUNDLE) else
                    'a material of the frozen reading of the Wikipedia main grid (section 12), used unchanged: the reading, a module, its freeze '
                    'record, the cross-family record or a session record'))
    out += [(f, 'the summary of the records of the Hugging Face API of section 2.2') for f in m['api_records']]
    out += [(f, 'a material of phase A that the design refers to') for f in m['phase_a']]
    out += [(f, 'a file that sections 2.3 and 8 of the design cite') for f in m['references']]
    for f in m['preparation_records']:
        out.append((f, next(r for p, r in PREP_ROLES.items() if f.startswith(p))))
    out += [(LICENSE, f'the licence of github.com/allegro-lab/hubble at commit {HUBBLE_COMMIT} (Apache License 2.0)'),
            (SELF, 'the script that built this package')]
    seen, members = set(), []
    for p, r in out:
        if p not in seen:
            seen.add(p)
            members.append((p, r))
    return members


def paragraphs(m, report, wiki):
    bundle = m['bundle']
    by_name = {c['check']: c for c in report['checks']}
    gpu = by_name['gpu']['detail']['name']
    tests = {k: by_name['simulation_tests_' + k]['detail']['tests'] for k in ('runner', 'analysis', 'driver')}
    cap = by_name['capacity_pass_8b_random_tokens']['detail']
    n_checks = len(report['required_checks'])
    return [
        ('When the inserted items are deleted from a benchmark, a comparison of two models still compares scores that spillover has shifted. '
         'For models A and B scored on the same never-inserted items, with clean the standard model of a configuration and exposed its perturbed '
         'model, the gap after deletion is Delta_del = exposed(A) - exposed(B) = Delta_0 + (sigma_A - sigma_B), with the clean gap Delta_0 = '
         'clean(A) - clean(B) and the spillover sigma_X = exposed(X) - clean(X). An exploratory phase A read these quantities post hoc from the '
         'public Hubble table and from the item scores of the registered 1B/100B evaluation (twenty-third addendum, https://osf.io/c9y82). This '
         'design evaluates 17 further public Hubble models (arXiv:2510.19811) in the environment of that evaluation, item by item. It '
         're-analyses the 90 configuration comparisons of phase A with paired inference, checks five findings of phase A, and tests '
         'prospectively, on held-out models, three margin rules with which an evaluator who sees only gaps after deletion can declare orders of '
         'models (both models exposed, one exposed, exposure unknown); a secondary part asks how the timing of insertion changes the direct '
         'effect, the spillover and the deletion error. The replication checks, the margin rules and their thresholds were written after phase '
         'A had been read, and each states its basis.'),
        ('Models and environment. Six calibration configurations each have a perturbed (exposed) and a standard (clean) model: 1B/100B, '
         '1B/500B, 8B/100B, 8B/500B, and 1B/100B at half depth (8 layers) and double depth (32 layers); the 1B/100B pair and its item scores '
         'are those of the twenty-third addendum. Seven held-out 1B/100B models have the standard model S as clean reference: six timing '
         'models, with insertions in the windows (0, 25), (25, 50), (50, 75), (75, 100), (0, 50) and (50, 100) of training, and K5, the '
         'interference model with test-set insertions only. Each model is loaded at the commit of its tag of the largest training step '
         '(Hugging Face API, 2026-12-18), and every file is checked before evaluation: weights by SHA-256, the other files by git blob id and '
         'size. The environment and the evaluation protocol are those of the twenty-third addendum: lock file (CPython 3.12.11, 92 packages), '
         'task configuration, item mapping, lm-evaluation-harness at commit a7ca04353fe1ff967f6c5b631bc31a10a6943b23, bfloat16, batch size 32, '
         'seeds 0, 1234, 1234, 1234, completion checks, persistence and resumption. Batch 1, the 13 models of 1B parameters, needs a GPU with '
         'at least 15,000 MiB (for example an L4); batch 2, the four 8B models, an A100 (at least 39,000 MiB), where a capacity pass of an 8B '
         'model on random tokens at batch size 32 and 2,048 tokens, with the log-softmax as the harness computes it, must fit before any call. '
         'After its eight tasks, each model is compared with its rows of the public table by the environment check of the registered design; a '
         'model whose check is not passed is still evaluated and used, every result that uses it names it, and the report adds the results '
         'without such models.'),
        ('Quantities and margins. Accuracy is in points, positive = better, on six rows: popqa (exact_match), mmlu, hellaswag, piqa, '
         'winogrande_infill and winogrande_mcq (acc; for WinoGrande the 8,001 first members), with the 4,000 items of level 0 as retained items; '
         'acc_mutual_info is secondary on the four rows that list it. For a configuration X and a row, sigma_X = exposed(X) - clean(X) on the '
         'retained items, tau_X and I_X are the mean differences of its two models over levels 1 to 256 and over all items, and D_X = '
         '|sigma_X| - |I_X|. The 15 pairs of configurations on six rows give 90 comparisons with Delta_0, Delta_del and sigma_A - sigma_B, and '
         '180 one-sided gaps exposed(A) - clean(B) and clean(A) - exposed(B). Intervals come from 10,000 draws within levels with seed '
         '20261219, the item (the minimal pair for WinoGrande) as unit and the same draws for all 19 models, so every comparison is paired: '
         'percentile intervals for smooth quantities, the rectangle interval of the registered design for D. An interval [l, u] is clear when '
         'l > 0 or u < 0; with a margin B, an order is declared when l - B > 0 or u + B < 0. Margins come from the six calibration '
         'configurations only: with both models exposed, B = 3 (main) and 5.9625 (conservative, the 95th percentile of |sigma_A - sigma_B| '
         'over the 90 comparisons of phase A), with B*, the smallest B on a grid from 0 to 12 that reaches 90% evaluator coverage with no '
         'opposite declaration, reported beside them; with one exposed, B_t(r), the largest |sigma_X(r)|; with exposure unknown, B_unknown(r), '
         'the width of the range R(r) spanned by 0 and the six sigma_X(r). Replication checks R1 to R5b test five findings of phase A with '
         'paired intervals: a reversal on PIQA, the negative spillover of 8B/100B, the deletion error at 8B on winogrande_infill, compressed '
         'leads, and the positive spillover of 8B/100B on winogrande_mcq with the leads it creates. A code check first recomputes the '
         'registered 1B/100B results within 10^-9. Margins and replication checks go into a calibration file whose SHA-256 is recorded before '
         'the analysis reads any item score or environment-check value of a held-out model; until then the notebook shows the environment '
         'checks of these models only as passed or not.'),
        ('Prospective tests. C1, the core quantity, holds when at least 31 of the 36 intervals of the spillovers of the six timing models on '
         'the six rows meet R(r). Four test sets follow: P1, each timing model against each of the five other configurations, both exposed '
         '(180 comparisons; B = 3 and B_unknown); P2, the perturbed 1B/100B model and the six timing models two by two, with a clean gap of 0 '
         'by construction (126; at most 6 declared); P3, each timing model exposed against the five other configurations clean (180; B_t and '
         'B_unknown); P4, each timing model exposed against S (36; at most 1 declared). In P1 and P3 a rule is reliable and usable when '
         'evaluator coverage is at least 85%, the error rate at most 5% and the declaration rate at least 20%; reliable but too conservative '
         'when coverage and error rate hold and the declaration rate falls short; unreliable when coverage or error rate fails. Each rule is '
         'judged on its own in each set. K5, whose test is partly prospective, is reported apart: 30 comparisons both exposed and 30 with K5 '
         'exposed against the five other configurations, under the predictions of P1 and P3; 42 against the seven models that share S, at most '
         '2 declared; 6 against S, none declared. B*, 5.9625 and curves over one shared margin from 0 to 12 are reported beside the judged '
         'rules. From phase A, B_unknown is expected to fall short of the 20% declaration floor on P1 and to lie near it on P3, and B = 3 on P1 '
         'and B_t on P3 to reach it. Secondary analyses cover the timing contrasts (latest quarter minus earliest, second half minus first) of '
         'tau, sigma_X, D and lambda = sigma_X / tau; hypotheses H1 to H5 and H7 of the registered design for each new configuration; '
         'WinoGrande sibling and far spillovers and the format difference; and the held-out tests with acc_mutual_info (C1 with at least 21 of '
         '24 cells). Finally, the margins learned at the stations of phase A are applied to the six pairs of families in each design of the '
         'registered Wikipedia main grid, through its frozen reading, once after registration and without a pass or fail threshold.'),
        ('Freeze and self-check. The design (the English text is registered, with a Chinese reading copy), the scripts of this version, the '
         'registered materials they use unchanged, the materials of phase A, the records of the Hugging Face API, the cited files, the report '
         'of the Wikipedia tests, the bundle that the notebooks read and the three Colab notebooks were frozen on '
         f'{m["written_utc"][:10]} in {FREEZE} (SHA-256 {FREEZE_SHA256}). The bundle, {Path(bundle["path"]).name} (SHA-256 '
         f'{bundle["sha256"]}; {bundle["bytes"]:,} bytes), is uploaded beside the archive as built. The code was tested on simulated outputs '
         f'(runner {tests["runner"]} tests, analysis {tests["analysis"]}, notebook driver {tests["driver"]}); the Wikipedia comparison was '
         f'tested on the project machine, where it reproduced the station tables of phase A byte for byte ({wiki["tests"]} tests). On '
         f'{report["finished_utc"][:10]} the self-check notebook passed in Colab on an {gpu} with this bundle, {n_checks} of {n_checks} '
         'required checks: environment and GPU, the three test suites, the dummy model of the harness through the runner on every item of the '
         'eight tasks against the frozen mapping, the 17 models downloaded at their commits, checked file by file and loaded on the meta device '
         'with the layers and head dimensions of their architectures (no computation with any weight), a format check with four untrained '
         'two-layer models, and the capacity pass of batch 2, which fitted with a peak of '
         f'{cap["peak_memory_mib"]:,} of {cap["gpu_memory_mib"]:,} MiB. None of the 17 models has been evaluated for this project. After '
         'this registration, notebooks 104 and 105 start only with its address and the passed self-check of the same bundle; the frozen '
         'analysis runs once all 136 model-task pairs are complete, and every result is reported with its numbers, whichever way it comes out.'),
    ]


def main():
    check_only = sys.argv[1:] == ['--check']
    assert sys.argv[1:] in ([], ['--check']), 'usage: [--check]'
    assert not FOLDER.exists(), f'{FOLDER.name} exists'
    words = load('check_registered_words_v02', 'release/check_registered_words_v02.py')
    freeze_words = load('check_hubble_eval_freeze_words_v01', 'release/check_hubble_eval_freeze_words_v01.py')
    assert sha(FREEZE) == FREEZE_SHA256, 'the freeze manifest is not the frozen one'
    m = json.loads((ROOT / FREEZE).read_text(encoding='utf-8'))
    reg = json.loads((ROOT / REGISTERED_FREEZE).read_text(encoding='utf-8'))
    bundle = m['bundle']
    listed = {m[k]['path']: m[k]['sha256'] for k in ('design', 'design_reading_copy', 'lock_file', 'bundle')}
    for k in ('bundle_files', 'notebooks', 'scripts_outside_the_notebooks', 'registered_materials_used_unchanged', 'api_records', 'phase_a',
              'references', 'preparation_records'):
        listed.update(m[k])
    assert all(sha(rel) == h for rel, h in listed.items()), 'a frozen file has changed'
    assert (ROOT / bundle['path']).stat().st_size == bundle['bytes'], 'the size of the bundle'
    with zipfile.ZipFile(ROOT / bundle['path']) as z:
        names = z.namelist()
        assert json.loads(z.read('Pretraining_Exposure_Audit/SOURCE_CHECKSUMS.json')) == m['bundle_files'], 'the bundle and the manifest differ'
        assert sorted(names) == sorted(['Pretraining_Exposure_Audit/SOURCE_CHECKSUMS.json'] + ['Pretraining_Exposure_Audit/' + f for f in m['bundle_files']])
        assert len(names) == bundle['files']
        assert all(hashlib.sha256(z.read('Pretraining_Exposure_Audit/' + f)).hexdigest() == h for f, h in m['bundle_files'].items()), 'a bundle member differs'
    assert all(bundle['sha256'] in (ROOT / rel).read_text(encoding='utf-8') for rel in m['notebooks']), 'a notebook without the bundle pin'
    # the registered evaluation that this design builds on
    assert m['lock_file'] == reg['lock_file'], 'the lock file is not that of the twenty-third addendum'
    assert m['registered_materials_used_unchanged'][REGISTERED_BUNDLE] == reg['bundle']['sha256'], 'the registered bundle'
    prev = json.loads((ROOT / PREVIOUS_RECORD).read_text(encoding='utf-8'))
    assert prev['registration_url'] == 'https://osf.io/' + EARLIER[-1] and prev['freeze_manifest']['sha256'] == sha(REGISTERED_FREEZE)
    assert EARLIER[:-1] == constant(PREVIOUS_BUILDER, 'EARLIER') and len(set(EARLIER)) == 23, 'the earlier addenda'
    # third-party files: the same copies as in the registered bundle
    tp, tp_reg = third_party(bundle['path']), third_party(REGISTERED_BUNDLE)
    record = json.loads((ROOT / TASK_RECORD).read_text(encoding='utf-8'))
    changed = sorted(f for f, e in record['files'].items() if e['original_sha256'] != e['copy_sha256'])
    assert tp == tp_reg and len(tp) == 1 + len(record['files']) == 18 and len(changed) == 8, 'the third-party files of the bundles'
    assert git_blob(tp[TABLE_DIR + '/plotting_data/testset.csv']) == TABLE_BLOB, 'the table copy in the bundle'
    assert all(hashlib.sha256(tp[f'{TASK_DIR}/{f}']).hexdigest() == e['copy_sha256'] for f, e in record['files'].items())
    for f in changed:  # each changed file is its original with one added line
        lines = tp[f'{TASK_DIR}/{f}'].decode('utf-8').splitlines(keepends=True)
        added = [i for i, x in enumerate(lines) if x.strip().startswith('revision:') and i > 0 and lines[i - 1].strip() == 'dataset_kwargs:']
        assert len(added) == 1 and git_blob(''.join(lines[:added[0]] + lines[added[0] + 1:]).encode('utf-8')) == record['files'][f]['git_blob'], f
    assert git_blob((ROOT / LICENSE).read_bytes()) == LICENSE_BLOB, 'the licence file is not the one of the pinned commit'
    # the gate of the evaluation notebooks, run on the records of the self-check in Colab
    sys.path.insert(0, str(ROOT / 'scripts'))
    driver = __import__('hubble_comparison_colab_v01')
    gate = driver.read_self_check(types.SimpleNamespace(base=ROOT / COLAB, bundle_sha256=bundle['sha256']))
    assert gate['marker']['run_id'] == COLAB_RUN and gate['report_checks'] == len(driver.REQUIRED_CHECKS)
    assert sorted(p.name for p in (ROOT / COLAB / 'sessions').iterdir()) == [COLAB_RUN], 'one self-check session'
    report = json.loads((ROOT / colab_path('sessions', COLAB_RUN, 'SELF_CHECK_REPORT.json')).read_text(encoding='utf-8'))
    by_name = {c['check']: c for c in report['checks']}
    assert report['passed'] is True and report['hubble_models_evaluated'] is False and report['bundle_sha256'] == bundle['sha256']
    assert by_name['capacity_pass_8b_random_tokens']['detail']['fits'] is True
    assert by_name['hugging_face_token']['detail']['permission'] == 'read'
    assert all(by_name[f'model_{k}_pinned_files_and_structure']['detail']['structure']['forward_pass_run'] is False for k in m['models'])
    wiki = json.loads((ROOT / WIKI_REPORT).read_text(encoding='utf-8'))
    assert wiki['stations'] is True and wiki['failed'] == 0 and wiki['tests'] == len(wiki['results']) and all(r['passed'] for r in wiki['results'])
    assert 'test_station_tables_reproduced' in {r['test'] for r in wiki['results']}
    assert (wiki['script_sha256'], wiki['test_sha256']) == (m['scripts_outside_the_notebooks']['scripts/wiki_model_comparison_v01.py'],
                                                           m['scripts_outside_the_notebooks']['scripts/test_wiki_model_comparison_v01.py'])
    # the members: every listed file but the bundle and its files, with the design and the lock file, the licence and this script
    members = members_of(m)
    member_paths = {p for p, _ in members}
    in_archive = sorted(set(m['bundle_files']) & member_paths)
    assert in_archive == sorted([m['design']['path'], m['lock_file']['path']])
    assert member_paths == (set(listed) - set(m['bundle_files']) - {bundle['path']}) | set(in_archive) | {FREEZE, LICENSE, SELF}
    texts_checked, used = 0, []
    for rel in [p for p, _ in members] + [bundle['path']]:
        for name, text in freeze_words.texts(rel, (ROOT / rel).read_bytes()):
            if text is not None:
                bad, u = freeze_words.check(name, text)
                assert not bad, (name, bad[:3])
                assert not TOKEN.search(text) and HOME not in text, name
                texts_checked += 1
                used += u
    par = paragraphs(m, report, wiki)
    body = [par[0]] + [x.split('. ', 1)[1] for x in par[1:]]  # the README has headings; the summary keeps the run-in heads
    links = ', '.join(f'https://osf.io/{x}' for x in EARLIER[:-1]) + f' and, as the twenty-third, https://osf.io/{EARLIER[-1]}'
    description = (f'Twenty-fourth addendum to registration https://osf.io/f8up7 of this project. Earlier addenda, in this order: {links}. It '
                   'registers, before any of the models is evaluated, the design, the code and the frozen materials of an evaluation of 17 '
                   'further public Hubble models (arXiv:2510.19811) in the environment of the twenty-third addendum. Item by item and with paired '
                   'resampling intervals, it re-analyses comparisons of models after the inserted items are deleted, checks five findings read '
                   'post hoc from the public table, and tests prospectively, on held-out models, three margin rules with which an evaluator who '
                   'sees only gaps after deletion can declare orders of models.')
    member_rows = [dict(path=rel, role=role, bytes=(ROOT / rel).stat().st_size, sha256=sha(rel)) for rel, role in members]
    by_role = {}
    for r in member_rows:
        by_role.setdefault(r['role'], []).append(r)
    key_paths = [FREEZE, m['design']['path'], m['design_reading_copy']['path']] + list(m['notebooks']) + [
        colab_path(f'SELF_CHECK_PASSED_{bundle["sha256"][:16]}.json'), colab_path('sessions', COLAB_RUN, 'SELF_CHECK_REPORT.json'), WIKI_REPORT,
        LICENSE, SELF]
    rows_by_path = {r['path']: r for r in member_rows}
    key = [(bundle['path'], 'the bundle that the notebooks read, uploaded beside the archive as built', bundle['sha256'])] + [
        (p, rows_by_path[p]['role'], rows_by_path[p]['sha256']) for p in key_paths]
    n_bundle = len(m['bundle_files'])
    files_note = (f'Uploaded: {ZIP.name} (the archive), this README and {Path(bundle["path"]).name} (the bundle). The archive holds every file '
                  f'that the freeze manifest lists, at the path it lists, except the bundle, uploaded beside it, and {n_bundle - len(in_archive)} '
                  f'of the {n_bundle} files that the bundle holds with their SHA-256 in SOURCE_CHECKSUMS.json (equal to bundle_files of the '
                  'freeze manifest); the other two, the design and the lock file, are in the archive as well. The freeze manifest gives the '
                  'SHA-256 of every frozen file and the pinned commits and files of the 17 models. The lock file is that of the twenty-third '
                  'addendum, with the file name and the header of its draft of 2026-12-17.')
    third = (f'Third-party files. The bundle uploaded beside the archive, like the bundle of the twenty-third addendum in the archive, holds an '
             f'unchanged copy of plotting_data/testset.csv of github.com/allegro-lab/hubble at commit {HUBBLE_COMMIT} (git blob {TABLE_BLOB}), '
             f'under {TABLE_DIR}/, and the {len(record["files"])} files of the five task directories of hubble-lm-eval-tasks at the same '
             f'commit, under {TASK_DIR}/. For this project one line, revision: "<dataset revision>", was added directly under dataset_kwargs '
             f'in each of the {len(changed)} task files {", ".join(changed)}; the other files are unchanged, and {TASK_RECORD} gives the git '
             f'blob id and the SHA-256 of every original and copied file. {TASK_CONFIGS} holds these task configurations as the harness reports '
             'them, with the source of the functions of utils.py. These files remain under the Apache License 2.0 of that repository, whatever '
             f'licence this registration carries; its LICENSE at that commit is in the archive at {LICENSE} (git blob {LICENSE_BLOB}) and '
             'applies also to the copies in the bundles. The notebooks download the test sets and the models at their pinned revisions.')
    readme = ([f'# Twenty-fourth addendum to registration https://osf.io/f8up7: Hubble models compared after deletion',
               '', body[0], '', '## Models and environment', '', body[1], '', '## Quantities and margins', '', body[2], '',
               '## Prospective tests', '', body[3], '', '## Freeze and self-check', '', body[4], '', '## Files', '', files_note, '',
               '| File | Content | SHA-256 |', '|---|---|---|'] + [f'| {p} | {r} | {h} |' for p, r, h in key] + [
               '', '| Files in the archive | Number |', '|---|---|'] + [f'| {role} | {len(rows)} |' for role, rows in by_role.items()] + [
               f'| all members | {len(member_rows)} |', '', third, ''])
    form = ['# Text for the OSF form (copy and paste)', '', '## Registration title', TITLE, '', '## Registration description', description, '',
            '## Open-Ended Registration: Summary', '\n\n'.join(par), '', '## Metadata',
            '- Subjects: Physical Sciences and Mathematics > Computer Sciences > Artificial Intelligence and Robotics; Physical Sciences and Mathematics > Statistics and Probability',
            '- License: CC-By Attribution 4.0 International',
            '- Tags: language models; benchmark contamination; pretraining exposure; spillover; model comparison; preregistration',
            '- Data access statement: Authors have observed the data, but have not performed the proposed analyses (the public table and the item '
            'scores of the twenty-third addendum have been read; no per-item output of the 17 models has been produced for this project)',
            '- Registration type: Open-Ended Registration; embargo until 2028-11-30, as the earlier addenda', '']
    texts = {'README.md': '\n'.join(readme), 'OSF_ADDENDUM_TEXT_en.md': '\n'.join(form)}
    for name, text in texts.items():
        assert words.first_hit(text) is None, (name, words.first_hit(text))
        assert not TOKEN.search(text) and HOME not in text, name
    summary = '\n\n'.join(par)
    lengths = dict(title=len(TITLE), description=len(description), summary=len(summary))
    if check_only:
        print(texts['OSF_ADDENDUM_TEXT_en.md'])
        print('README files part:\n' + '\n'.join(readme[readme.index('## Files'):]))
        print('lengths', lengths, '| members', len(member_rows), '| texts checked', texts_checked, '| exceptions used', len(used))
        return
    FOLDER.mkdir()
    with zipfile.ZipFile(ZIP, 'w', zipfile.ZIP_DEFLATED) as z:
        for rel, _ in members:
            info = zipfile.ZipInfo(rel, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type, info.external_attr = zipfile.ZIP_DEFLATED, 0o644 << 16
            z.writestr(info, (ROOT / rel).read_bytes())
    with zipfile.ZipFile(ZIP) as z:
        assert z.testzip() is None and [i.filename for i in z.infolist()] == [rel for rel, _ in members]
        assert all(hashlib.sha256(z.read(r['path'])).hexdigest() == r['sha256'] for r in member_rows), 'read-back of the archive differs'
    zip_sha = hashlib.sha256(ZIP.read_bytes()).hexdigest()
    for name, text in texts.items():
        (FOLDER / name).write_text(text, encoding='utf-8')
    manifest = dict(addendum='twenty-fourth', title=TITLE, description=description, summary_paragraphs=len(par),
                    zip=dict(name=ZIP.name, bytes=ZIP.stat().st_size, sha256=zip_sha, members=member_rows),
                    bundle_uploaded_beside=dict(path=bundle['path'], bytes=bundle['bytes'], sha256=bundle['sha256']),
                    texts_sha256={n: hashlib.sha256((FOLDER / n).read_bytes()).hexdigest() for n in texts},
                    text_sha256=dict(title=hashlib.sha256(TITLE.encode()).hexdigest(), description=hashlib.sha256(description.encode()).hexdigest(),
                                     summary=hashlib.sha256(summary.encode()).hexdigest()),
                    lengths=lengths, freeze_manifest=dict(path=FREEZE, sha256=FREEZE_SHA256),
                    colab_self_check=dict(run=COLAB_RUN, marker_sha256=sha(colab_path(f'SELF_CHECK_PASSED_{bundle["sha256"][:16]}.json')),
                                          report_sha256=gate['marker']['report_sha256']),
                    word_check=dict(word_list='release/check_registered_words_v02.py', texts_checked=texts_checked, exceptions_used=used))
    (FOLDER / 'MANIFEST.json').write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(ZIP.name, zip_sha, ZIP.stat().st_size, 'bytes,', len(member_rows), 'members; README',
          manifest['texts_sha256']['README.md'][:16], (FOLDER / 'README.md').stat().st_size, 'bytes')
    print('lengths', lengths, '| texts checked', texts_checked, '| exceptions used', len(used))


if __name__ == '__main__':
    main()
