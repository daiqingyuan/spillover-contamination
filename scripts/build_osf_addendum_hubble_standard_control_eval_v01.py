#!/usr/bin/env python3
"""Builds the package of the twenty-third addendum to https://osf.io/f8up7: the design, the code and the frozen materials of
the evaluation of the public Hubble 1B/100B models with their standard control, registered before any model is evaluated.

Writes osf_addendum_hubble_standard_control_eval_v01/: the archive to upload, README.md (uploaded beside it), the text for
the OSF form and MANIFEST.json. The bundle that the notebooks read is uploaded beside the archive as the file itself, from
dist/. The archive holds every file that the freeze manifest lists, except the bundle and the files that the bundle holds
with their SHA-256. Every file is written once.

Standard library only.   python3 -I -B scripts/build_osf_addendum_hubble_standard_control_eval_v01.py
"""
import sys

sys.dont_write_bytecode = True
import ast, hashlib, importlib.util, json, re, types, zipfile  # noqa: E401,E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / 'osf_addendum_hubble_standard_control_eval_v01'
ZIP = FOLDER / 'Hubble_standard_control_eval_addendum_v01.zip'
SELF = 'scripts/build_osf_addendum_hubble_standard_control_eval_v01.py'
PREVIOUS_BUILDER = 'scripts/build_osf_addendum_hubble_table_reanalysis_v01.py'
FREEZE = 'protocol/HUBBLE_STANDARD_CONTROL_EVAL_FREEZE_MANIFEST_v02.json'
FREEZE_SHA256 = '2995333af96099460a870a5afb161b645a10e71dbcb65a166aed8b2c53b69e63'
COLAB = 'evidence/hubble_eval_v01_preparation/colab_self_check_v02'
COLAB_RUN = 'hubble_eval_self_check_20261218T033514_682105Z_8873'
COLAB_FIRST_RUN = 'hubble_eval_self_check_20261218T032947_004657Z_aa48'
HUBBLE_COMMIT = 'f9abf4b7cf75eef99053f9325a94ca1d20628d74'
TABLE_DIR = f'data/hubble_table_reanalysis_v01/raw/github/allegro-lab__hubble/{HUBBLE_COMMIT}'
LICENSE = TABLE_DIR + '/LICENSE'
LICENSE_BLOB = '261eeb9e9f8b2b4b0d119366dda99c6fd7d35c64'
TABLE_BLOB = '6571a1492290032f06e312d99cb64fa7b39a3865'
TASK_DIR = 'data/hubble_eval_v01/task_config/hubble-lm-eval-tasks'
TASK_RECORD = 'data/hubble_eval_v01/TASK_CONFIG_RECORD.json'
TASK_CONFIGS = 'data/hubble_eval_v01/mapping/TASK_CONFIGS.json'
EARLIER = ('dyg8e', 'hkcs6', 'gfn5z', 'twqfg', '2pk5x', 'fgmcu', 'suy6g', 'bm6k2', 'btqaw', '2eqj4', '9e4ng', 'y42m7', '5dcxg', 'urhs2', 'sqxjg', 'vsk3w',
           'ej7da', 'x5wv8', 'bmzn6', 'x5uw2', 'p9rxs', 'c457r')
TITLE = ('Addendum to registration osf.io/f8up7: the public Hubble 1B/100B models evaluated item by item with their standard control; design, code and frozen '
         'materials registered before any model was evaluated')
PREP_ROLES = {
    'evidence/hubble_eval_v01_preparation/hf_model_refs/': 'record of the Hugging Face API: tags and commits of the four models on 2026-12-17',
    'evidence/hubble_eval_v01_preparation/local_self_check_v02/': 'record of the self-check without a GPU on Linux x86_64 on 2026-12-18',
    COLAB + '/README.json': 'description of the records of the self-check in Colab',
    COLAB + '/': 'record of the self-check in Colab on 2026-12-18, copied unchanged from the storage of the notebook',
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
    """(path, role) of every archive member, in a fixed order."""
    out = [(FREEZE, 'the freeze manifest: the SHA-256 of every frozen file'),
           (m['design']['path'], 'the design, the registered text'),
           (m['design_reading_copy']['path'], 'the Chinese reading copy of the design'),
           (m['lock_file']['path'], 'the lock file of the environment'),
           ('notebooks/101_colab_hubble_eval_self_check_v02.ipynb', 'the self-check notebook'),
           ('notebooks/102_colab_hubble_eval_evaluate_v02.ipynb', 'the evaluation notebook; only the registration address is filled in at run time'),
           (m['builder']['path'], 'the script that built the bundle, the notebooks and the freeze manifest')]
    out += [(f, 'a script that produced the frozen task configuration and item mapping on 2026-12-17') for f in m['data_generation']['files']]
    out += [(f, 'a document that the design refers to') for f in m['references']]
    out += [(f, 'a material of design v03, replaced by this version and kept unchanged') for f in m['superseded']['files']]
    for f in m['preparation_records']:
        out.append((f, next(r for p, r in PREP_ROLES.items() if f == p or (p.endswith('/') and f.startswith(p)))))
    out += [(LICENSE, f'the licence of github.com/allegro-lab/hubble at commit {HUBBLE_COMMIT} (Apache License 2.0)'),
            (SELF, 'the script that built this package')]
    assert len({p for p, _ in out}) == len(out), 'a member is listed twice'
    return out


def paragraphs(m, report):
    bundle = m['bundle']
    by_name = {c['check']: c for c in report['checks']}
    gpu = by_name['gpu']['detail']['name']
    tests = {k: by_name['simulation_tests_' + k]['detail']['tests'] for k in ('runner', 'analysis', 'driver')}
    return [
        ('The re-analysis of the public Hubble evaluation table (twenty-second addendum, https://osf.io/c457r) compares every perturbed model with a control. For '
         'the model with 1B parameters trained on 100B tokens the table holds no standard model, so contrast K4 uses the mean of two 1B/100B models without test-set '
         'insertions (interference_copyright and interference_privacy). In December 2026 the table was read post hoc for what deleting the inserted items does to '
         'an audit: the change on never-inserted items (sigma_X) against the change on all items (I), WinoGrande items tested in the other format and, with both '
         'members of every WinoGrande minimal pair, two deletion strategies (deleting the inserted items; deleting them together with their pair partners). The '
         '1B/100B standard model is public, and the public table does not evaluate it. This design evaluates the standard model, the perturbed model and the two '
         'interference models in one environment, item by item. It is a prospective robustness check of the post hoc readings for this configuration, with the '
         'standard model of the same configuration as control; the analyses already done stay post hoc. The hypotheses were written after the public table had '
         'been read, and each states its basis.'),
        ('Models and environment. Each model is loaded at the commit that its tag step48000 pointed to on 2026-12-17, and every file is checked before the model is '
         'evaluated: the weights by SHA-256, the six other files by git blob id and size. The environment is pinned: CPython 3.12.11, 92 packages installed from a '
         'lock file with nothing published after 2025-07-01, lm-evaluation-harness at commit a7ca04353fe1ff967f6c5b631bc31a10a6943b23 (the commit that the Hubble '
         'repository names for its results), torch 2.7.1 and transformers 4.52.4, on one GPU with compute capability 8.0 or higher. The eight tasks of '
         'hubble-lm-eval-tasks (PopQA, MMLU, HellaSwag, PIQA, and WinoGrande inserted as infill or as multiple choice, each tested in both formats) are copied from '
         f'allegro-lab/hubble at commit {HUBBLE_COMMIT} with the dataset revisions pinned, and each runs in its own call with fixed arguments (bfloat16, batch size '
         '32, seeds 0, 1234, 1234, 1234). A call counts when its outputs pass a completion check against a frozen item mapping, built beforehand with the dummy model '
         'of the harness: exit code 0, one results file and one samples file, the recorded settings, every item once with its document, prompt and target hashes and '
         'key fields, accuracies of 0 or 1, aggregates equal to the item means, and, when a read-only Hugging Face token is used, no file that holds it. Outputs are '
         'copied to persistent storage and read back by SHA-256 before a manifest marks the model-task pair complete; failed calls are retried within fixed limits '
         'and resumed in a later session, and nothing is overwritten or deleted.'),
        ('Items, quantities and uncertainty. Items are mapped to their numbers of inserted duplicates (0, 1, 4, 16, 64, 256) from the dataset metadata. WinoGrande '
         'items come in minimal pairs: every item has its own level and the level of its pair, and the item sets are the inserted first members, their '
         'never-inserted partners, and the far items, both members of the pairs of which neither member was inserted. The metric is that of the re-analysis, '
         'exact_match for PopQA and acc for the other tasks; acc_norm and acc_mutual_info are reported descriptively. Accuracy is in points, positive = better, with '
         'item-level differences P - S (perturbed minus standard). On the ordinary rows of the re-analysis (for WinoGrande, the 8,001 first members of a task): tau '
         '(levels 1 to 256), sigma_X (level 0), I (all levels) and D = |sigma_X| - |I|, positive when deleting the inserted items leaves the score further from the '
         'control. With both members of every pair (16,002 items): sigma_sib, sigma_far, I_full, sigma_left, D_inserted = |sigma_left| - |I_full| and D_pairs = '
         '|sigma_far| - |I_full|. Delta_format is the spillover to the same never-inserted far items tested as infill minus tested as multiple choice, on their 4,000 '
         'first members and on both members (8,000). Uncertainty comes from 10,000 draws within levels with seed 20261221, with the item (the minimal pair for WinoGrande) as unit and the same draws for every model, format and '
         'deletion strategy. Smooth quantities get percentile intervals. D and its relatives take absolute values; their interval is the range of the statistic over '
         'a simultaneous 95% confidence rectangle of its arguments. A condition x > 0 (or x < 0) holds when the interval of x lies above (or below) 0, the rectangle '
         'interval for D and its relatives; H1(b) and H6 use point estimates.'),
        ('Order and hypotheses. The perturbed model is evaluated first, and its accuracies are compared with the public table on 12 rows and 72 level cells (every '
         'row within 0.5 points on all items, and at least 65 of the 72 cells within 1.0 point). This environment check is recorded, bound to the outputs of the '
         'perturbed model, before the other three models start; if it fails, the evaluation and the analysis go on, and the report states that the public numbers '
         'were not reproduced. Every comparison of the hypotheses uses models evaluated here and no value of the public table. Primary hypotheses: H2, row '
         'winogrande_infill (the WinoGrande set inserted and tested as infill): sigma_X < 0 and D > 0; H3, test format: (a) D of winogrande_infill exceeds D of the '
         'same items tested as multiple choice (winogrande_mcq_on_infill), and (b) Delta_format < 0 on the 4,000 never-inserted first members of the set inserted '
         'as infill. Secondary: H1, PopQA: (a) sigma_X > 0 and (b) its point estimate between 5 and 14 points; H4, row winogrande_infill_on_mcq (inserted as '
         'multiple choice, tested as infill): sigma_X < 0; H5, for each of mmlu, hellaswag, piqa and winogrande_mcq: D < 2.0 points, judged by the upper end of its '
         'interval (non-inferiority); H6, the substitute control: on at least five of the six rows popqa, mmlu, hellaswag, piqa, winogrande_infill and '
         'winogrande_mcq, the standard model and the mean of the two interference models within 1.5 points on never-inserted items and on all items, and on '
         'winogrande_infill and winogrande_mcq the same signs of sigma_X and D with either control; H7, with both members of every pair: (a) D_pairs > 0 for the set '
         'inserted and tested as infill, (b) D_pairs - D_inserted < 0 for the set inserted and tested as multiple choice, and (c) sigma_far < 0 on the 8,000 far '
         'items of the set inserted as infill, tested as infill. Parts (a), (b) and (c) are judged separately, and H5 row by row; a hypothesis or part with several '
         'conditions holds when all of them hold. Each condition is reported as '
         'holds, not met or not evaluable, with its numbers; every row, level and set is reported, and there is no overall verdict. A hypothesis that does not hold '
         'names the post hoc reading it checks as not reproduced with the standard control, and the readings of K4 are reported row by row from H6.'),
        ('Freeze and self-check. The design (the English text is registered; a Chinese reading copy is beside it), the lock file, the task configuration with its '
         'record, the item mapping with the scripts that built it, the scripts of this version, the two Colab notebooks and the bundle that they read were frozen on '
         f'2026-12-18 in {FREEZE} (SHA-256 {FREEZE_SHA256}). The bundle, {Path(bundle["path"]).name} (SHA-256 {bundle["sha256"]}; {bundle["bytes"]:,} bytes), is '
         'uploaded beside the archive as built. The code was tested on simulated per-item outputs and with the dummy model of the harness (runner '
         f'{tests["runner"]} tests, analysis {tests["analysis"]}, notebook driver {tests["driver"]}). On 2026-12-18 the self-check notebook passed in Colab on an '
         f'{gpu} with this bundle: the environment and the GPU checks, the three test suites, the dummy model through the runner on every item of the eight tasks '
         'against the frozen mapping, the four models downloaded at their commits and checked file by file, their structure loaded on the meta device (no forward '
         'pass), and a format check with an untrained model of two layers. An earlier run on the same day stopped at the token check, which accepts only a '
         'read-only token; its records are kept with those of the passed run. No Hubble model has been evaluated for this project. After this registration the '
         'evaluation notebook starts only with the address of this registration and the passed self-check of the same bundle, and every hypothesis is reported with '
         'its numbers, whichever way it comes out.'),
    ]


def main():
    assert not FOLDER.exists(), f'{FOLDER.name} exists'
    words = load('check_registered_words_v02', 'release/check_registered_words_v02.py')
    freeze_words = load('check_hubble_eval_freeze_words_v01', 'release/check_hubble_eval_freeze_words_v01.py')
    assert sha(FREEZE) == FREEZE_SHA256, 'the freeze manifest is not the frozen one'
    m = json.loads((ROOT / FREEZE).read_text(encoding='utf-8'))
    listed = {m['design']['path']: m['design']['sha256'], m['design_reading_copy']['path']: m['design_reading_copy']['sha256'],
              m['lock_file']['path']: m['lock_file']['sha256'], m['bundle']['path']: m['bundle']['sha256'], m['builder']['path']: m['builder']['sha256']}
    for k in ('bundle_files', 'notebooks', 'references', 'preparation_records'):
        listed.update(m[k])
    listed.update(m['data_generation']['files'])
    listed.update(m['superseded']['files'])
    assert all(sha(rel) == h for rel, h in listed.items()), 'a frozen file has changed'
    with zipfile.ZipFile(ROOT / m['bundle']['path']) as z:
        assert json.loads(z.read('Pretraining_Exposure_Audit/SOURCE_CHECKSUMS.json')) == m['bundle_files'], 'the bundle and the manifest differ'
        assert sorted(z.namelist()) == sorted(['Pretraining_Exposure_Audit/SOURCE_CHECKSUMS.json'] + ['Pretraining_Exposure_Audit/' + f for f in m['bundle_files']])
        assert all(hashlib.sha256(z.read('Pretraining_Exposure_Audit/' + f)).hexdigest() == h for f, h in m['bundle_files'].items()), 'a bundle member differs'
    tp_v02 = third_party(m['bundle']['path'])
    tp_v01 = third_party('dist/pretraining_exposure_hubble_eval_v01.zip')
    record = json.loads((ROOT / TASK_RECORD).read_text(encoding='utf-8'))
    changed = sorted(f for f, e in record['files'].items() if e['original_sha256'] != e['copy_sha256'])
    assert tp_v01 == tp_v02 and len(tp_v02) == 1 + len(record['files']) == 18 and len(changed) == 8, 'the third-party files of the bundles'
    assert git_blob(tp_v02[TABLE_DIR + '/plotting_data/testset.csv']) == TABLE_BLOB, 'the table copy in the bundle'
    assert all(hashlib.sha256(tp_v02[f'{TASK_DIR}/{f}']).hexdigest() == e['copy_sha256'] for f, e in record['files'].items())
    for f in changed:  # each changed file is its original with one added line
        lines = tp_v02[f'{TASK_DIR}/{f}'].decode('utf-8').splitlines(keepends=True)
        added = [i for i, x in enumerate(lines) if x.strip().startswith('revision:') and i > 0 and lines[i - 1].strip() == 'dataset_kwargs:']
        assert len(added) == 1 and git_blob(''.join(lines[:added[0]] + lines[added[0] + 1:]).encode('utf-8')) == record['files'][f]['git_blob'], f
    assert git_blob((ROOT / LICENSE).read_bytes()) == LICENSE_BLOB, 'the licence file is not the one of the pinned commit'
    assert EARLIER[:-1] == constant(PREVIOUS_BUILDER, 'EARLIER') and len(set(EARLIER)) == 22, 'the earlier addenda'
    # the gate of the evaluation notebook, run on the registered records of the self-check in Colab
    sys.path.insert(0, str(ROOT / 'scripts'))
    driver = __import__('hubble_eval_colab_v02')
    gate = driver.read_self_check(types.SimpleNamespace(base=ROOT / COLAB, bundle_sha256=m['bundle']['sha256']))
    assert gate['marker']['run_id'] == COLAB_RUN and gate['report_checks'] == len(driver.REQUIRED_CHECKS)
    report = json.loads((ROOT / colab_path('sessions', COLAB_RUN, 'SELF_CHECK_REPORT.json')).read_text(encoding='utf-8'))
    first = json.loads((ROOT / colab_path('sessions', COLAB_FIRST_RUN, 'SELF_CHECK_REPORT.json')).read_text(encoding='utf-8'))
    assert report['passed'] is True and first['passed'] is False and report['hubble_models_evaluated'] is False and first['hubble_models_evaluated'] is False
    assert [c['check'] for c in first['checks']][-1] == 'hugging_face_token' and first['hugging_face_token']['used'] is False
    members = members_of(m)
    for rel, _ in members:
        for name, text in freeze_words.texts(rel, (ROOT / rel).read_bytes()):
            if text is not None:
                bad, _used = freeze_words.check(name, text)
                assert not bad, (name, bad[:3])
                assert not TOKEN.search(text) and HOME not in text, name
    member_paths = {p for p, _ in members}
    in_archive = sorted(set(m['bundle_files']) & member_paths)
    assert in_archive == sorted([m['design']['path'], m['lock_file']['path']])
    par = paragraphs(m, report)
    body = [par[0]] + [x.split('. ', 1)[1] for x in par[1:]]  # the README has headings; the summary keeps the run-in heads
    links = ', '.join(f'https://osf.io/{x}' for x in EARLIER[:-1]) + f' and, as the twenty-second, https://osf.io/{EARLIER[-1]}'
    description = (f'Twenty-third addendum to registration https://osf.io/f8up7 of this project. Earlier addenda, in this order: {links}. It registers, before any '
                   'model is evaluated, the design, the code and the frozen materials of an evaluation of four public Hubble models with 1B parameters trained on '
                   '100B tokens (arXiv:2510.19811): the perturbed model, the standard model, and the two models with insertions of another domain whose mean is the '
                   'control of contrast K4 in the re-analysis of the public table (https://osf.io/c457r). With the standard model as control, item by item and with '
                   'resampling intervals, it checks the readings of that table about what deleting the inserted items does to an audit, and the substitute control '
                   'itself.')
    member_rows = [dict(path=rel, role=role, bytes=(ROOT / rel).stat().st_size, sha256=sha(rel)) for rel, role in members]
    by_role = {}
    for r in member_rows:
        by_role.setdefault(r['role'], []).append(r)
    bundle = m['bundle']
    key = [(bundle['path'], 'the bundle that the notebooks read, uploaded beside the archive as built', bundle['sha256'])] + [
        (r['path'], r['role'], r['sha256']) for r in member_rows if r['path'] in (
            FREEZE, m['design']['path'], m['design_reading_copy']['path'], 'notebooks/101_colab_hubble_eval_self_check_v02.ipynb',
            'notebooks/102_colab_hubble_eval_evaluate_v02.ipynb', colab_path(f'SELF_CHECK_PASSED_{bundle["sha256"][:16]}.json'),
            colab_path('sessions', COLAB_RUN, 'SELF_CHECK_REPORT.json'), LICENSE, SELF)]
    n_bundle = len(m['bundle_files'])
    files_note = (f'Uploaded: {ZIP.name} (the archive), this README and {Path(bundle["path"]).name} (the bundle). The archive holds every file that the freeze '
                  f'manifest lists, at the path it lists, except the bundle, uploaded beside it, and {n_bundle - len(in_archive)} of the {n_bundle} files that the '
                  'bundle holds with their SHA-256 in SOURCE_CHECKSUMS.json (equal to bundle_files of the freeze manifest); the other two, the design and the lock '
                  'file, are in the archive as well. The freeze manifest gives the SHA-256 of every frozen file. The lock file keeps the file name and the header of '
                  'its draft of 2026-12-17; the freeze manifest fixes it by its SHA-256.')
    third = (f'Third-party files. Both bundles (v02 beside the archive, v01 in it) hold an unchanged copy of plotting_data/testset.csv of '
             f'github.com/allegro-lab/hubble at commit {HUBBLE_COMMIT} (git blob {TABLE_BLOB}), under {TABLE_DIR}/, and the {len(record["files"])} files of the five '
             f'task directories of hubble-lm-eval-tasks at the same commit, under {TASK_DIR}/. For this project one line, revision: "<dataset revision>", was added '
             f'directly under dataset_kwargs in each of the {len(changed)} task files {", ".join(changed)}; the other files are unchanged, and {TASK_RECORD} gives '
             f'the git blob id and the SHA-256 of every original and copied file. {TASK_CONFIGS} holds these task configurations as the harness reports them, with '
             'the source of the functions of utils.py. These files remain under the Apache License 2.0 of that repository, whatever licence this registration '
             f'carries; its LICENSE at that commit is in the archive at {LICENSE} (git blob {LICENSE_BLOB}) and applies also to the copies in the bundle uploaded '
             'beside the archive. The notebooks download the test sets and the models at their pinned revisions.')
    readme = ([f'# Twenty-third addendum to registration https://osf.io/f8up7: the public Hubble 1B/100B models evaluated item by item with their standard control',
               '', body[0], '', '## Models and environment', '', body[1], '', '## Items, quantities and uncertainty', '', body[2], '', '## Order and hypotheses', '',
               body[3], '', '## Freeze and self-check', '', body[4], '', '## Files', '', files_note, '',
               '| File | Content | SHA-256 |', '|---|---|---|'] + [f'| {p} | {r} | {h} |' for p, r, h in key] + [
               '', '| Files in the archive | Number |', '|---|---|'] + [f'| {role} | {len(rows)} |' for role, rows in by_role.items()] + [
               f'| all members | {len(member_rows)} |', '', third, ''])
    form = ['# Text for the OSF form (copy and paste)', '', '## Registration title', TITLE, '', '## Registration description', description, '',
            '## Open-Ended Registration: Summary', '\n\n'.join(par), '', '## Metadata',
            '- Subjects: Physical Sciences and Mathematics > Computer Sciences > Artificial Intelligence and Robotics; Physical Sciences and Mathematics > Statistics and Probability',
            '- License: CC-By Attribution 4.0 International', '- Tags: language models; benchmark contamination; pretraining exposure; spillover; preregistration',
            '- Data access statement: Authors have observed the data, but have not performed the proposed analyses (the public table has been read; no per-item '
            'output of these models has been produced for this project)',
            '- Registration type: Open-Ended Registration; embargo until 2028-11-30, as the earlier addenda', '']
    for name, text in (('README.md', '\n'.join(readme)), ('OSF_ADDENDUM_TEXT_en.md', '\n'.join(form))):
        assert words.first_hit(text) is None, (name, words.first_hit(text))
        assert not TOKEN.search(text) and HOME not in text, name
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
    (FOLDER / 'README.md').write_text('\n'.join(readme), encoding='utf-8')
    (FOLDER / 'OSF_ADDENDUM_TEXT_en.md').write_text('\n'.join(form), encoding='utf-8')
    readme_sha = hashlib.sha256((FOLDER / 'README.md').read_bytes()).hexdigest()
    manifest = dict(addendum='twenty-third', title=TITLE, description=description, summary_paragraphs=len(par),
                    zip=dict(name=ZIP.name, bytes=ZIP.stat().st_size, sha256=zip_sha, members=member_rows),
                    bundle_uploaded_beside=dict(path=bundle['path'], bytes=bundle['bytes'], sha256=bundle['sha256']),
                    texts_sha256={n: hashlib.sha256((FOLDER / n).read_bytes()).hexdigest() for n in ('README.md', 'OSF_ADDENDUM_TEXT_en.md')},
                    text_sha256=dict(title=hashlib.sha256(TITLE.encode()).hexdigest(), description=hashlib.sha256(description.encode()).hexdigest(),
                                     summary=hashlib.sha256('\n\n'.join(par).encode()).hexdigest()),
                    lengths=dict(title=len(TITLE), description=len(description), summary=len('\n\n'.join(par))),
                    freeze_manifest=dict(path=FREEZE, sha256=FREEZE_SHA256),
                    colab_self_check=dict(run=COLAB_RUN, marker_sha256=sha(colab_path(f'SELF_CHECK_PASSED_{bundle["sha256"][:16]}.json')),
                                          report_sha256=gate['marker']['report_sha256'], earlier_run=COLAB_FIRST_RUN))
    (FOLDER / 'MANIFEST.json').write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(ZIP.name, zip_sha, ZIP.stat().st_size, 'bytes,', len(member_rows), 'members; README', readme_sha[:16], (FOLDER / 'README.md').stat().st_size, 'bytes')
    print('lengths', manifest['lengths'])


if __name__ == '__main__':
    main()
