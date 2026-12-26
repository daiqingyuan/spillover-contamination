"""Tests of the scripts of the calculation without training of the language-model variants study: the worlds
(prepare_llm_variants_worlds_v01.py), the download of MGSM (acquire_llm_variants_mgsm_v01.py), the runner
(run_llm_variants_precheck_v01.py), the verifier (verify_llm_variants_precheck_session_v01.py), the analysis
(analyze_llm_variants_precheck_v01.py) and the bundle builder (build_llm_variants_precheck_colab_v01.py).
The worlds are built with small stand-in tokenizers and stand-in MGSM files; the runner is called in the CPU test mode of the
pilot runner (a small random model); the analysis is called on constructed losses with known effects. Nothing here is evidence.
"""
from pathlib import Path
import hashlib, io, json, os, re, shutil, subprocess, sys, zipfile, zlib

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import llm_variants_templates_v01 as LT
import prepare_llm_variants_worlds_v01 as B
import tpami_policies_v01 as TP

FAMILIES = ('qwen3_17b', 'eurollm_17b', 'granite4_1b')
ENV = dict(os.environ, LLM_PILOT_TEST='1', LLM_PILOT_TEST_STEPS='3', PYTHONDONTWRITEBYTECODE='1')


class Tok:
    """Stand-in tokenizer: a token is a run of non-space characters with the white space before it; one special token first."""
    def __init__(self, shift):
        self.shift = shift

    def __call__(self, text, add_special_tokens=True, return_offsets_mapping=False):
        spans = [(m.start(), m.end()) for m in re.finditer(r'\s*\S+', text)]
        out = dict(input_ids=[1] + [2 + (zlib.crc32(text[a:b].encode()) + self.shift) % 30000 for a, b in spans])
        if return_offsets_mapping:
            out['offset_mapping'] = [(0, 0)] + spans
        return out


def write_mgsm(folder, rows=250):
    import pandas as pd
    en, de, answers = [], [], []
    for i in range(rows):
        a, b, c = 3 + i % 7, 11 + i % 13, 2 + i % 5
        en.append(f'In warehouse {i} there are {a} crates with {b} jars each, and {c} jars are sold. How many jars are left?')
        de.append(f'Im Lager {i} stehen {a} Kisten mit je {b} Gläsern, und {c} Gläser werden verkauft. Wie viele Gläser bleiben übrig?')
        answers.append(a * b - c)
    for lang, questions in (('en', en), ('de', de)):
        path = folder / B.MGSM_FILES[lang]
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(dict(question=questions, answer_number=np.asarray(answers, dtype=np.int32))).to_parquet(path)


@pytest.fixture(scope='module')
def worlds(tmp_path_factory):
    root = tmp_path_factory.mktemp('variants')
    write_mgsm(root / 'mgsm')
    toks = {f: Tok(i) for i, f in enumerate(FAMILIES)}
    manifest = B.build(root / 'worlds', toks, dict(note='test'), root / 'mgsm', test=True)
    return root, manifest


def load(root, key):
    folder = root / 'worlds' / key
    meta, texts = json.loads((folder / 'world_metadata.json').read_text()), json.loads((folder / 'texts.json').read_text())
    with np.load(folder / 'arrays.npz') as z:
        return meta, texts, {k: z[k] for k in z.files}


def test_twelve_worlds_in_the_format_of_the_module(worlds):
    root, man = worlds
    assert man['world_keys'] == [f'{c}_{w:02d}' for c in 'abcd' for w in (1, 2, 3)] and man['mode'] == 'test' and man['policies'] == list(TP.POLICIES)
    for key in man['world_keys']:
        meta, texts, arrays = load(root, key)
        assert [len(texts[k]) for k in ('units', 'reserve', 'background')] == [64, 64, 192] and len(set(texts['units'] + texts['reserve'] + texts['background'])) == 320
        assert arrays['schedule'].shape == (96, 8) and sorted(arrays['schedule'][:32].ravel()) == list(range(256))
        assert [u['stratum'] for u in meta['units']] == [i // 16 for i in range(64)] and [u['member'] for u in meta['units']] == [i % 2 for i in range(64)]
        sims = [meta['units'][2 * j]['similarity'] for j in range(32)]
        assert sims == sorted(sims) and all(meta['units'][2 * j]['similarity'] == meta['units'][2 * j + 1]['similarity'] for j in range(32))
        assert hashlib.sha256((root / 'worlds' / key / 'arrays.npz').read_bytes()).hexdigest() == meta['arrays_sha256'] == man['files'][key + '/arrays.npz']
        for f in FAMILIES:
            off, start = arrays[f'{f}__unit_offsets'], arrays[f'{f}__unit_target_start']
            assert len(off) == 65 and len(arrays[f'{f}__reserve_offsets']) == 65 and len(arrays[f'{f}__background_offsets']) == 193
            assert all(1 <= start[i] < off[i + 1] - off[i] <= B.MAX_TOKENS for i in range(64))
        for i, u in enumerate(meta['units']):                              # the target is what follows the answer label
            head, target = texts['units'][i][:u['bounds'][0]], texts['units'][i][u['bounds'][0]:]
            assert head.endswith(('Answer:', 'Antwort:')) and target.startswith(' ') and u['bounds'][1] == len(texts['units'][i])


def test_the_first_target_token_is_the_first_token_after_the_label(worlds):
    root, _ = worlds
    tok = Tok(0)
    for key in ('a_01', 'b_02', 'c_03', 'd_01'):
        meta, texts, arrays = load(root, key)
        for i in (0, 17, 63):
            spans = tok(texts['units'][i], return_offsets_mapping=True)['offset_mapping']
            s = int(arrays['qwen3_17b__unit_target_start'][i])
            assert spans[s][0] == meta['units'][i]['bounds'][0] and spans[s - 1][1] == meta['units'][i]['bounds'][0]


def test_cells_a_and_b_share_units_and_differ_in_the_target(worlds):
    root, _ = worlds
    for w in (1, 2, 3):
        (ma, ta, aa), (mb, tb, ab) = load(root, f'a_{w:02d}'), load(root, f'b_{w:02d}')
        ident = lambda m: [(u['template'], u['instance'], u['wording']) for u in m['units']]
        assert ident(ma) == ident(mb) and ma['training_seed'] == mb['training_seed'] and np.array_equal(aa['schedule'], ab['schedule'])
        assert all(np.array_equal(aa[f'mask_{p}'], ab[f'mask_{p}']) for p in TP.POLICIES)
        for j in range(32):
            u0, u1 = ma['units'][2 * j], ma['units'][2 * j + 1]
            assert u0['template'] == u1['template'] and (u0['instance'], u1['instance']) == (0, 1) and u0['wording'] == u1['wording'] == 1 and u0['answer'] != u1['answer']
        for i, u in enumerate(ma['units']):
            it = LT.instance(u['template'], u['instance'])
            assert ta['units'][i] == f"Question: {it['q1']}\nAnswer: {it['solution']}" and tb['units'][i] == f"Question: {it['q1']}\nAnswer: {it['answer']}"
        assert [r['template'] for r in ma['reserve']] == [r['template'] for r in mb['reserve']] and all(r['instance'] == 5 and r['wording'] == 1 for r in ma['reserve'])
        assert all((b['instance'], b['wording']) == (2 + i % 3, 1) for i, b in enumerate(ma['background']))


def test_cell_d_pairs_the_two_wordings_of_one_problem(worlds):
    root, _ = worlds
    for w in (1, 2, 3):
        (md, td, _), (ma, _, _) = load(root, f'd_{w:02d}'), load(root, f'a_{w:02d}')
        assert {u['template'] for u in md['units']} == {u['template'] for u in ma['units']}
        for j in range(32):
            u0, u1 = md['units'][2 * j], md['units'][2 * j + 1]
            it = LT.instance(u0['template'], 0)
            assert u0['template'] == u1['template'] and u0['instance'] == u1['instance'] == 0 and (u0['wording'], u1['wording']) == (1, 2) and u0['answer'] == u1['answer']
            assert td['units'][2 * j] == f"Question: {it['q1']}\nAnswer: {it['answer']}" and td['units'][2 * j + 1] == f"Question: {it['q2']}\nAnswer: {it['answer']}"
        assert all(r['wording'] == md['units'][i]['wording'] and r['instance'] == 5 for i, r in enumerate(md['reserve']))
        assert sorted(b['wording'] for b in md['background']) == [1] * 96 + [2] * 96


def test_cell_c_pairs_the_two_languages_of_one_problem(worlds):
    root, man = worlds
    seen = set()
    for w in (1, 2, 3):
        meta, texts, _ = load(root, f'c_{w:02d}')
        for j in range(32):
            u0, u1 = meta['units'][2 * j], meta['units'][2 * j + 1]
            assert u0['problem'] == u1['problem'] and (u0['lang'], u1['lang']) == ('en', 'de') and u0['answer'] == u1['answer']
            assert texts['units'][2 * j].startswith('Question: ') and texts['units'][2 * j + 1].startswith('Frage: ') and '\nAntwort: ' in texts['units'][2 * j + 1]
        units = {u['problem'] for u in meta['units']}
        assert len(units) == 32 and not units & seen and not units & {x['problem'] for x in meta['reserve'] + meta['background']}
        seen |= units
        assert all(r['lang'] == meta['units'][i]['lang'] for i, r in enumerate(meta['reserve'])) and len({r['problem'] for r in meta['reserve']}) == 64
        assert [b['lang'] for b in meta['background']] == ['en', 'de'] * 96 and len({b['problem'] for b in meta['background']}) == 96
    assert man['mgsm']['usable'] == 250 and not any(man['mgsm']['left_out'].values())
    every_unit = {row for rows in man['mgsm']['unit_rows'] for row in rows}
    metas = [load(root, f'c_{w:02d}')[0] for w in (1, 2, 3)]
    backgrounds = [[b['problem'] for b in m['background'][::2]] for m in metas]
    assert backgrounds[0] == backgrounds[1] == backgrounds[2] and not set(backgrounds[0]) & every_unit        # 96 problems that are units in no world
    for w, m in enumerate(metas):                                                                           # 58 more of them, then 6 units of the other worlds
        reserve = [r['problem'] for r in m['reserve']]
        other_units = [row for v, rows in enumerate(man['mgsm']['unit_rows']) if v != w for row in rows]
        assert not set(reserve[:58]) & every_unit and not set(reserve[:58]) & set(backgrounds[0]) and reserve[58:] == other_units[:6]


def test_usable_problems_and_the_download_of_mgsm(tmp_path):
    import acquire_llm_variants_mgsm_v01 as Q
    toks = dict(x=Tok(0))
    row = lambda i, **kw: dict(dict(row=i, en='How many jars are left?', de='Wie viele Gläser bleiben übrig?', answer=7, answer_de=7), **kw)
    problems = [row(0), row(1, answer_de=8), row(2, en=''), row(3, answer=None, answer_de=None), row(4, de='x' * 1300), row(5, en=' '.join(['w'] * 300)), row(6)]
    usable, left_out = B.usable_problems(problems, toks)
    assert [p['row'] for p in usable] == [0, 6] and left_out == dict(empty_question=1, answers_not_the_same_integer=2, too_many_characters=1, too_many_tokens=1)
    assert [B.whole(v) for v in (7, 7.0, np.int32(7), '7', 7.5, None, float('nan'), float('inf'), 'x')] == [7, 7, 7, 7, None, None, None, None, None]
    with pytest.raises(RuntimeError):
        B.problem_split(1, [row(i) for i in range(191)])                                                    # 32 units need 160 other problems
    blobs = {name: (name * 3).encode() for name in B.MGSM_FILES.values()}
    spec = dict(repo='r', revision='v', files=dict(B.MGSM_FILES), bytes={k: len(blobs[n]) for k, n in B.MGSM_FILES.items()},
                sha256={k: hashlib.sha256(blobs[n]).hexdigest() for k, n in B.MGSM_FILES.items()})
    asked = []
    files = Q.acquire(tmp_path / 'mgsm', spec, lambda repo, rev, name: asked.append((repo, rev, name)) or blobs[name])
    assert asked == [('r', 'v', n) for n in B.MGSM_FILES.values()] and all((tmp_path / 'mgsm' / n).read_bytes() == blobs[n] for n in blobs)
    assert files == {k: dict(path=n, bytes=len(blobs[n]), sha256=spec['sha256'][k]) for k, n in B.MGSM_FILES.items()}
    with pytest.raises(RuntimeError):
        Q.acquire(tmp_path / 'mgsm', spec, lambda *a: blobs[a[2]])                                          # the folder is not empty
    with pytest.raises(RuntimeError):
        Q.acquire(tmp_path / 'other', spec, lambda *a: blobs[a[2]] + b'x')                                  # another file than the pinned one
    assert not (tmp_path / 'other').exists()


def test_template_split_and_no_unit_template_among_the_other_fragments(worlds):
    root, man = worlds
    split = B.template_split(man['master_seed'])
    units = [n for s in split for n in s[0]]
    assert len(units) == len(set(units)) == 96 and man['templates']['unit_templates'] == [s[0] for s in split]
    for w, (unit_templates, other) in enumerate(split):
        assert len(other) == 64 and other == sorted(other) and not set(other) & set(unit_templates)
        for cell in 'abd':
            meta, _, _ = load(root, f'{cell}_{w + 1:02d}')
            assert {u['template'] for u in meta['units']} == set(unit_templates)
            assert {x['template'] for x in meta['reserve'] + meta['background']} == set(other) and not any(meta['leak_checks'].values())


def test_the_build_is_reproducible_and_guarded(worlds, tmp_path):
    root, man = worlds
    again = B.build(tmp_path / 'worlds', {f: Tok(i) for i, f in enumerate(FAMILIES)}, dict(note='test'), root / 'mgsm', test=True)
    assert again['files'] == man['files']
    with pytest.raises(RuntimeError):
        B.build(tmp_path / 'worlds2', {f: Tok(i) for i, f in enumerate(FAMILIES)}, dict(note='test'), root / 'mgsm', test=False)      # design not frozen
    with pytest.raises(RuntimeError):
        B.build(tmp_path / 'worlds', {f: Tok(i) for i, f in enumerate(FAMILIES)}, dict(note='test'), root / 'mgsm', test=True)        # folder not empty
    r = subprocess.run([sys.executable, str(SCRIPTS / 'prepare_llm_variants_worlds_v01.py'), '--test', '--mgsm', str(root / 'mgsm'), '--out', str(B.ROOT / 'data/llm_variants_v01/x')],
                       capture_output=True, text=True, env=ENV)
    assert r.returncode != 0 and 'does not write into the project data' in r.stderr


# ---- runner (CPU test mode) --------------------------------------------------------------------------------------------------

def run(root, *args):
    return subprocess.run([sys.executable, str(SCRIPTS / 'run_llm_variants_precheck_v01.py'), '--session', 'qwen3_17b_precheck', '--worlds', str(root / 'worlds'), *args],
                          capture_output=True, text=True, env=ENV)


def test_the_job_list_of_a_session(worlds):
    root, _ = worlds
    r = run(root, '--list')
    assert r.returncode == 0, r.stderr
    jobs = json.loads(r.stdout)
    ids = [j['id'] for j in jobs]
    assert len(ids) == len(set(ids)) == 63 and ids[0] == 'gate_qwen3_17b' and ids[1:13] == [f'f_eval_qwen3_17b_{c}_{w:02d}' for c in 'abcd' for w in (1, 2, 3)]
    assert ids[13:17] == [f'emu_qwen3_17b_a_01_{p}' for p in ('C', 'Z', 'Z_complement', 'Q')] and ids[-2:] == ['emu_qwen3_17b_a_01_C_again', 'emu10_qwen3_17b_a_01_Z']
    assert jobs[-1]['lr'] == pytest.approx(10 * jobs[13]['lr']) and jobs[-1]['scaled_job'] == 'emu_qwen3_17b_a_01_Z' and jobs[-2]['same_as'] == 'emu_qwen3_17b_a_01_C'
    import run_llm_variants_precheck_v01 as X
    if X.DESIGN_SHA is None:                                                                             # before the freeze only the test mode runs
        assert subprocess.run([sys.executable, str(SCRIPTS / 'run_llm_variants_precheck_v01.py'), '--session', 'qwen3_17b_precheck', '--list'], capture_output=True, text=True,
                              env={k: v for k, v in dict(os.environ, PYTHONDONTWRITEBYTECODE='1').items() if not k.startswith('LLM_PILOT_')}).returncode != 0


SIX = ('gate_qwen3_17b', 'f_eval_qwen3_17b_a_01', 'emu_qwen3_17b_a_01_C', 'emu_qwen3_17b_a_01_Z', 'emu_qwen3_17b_a_01_C_again', 'emu10_qwen3_17b_a_01_Z')


@pytest.fixture(scope='module')
def six_jobs(worlds, tmp_path_factory):
    """A run folder in the layout of an export (out/jobs, evidence) with six jobs of one session, run in the test mode."""
    root, _ = worlds
    folder = tmp_path_factory.mktemp('run') / 'llm_variants_qwen3_17b_precheck_v01_test'
    for job in SIX:
        r = run(root, '--job', job, '--out', str(folder / 'out'))
        assert r.returncode == 0, r.stderr[-2000:]
    jobs = [j for j in json.loads(run(root, '--list').stdout) if j['id'] in SIX]
    (folder / 'evidence').mkdir()
    for name, value in (('run.json', dict(run_id=folder.name, zip_sha256=None)), ('gpu.json', dict(name='none (test mode)')), ('job_list.json', {'qwen3_17b_precheck': jobs}),
                        ('jobs_completed.json', dict(count=len(jobs) - 1, ended='all jobs', nonfinite=[]))):
        (folder / 'evidence' / name).write_text(json.dumps(value))
    return folder


def test_gate_evaluation_emulation_repeat_and_the_comparison_at_ten_times_the_learning_rate(worlds, six_jobs):
    root, _ = worlds
    out = six_jobs / 'out'
    rec = lambda job: json.loads((out / 'jobs' / job / 'result.json').read_text())
    assert rec('gate_qwen3_17b')['gate_passed'] and all(rec(j)['status'] == 'passed' for j in ('f_eval_qwen3_17b_a_01', 'emu_qwen3_17b_a_01_C_again'))
    z, c, f = rec('emu_qwen3_17b_a_01_Z'), rec('emu_qwen3_17b_a_01_C'), rec('f_eval_qwen3_17b_a_01')
    assert z['parameters_unchanged_by_emulation'] and z['displacement_norm'] > 0 and z['initial_state_sha256'] == f['initial_state_sha256'] != z['final_state_sha256'] != z['scaled_state_sha256']
    assert z['evaluation']['file'] == 'evaluation.npz' and z['evaluation_scaled']['file'] == 'evaluation_x10.npz' and z['displacement_scale'] == 10
    assert rec('emu_qwen3_17b_a_01_C_again')['repeat'] == dict(of='emu_qwen3_17b_a_01_C', identical=True) and c['final_state_sha256'] != z['final_state_sha256']
    loss = lambda job, name: np.load(out / 'jobs' / job / name)['loss_target']
    base, one, ten = loss('f_eval_qwen3_17b_a_01', 'evaluation.npz'), loss('emu_qwen3_17b_a_01_Z', 'evaluation.npz'), loss('emu_qwen3_17b_a_01_Z', 'evaluation_x10.npz')
    assert np.abs(ten - base).max() > 3 * np.abs(one - base).max() > 0                                   # ten times the displacement moves the losses further
    cmp = rec('emu10_qwen3_17b_a_01_Z')['scaled_comparison']
    assert cmp['of'] == 'emu_qwen3_17b_a_01_Z' and cmp['displacement_norm_ratio'] == pytest.approx(10, rel=1e-4) and cmp['relative_l2_difference_loss_target'] < 1e-4
    assert run(root, '--job', 'emu_qwen3_17b_a_01_Z', '--out', str(out)).returncode != 0                 # a job folder is written once


# ---- analysis (constructed losses) ---------------------------------------------------------------------------------------------

def fabricate(root, run_dir, family, share, positive_tau_in=None, nonfinite=None, scaled_nonfinite=None):
    """A run folder with constructed losses: exposure changes the loss of an exposed unit by -t, that of its unexposed sibling
    by -share[cell] * t and no other unit; ten times that at the scaled evaluation. The job `nonfinite` ends non-finite; the
    job `scaled_nonfinite` has non-finite losses at ten times the displacement only."""
    rng = np.random.default_rng(zlib.crc32(family.encode()))
    def save(job, **files):
        folder = run_dir / 'jobs' / job
        folder.mkdir(parents=True)
        rec = dict(status='nonfinite' if job == nonfinite else 'passed')
        for key, (name, values) in files.items() if job != nonfinite else ():
            values = values.astype(np.float64) + (np.inf if job == scaled_nonfinite and key == 'evaluation_scaled' else 0.0)
            np.savez(folder / name, loss_target=values)
            rec[key] = dict(file=name, sha256=hashlib.sha256((folder / name).read_bytes()).hexdigest(), finite=bool(np.isfinite(values).all()))
        (folder / 'result.json').write_text(json.dumps(rec))
    for cell in 'abcd':
        for w in (1, 2, 3):
            key = f'{cell}_{w:02d}'
            _, _, arrays = load(root, key)
            F = 2 + rng.random(64)
            C = F + 0.01 * rng.standard_normal(64)
            save(f'f_eval_{family}_{key}', evaluation=('evaluation.npz', F))
            save(f'emu_{family}_{key}_C', evaluation=('evaluation.npz', C), evaluation_scaled=('evaluation_x10.npz', C))
            for pol in ('Z', 'Z_complement', 'Q'):
                m = arrays[f'mask_{pol}'].astype(int)
                t = 0.02 * (-1 if positive_tau_in == (key, pol) else 1)
                effect = -t * m - share[cell] * t * (1 - m) * m[np.arange(64) ^ 1]
                save(f'emu_{family}_{key}_{pol}', evaluation=('evaluation.npz', C + effect), evaluation_scaled=('evaluation_x10.npz', C + 10 * effect))
    folder = run_dir / 'jobs' / f'emu10_{family}_a_01_Z'
    folder.mkdir(parents=True)
    (folder / 'result.json').write_text(json.dumps(dict(status='passed', scaled_comparison=dict(of=f'emu_{family}_a_01_Z', relative_l2_difference_loss_target=0.0))))


def test_the_analysis_recovers_constructed_effects_and_applies_the_rule(worlds, tmp_path):
    root, _ = worlds
    shares = dict(qwen3_17b=dict(a=0.5, b=0.05, c=-0.3, d=0.25), eurollm_17b=dict(a=0.4, b=0.0, c=0.1, d=0.3), granite4_1b=dict(a=0.1, b=0.3, c=0.1, d=0.22))
    for family, share in shares.items():
        fabricate(root, tmp_path / family, family, share, positive_tau_in=('d_02', 'Q') if family == 'eurollm_17b' else None)
    out = tmp_path / 'RESULT.json'
    cmd = [sys.executable, str(SCRIPTS / 'analyze_llm_variants_precheck_v01.py'), '--worlds', str(root / 'worlds'), '--out', str(out)] + [x for f in shares for x in ('--run', f'{f}={tmp_path / f}')]
    r = subprocess.run(cmd, capture_output=True, text=True, env=ENV)
    assert r.returncode == 0, r.stderr[-2000:]
    res = json.loads(out.read_text())
    for family, share in shares.items():
        for cell, s in share.items():
            if (family, cell) == ('eurollm_17b', 'd'):
                continue
            for scale, k in (('1', 1), ('10', 10)):
                p = res['families'][family]['cells'][cell]['scales'][scale]
                assert p['half']['tau'] == pytest.approx(-0.02 * k) and p['half']['lambda_X'] == pytest.approx(s, abs=1e-9) and p['half']['recovery_G'] == pytest.approx(1 - s, abs=1e-9)
                assert p['half']['direct_share'] == pytest.approx(1 - s, abs=1e-9) and p['half']['bG_over_tau'] == pytest.approx(0, abs=1e-9)
                assert p['quarter']['lambda_sib'] == pytest.approx(s, abs=1e-9) and p['quarter']['lambda_far'] == pytest.approx(0, abs=1e-9) and p['quarter']['sib_minus_far_over_tau'] == pytest.approx(s, abs=1e-9)
    rule = lambda f, c: res['families'][f]['cells'][c]['rule']
    assert rule('qwen3_17b', 'a')['supports'] and rule('qwen3_17b', 'c')['supports'] and not rule('qwen3_17b', 'b')['supports']        # a negative ratio counts
    assert rule('eurollm_17b', 'd') == dict(tau_negative_in_every_record=False, lambda_X_half_large=True, sibling_contrast_large=True, supports=False)
    assert res['decision']['a'] == dict(families_supporting=['qwen3_17b', 'eurollm_17b'], worth_a_formal_experiment=True)
    assert not res['decision']['b']['worth_a_formal_experiment'] and not res['decision']['c']['worth_a_formal_experiment']
    assert res['decision']['d'] == dict(families_supporting=['qwen3_17b', 'granite4_1b'], worth_a_formal_experiment=True) and res['any_cell_worth_a_formal_experiment']
    assert res['max_identity_residual'] < 1e-9 and subprocess.run(cmd, capture_output=True, text=True, env=ENV).returncode != 0          # written once


def test_the_analysis_leaves_out_a_cell_without_finite_losses(worlds, tmp_path):
    root, _ = worlds
    for family in FAMILIES:
        fabricate(root, tmp_path / family, family, dict(a=0.5, b=0.5, c=0.5, d=0.5), nonfinite='emu_qwen3_17b_b_02_Q' if family == 'qwen3_17b' else None,
                  scaled_nonfinite='emu_eurollm_17b_c_01_Z' if family == 'eurollm_17b' else None)
    out = tmp_path / 'RESULT.json'
    r = subprocess.run([sys.executable, str(SCRIPTS / 'analyze_llm_variants_precheck_v01.py'), '--worlds', str(root / 'worlds'), '--out', str(out)]
                       + [x for f in FAMILIES for x in ('--run', f'{f}={tmp_path / f}')], capture_output=True, text=True, env=ENV)
    assert r.returncode == 0, r.stderr[-2000:]
    res = json.loads(out.read_text())
    q, e = res['families']['qwen3_17b'], res['families']['eurollm_17b']
    assert q['nonfinite_jobs'] == ['emu_qwen3_17b_b_02_Q'] and q['cells']['b']['scales'] == {'1': None, '10': None} and q['cells']['b']['rule']['supports'] is False
    assert 'not_evaluated' in q['cells']['b']['rule'] and q['cells']['a']['rule']['supports'] is True
    assert e['cells']['c']['scales']['10'] is None and e['cells']['c']['scales']['1']['half']['lambda_X'] == pytest.approx(0.5) and e['cells']['c']['rule']['supports'] is True
    assert res['decision']['b'] == dict(families_supporting=['eurollm_17b', 'granite4_1b'], worth_a_formal_experiment=True) and res['test_mode'] is True


# ---- verifier (a run of the test mode) -------------------------------------------------------------------------------------------

VERIFY = """import json, sys
sys.path.insert(0, sys.argv[1])
import run_llm_variants_precheck_v01 as X, verify_llm_variants_precheck_session_v01 as Y
d = X.design()
man = X.open_worlds(d, sys.argv[2])
keep, full = json.loads(sys.argv[4]), X.job_list
X.job_list = lambda session, d, man: [j for j in full(session, d, man) if j['id'] in keep]        # the six jobs of the test run
print(json.dumps(Y.verify('qwen3_17b_precheck', sys.argv[3], d)))
"""


def verify(root, folder):
    return subprocess.run([sys.executable, '-c', VERIFY, str(SCRIPTS), str(root / 'worlds'), str(folder), json.dumps(SIX)], capture_output=True, text=True, env=ENV)


def test_the_verifier_accepts_the_run_and_refuses_changed_records(worlds, six_jobs, tmp_path):
    root, _ = worlds
    r = verify(root, six_jobs)
    assert r.returncode == 0, r.stderr[-3000:]
    rec = json.loads(r.stdout)
    assert rec['status'] == 'passed' and rec['complete'] and rec['test_mode'] and rec['jobs'] == 6 and rec['nonfinite_jobs'] == [] and rec['scaled_nonfinite_jobs'] == []
    assert rec['repeat'] == dict(job='emu_qwen3_17b_a_01_C_again', of='emu_qwen3_17b_a_01_C', identical=True) and rec['scaled_comparison']['of'] == 'emu_qwen3_17b_a_01_Z'
    assert sorted(rec['result_sha256']) == sorted(SIX) and rec['checks'] > 40

    def changed(name, job, change):
        folder = tmp_path / name / six_jobs.name
        shutil.copytree(six_jobs, folder)
        path = folder / 'out/jobs' / job / 'result.json'
        report = json.loads(path.read_text())
        change(report, folder / 'out/jobs' / job)
        path.write_text(json.dumps(report))
        r = verify(root, folder)
        assert r.returncode != 0
        return r.stderr

    def other_losses(report, folder):
        with np.load(folder / 'evaluation.npz') as z:
            ev = {k: z[k].copy() for k in z.files}
        ev['loss_target'][0] += 0.5
        np.savez(folder / 'evaluation.npz', **ev)
    assert 'Evaluation file differs from its report' in changed('file', 'f_eval_qwen3_17b_a_01', other_losses)
    assert 'Log of a job malformed' in changed('rate', 'emu_qwen3_17b_a_01_C', lambda rep, _: rep['learning_rates'].__setitem__(1, 0.5))
    assert 'The repeat within the run differs' in changed('repeat', 'emu_qwen3_17b_a_01_C_again', lambda rep, _: rep['losses'].__setitem__(0, rep['losses'][0] + 1e-9))
    assert 'differs from its recomputation' in changed('ten', 'emu10_qwen3_17b_a_01_Z', lambda rep, _: rep['scaled_comparison'].__setitem__('max_abs_difference_loss_target', 0.25))
    assert 'Emulation incomplete, or without a displacement' in changed('zero', 'emu_qwen3_17b_a_01_Z', lambda rep, _: rep.__setitem__('displacement_norm', 0.0))
    assert 'Batches or seed differ from the world' in changed('seed', 'emu_qwen3_17b_a_01_Z', lambda rep, _: rep.__setitem__('training_seed', 1))
    assert 'does not hold every job' in changed('gone', 'emu_qwen3_17b_a_01_Z', lambda rep, folder: shutil.rmtree(folder.parent / 'emu10_qwen3_17b_a_01_Z'))


# ---- bundle and notebooks ----------------------------------------------------------------------------------------------------------

def test_the_bundle_and_the_notebooks(worlds, tmp_path):
    import build_llm_variants_precheck_colab_v01 as K
    root, man = worlds
    d = json.loads((K.ROOT / K.DESIGN).read_text())
    pin = tmp_path / 'pin.json'
    pin.write_text(json.dumps(dict(worlds_manifest_sha256=hashlib.sha256((root / 'worlds/manifest.json').read_bytes()).hexdigest(), design_sha256=None)))
    payload, notebooks, manifest, instructions = K.build(require_frozen=False, worlds=root / 'worlds', files={d['worlds']['pin']: pin})
    wdir = d['worlds']['folder']
    expected = [K.DESIGN, d['worlds']['pin'], K.RUNNER, K.PILOT_RUNNER, K.EMULATION, f'{wdir}/manifest.json', 'SOURCE_CHECKSUMS.json']
    expected += [f'{wdir}/{w}/{n}' for w in man['world_keys'] for n in ('world_metadata.json', 'arrays.npz')]
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        assert sorted(z.namelist()) == sorted(K.PREFIX + p for p in expected)
        assert json.loads(z.read(K.PREFIX + 'SOURCE_CHECKSUMS.json')) == manifest['files'] and z.read(K.PREFIX + K.RUNNER) == (K.ROOT / K.RUNNER).read_bytes()
    assert list(notebooks) == [f'{151 + k}_colab_llm_variants_{f}_precheck_v01.ipynb' for k, f in enumerate(d['families'])]
    assert manifest['sessions'] == {f + '_precheck': 63 for f in d['families']} and manifest['zip_sha256'] == hashlib.sha256(payload).hexdigest() and manifest['worlds'] == 12
    for name, data in notebooks.items():
        family = name.split('_colab_llm_variants_')[1][:-len('_precheck_v01.ipynb')]
        code = [''.join(c['source']) for c in json.loads(data)['cells'] if c['cell_type'] == 'code']
        assert len(code) == 7 and 'scripts/run_llm_variants_precheck_v01.py' in code[4] and 'run_llm_module_pilot_v01.py' not in code[4]
        assert manifest['zip_sha256'] in code[0] and f"'llm_variants_{family}_precheck_v01_'" in code[0] and 'do not rerun' not in code[0]
        assert d['families'][family]['repo'] in code[3] and "emu10=2400" in code[5] and "'ended') != 'all jobs'" in code[6]
        assert not re.search(r'__[A-Z][A-Z_]*__', ''.join(code)) and f'{family}_precheck completed' in code[6]
    assert all(n in instructions for n in notebooks)
    with pytest.raises(RuntimeError):
        K.build(require_frozen=False, worlds=root / 'worlds', files={d['worlds']['pin']: tmp_path / 'missing.json'})
