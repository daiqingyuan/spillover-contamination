"""Tests of the scripts of the confirmatory experiment of the language-model variants study: the runner
(run_llm_variants_confirmatory_v01.py), the runner of the calculation without training (run_llm_variants_emulation_v01.py),
the two verifiers (verify_llm_variants_confirmatory_session_v01.py, verify_llm_variants_emulation_session_v01.py), the
prediction record (predict_llm_variants_confirmatory_v01.py), the analysis (analyze_llm_variants_confirmatory_v01.py) and the
bundle builder (build_llm_variants_confirmatory_colab_v01.py).
The worlds are built by the two world builders (the GSM-Symbolic worlds by the second builder, with the condition of
amendment A of the materials) with a small stand-in tokenizer; the GSM-Symbolic file is replaced by a stand-in file made
from templates of the study. The runners are called in the CPU test mode of the pilot runner of the
module (a small random model, two steps, six new tokens); the analysis is called on constructed arrays with known effects.
Nothing here is evidence. Run this file on its own: the test mode is fixed when the pilot runner of the module is imported.
"""
from pathlib import Path
import hashlib, io, itertools, json, os, re, shutil, subprocess, sys, zipfile, zlib

os.environ.update(LLM_PILOT_TEST='1', LLM_PILOT_TEST_STEPS='2', LLM_VARIANTS_TEST_LIMIT='6', PYTHONDONTWRITEBYTECODE='1')
for _name in ('LLM_PILOT_REHEARSAL', 'LLM_PILOT_TEST_FORCE_NONFINITE'):
    os.environ.pop(_name, None)

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import analyze_llm_variants_confirmatory_v01 as AN
import build_llm_variants_confirmatory_colab_v01 as CB
import llm_variants_templates_v02 as T2
import predict_llm_variants_confirmatory_v01 as PR
import prepare_llm_variants_confirmatory_worlds_v01 as C1
import prepare_llm_variants_symbolic_worlds_v02 as S2
import prepare_llm_variants_worlds_v01 as B1
import run_llm_variants_confirmatory_v01 as K
import run_llm_variants_emulation_v01 as G
import verify_llm_variants_confirmatory_session_v01 as CV
import verify_llm_variants_emulation_session_v01 as EV

X, A, R, P, S1 = K.X, K.A, K.R, G.P, S2.S1
MARKED = (3, 17, 40)                     # stand-in templates with a character that the stand-in tables do not give back
TWIN = AN.S.TWIN
FAMILIES = ('qwen3_17b', 'eurollm_17b', 'granite4_1b')
WORLDS = dict(a=[f'a_{i}' for i in range(11, 19)], b=[f'b_{i}' for i in range(11, 19)])
SYMBOLIC = dict(a=['a_21', 'a_22'], b=['b_21', 'b_22'])
SESSION, SYMBOLIC_SESSION, EMULATION_SESSION = 'qwen3_17b_variants_confirm_a1', 'granite4_1b_variants_symbolic', 'eurollm_17b_variants_emulation'


class Tok:
    """Stand-in tokenizer: words, single digits and single other characters, each with the white space before it; ids in the
    order of first appearance (0 padding, 1 the special first token), so that a table of pieces exists."""
    PATTERN = re.compile(r'\s*(?:[A-Za-z]+|[0-9]|[^\sA-Za-z0-9])')

    def __init__(self):
        self.vocab = {}

    def __call__(self, text, add_special_tokens=True, return_offsets_mapping=False):
        spans = [m.span() for m in self.PATTERN.finditer(text)]
        assert ''.join(text[a:b] for a, b in spans) == text
        out = dict(input_ids=([1] if add_special_tokens else []) + [self.vocab.setdefault(text[a:b], len(self.vocab) + 2) for a, b in spans])
        if return_offsets_mapping:
            out['offset_mapping'] = ([(0, 0)] if add_special_tokens else []) + spans
        return out

    def pieces(self):
        return ['', ''] + sorted(self.vocab, key=self.vocab.get)


def write_symbolic(folder, templates=72):
    """A stand-in for the GSM-Symbolic file: instances 0 to 5 of templates of the study, the solutions without annotations."""
    rows = []
    for j, n in enumerate(sorted(T2.BY_NUMBER)[:templates]):
        for k, it in enumerate(T2.instances(n, S1.INSTANCES)):
            question = it['q1'].replace('?', ' (\u20a3)?') if j in MARKED and k == 1 else it['q1']
            rows.append(dict(id=j, instance=k, original_id=j, question=question, answer=re.sub(r'<<[^<>]*>>', '', it['solution'])))
    path = folder / S1.SOURCE_FILE
    path.parent.mkdir(parents=True)
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    (folder / S1.RECORD).write_text(json.dumps(dict(files={S1.SOURCE_FILE: dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest())})))


@pytest.fixture(scope='module')
def worlds(tmp_path_factory):
    """Folder with worlds/, symbolic_worlds/ and pieces/: the twenty worlds of the two builders and the tables of the tokenizers."""
    assert R.TEST_MODE and X.TEST_LIMIT == 6 and R.TEST_STEPS == 2, 'run this file on its own'
    root = tmp_path_factory.mktemp('confirmatory')
    write_symbolic(root / 'gsm_symbolic')
    base, toks, source = B1.design(), {f: Tok() for f in FAMILIES}, S1.SOURCE
    S1.SOURCE = root / 'gsm_symbolic'
    try:
        man = C1.build(root / 'worlds', toks, dict(note='test'), base['families'], int(base['master_seed']), test=True)
        sym = S2.build(root / 'symbolic_worlds', toks, dict(note='test'), base['families'], int(base['master_seed']), lambda family, text: '\u20a3' not in text, test=True)
    finally:
        S1.SOURCE = source
    assert man['world_keys'] == WORLDS['a'] + WORLDS['b'] and sym['world_keys'] == SYMBOLIC['a'] + SYMBOLIC['b']
    t = sym['templates']                                                        # the condition of amendment A leaves the marked templates out
    assert (t['count'], t['usable_by_the_rule_of_the_first_build'], t['usable']) == (72, 72, 69) and t['left_out'] == {S2.REASON: list(MARKED)}
    assert not {S2.KEY_OFFSET + j for j in MARKED} & {u['template'] for w in sym['world_keys'] for u in json.loads((root / 'symbolic_worlds' / w / 'world_metadata.json').read_text())['units']}
    (root / 'pieces').mkdir()
    for f, tok in toks.items():
        assert len(tok.vocab) + 2 < A.TEST_EOS                                  # the ids stay below the vocabulary of the test model
        (root / 'pieces' / f'{f}.json').write_text(json.dumps(tok.pieces()))
    return root


def folder_of(world):
    return 'symbolic_worlds' if world in SYMBOLIC['a'] + SYMBOLIC['b'] else 'worlds'


def load(root, world):
    folder = root / folder_of(world) / world
    meta, texts = json.loads((folder / 'world_metadata.json').read_text()), json.loads((folder / 'texts.json').read_text())
    with np.load(folder / 'arrays.npz') as z:
        return meta, texts, {k: z[k] for k in z.files}


def pieces_of(root, family):
    return json.loads((root / 'pieces' / f'{family}.json').read_text())


def run(root, session, job, out):
    """One job of a session, by the runner of the session, in this process."""
    if session.endswith(G.SUFFIX):
        G.main(['--session', session, '--job', job, '--out', str(out), '--worlds', str(root / 'worlds')])
    else:
        folder = 'symbolic_worlds' if K.parts(session)[1] == 'symbolic' else 'worlds'
        K.main(['--session', session, '--job', job, '--out', str(out), '--worlds', str(root / folder), '--pieces', str(root / 'pieces')])
    return json.loads((Path(out) / 'jobs' / job / 'result.json').read_text())


# ---- worlds --------------------------------------------------------------------------------------------------------------------

def test_the_tables_must_give_a_gsm_symbolic_fragment_back():
    table = ['', ' ', '', '', '', '\ufffd', '\ufffd'] + [chr(i) for i in range(0x20a4)]                 # the piece of id 7 + n is the character n
    split = lambda text, add_special_tokens=True: dict(input_ids=[0] + [i for ch in text for i in ([5, 6] if ch == '\u20a3' else [7 + ord(ch)])])   # one character in two tokens whose pieces are not text
    whole = lambda text, add_special_tokens=True: dict(input_ids=[1] + [7 + ord(ch) for ch in text])                                             # a space before the text
    tok = dict(f=split, g=whole)
    gives = S2.gives_back(dict(f=table, g=table), tok)
    assert gives('f', 'A 5') and not gives('f', 'A \u20a35') and gives('g', 'A 5') and gives('g', 'A \u20a35')
    templates = {1: [dict(question='A', solution='5', answer=5), dict(question='A 5', solution='5 5', answer=55)], 2: [dict(question='A', solution='5', answer=5), dict(question='\u20a3', solution='5 5', answer=55)]}
    first = S1.usable
    S1.usable = lambda templates, tokenizers: (sorted(templates), {})
    try:
        assert S2.usable(templates, tok, gives) == ([1], {S2.REASON: [2]}, 2) and S2.usable(templates, dict(g=whole), gives) == ([1, 2], {}, 2)
    finally:
        S1.usable = first
    assert (S2.FOLDER, S2.PIN) != (S1.FOLDER, S1.PIN) and (S2.INDICES, S2.STREAM_UNITS, S2.KEY_OFFSET) == (S1.INDICES, S1.STREAM_UNITS, S1.KEY_OFFSET)


# ---- job lists ---------------------------------------------------------------------------------------------------------------

def test_the_sessions_and_their_job_lists():
    d = G.design()
    assert K.sessions(d) == [f'{f}_variants_{p}' for f in FAMILIES for p in K.PARTS] and len(K.sessions(d)) == 12 == d['sessions']['count']
    assert K.parts('eurollm_17b_variants_confirm_a2') == ('eurollm_17b', 'confirm_a2') and K.parts(SYMBOLIC_SESSION) == ('granite4_1b', 'symbolic')
    assert [K.worlds_of(d, p) for p in K.PARTS] == [[(w, 'a') for w in WORLDS['a'][:4]], [(w, 'a') for w in WORLDS['a'][4:]], [(w, 'b') for w in WORLDS['b']],
                                                    [(w, c) for c in 'ab' for w in SYMBOLIC[c]]]
    lists = {s: K.job_list(s, d) for s in K.sessions(d)}
    assert {K.parts(s)[1]: len(j) for s, j in lists.items()} == dict(confirm_a1=38, confirm_a2=38, confirm_b=74, symbolic=22)
    trainings = [j for jobs in lists.values() for j in jobs if j['kind'] == 'train' and 'same_as' not in j]
    assert len(trainings) == 432 == d['sessions']['trainings']['total'] and len({j['id'] for j in trainings}) == 432
    jobs = lists[SESSION]
    ids = [j['id'] for j in jobs]
    assert len(set(ids)) == 38 and ids[:5] == ['gate_qwen3_17b'] + [f'f_eval_qwen3_17b_{w}' for w in WORLDS['a'][:4]]
    assert ids[5:13] == [f'train_qwen3_17b_a_11_{p}_{r}' for r in ('r0', 'H') for p in ('C', 'Z', 'Z_complement', 'Q')] and ids[-2:] == ['train_qwen3_17b_a_14_Q_H', 'train_qwen3_17b_a_11_C_r0_again']
    assert jobs[-1]['same_as'] == 'train_qwen3_17b_a_11_C_r0' and jobs[5] == dict(id='train_qwen3_17b_a_11_C_r0', kind='train', stage='A', family='qwen3_17b', cell='a', world='a_11',
                                                                               policy='C', rate='r0', lr=d['families']['qwen3_17b']['learning_rate'])
    for f in FAMILIES:
        r0, strong = d['families'][f]['learning_rate'], d['learning_rates'][f]['H']
        assert K.rate_of(d, f, 'a', 'r0') == K.rate_of(d, f, 'b', 'r0') == r0 and K.rate_of(d, f, 'a', 'H') == strong['a'] == pytest.approx(10 * r0) and K.rate_of(d, f, 'b', 'H') == strong['b'] > r0
        assert all(j['lr'] == K.rate_of(d, f, j['cell'], j['rate']) for p in K.PARTS for j in lists[f'{f}_variants_{p}'] if j['kind'] == 'train')
    assert K.rate_of(d, 'eurollm_17b', 'b', 'H') == 1e-05 and K.rate_of(d, 'eurollm_17b', 'a', 'H') == 1e-06
    sym = [j for j in lists[SYMBOLIC_SESSION] if j['kind'] == 'train' and 'same_as' not in j]
    assert len(sym) == 16 and {j['rate'] for j in sym} == {'H'} and [j['cell'] for j in sym] == ['a'] * 8 + ['b'] * 8 and lists[SYMBOLIC_SESSION][-1]['id'] == 'train_granite4_1b_a_21_C_H_again'
    assert G.sessions(d) == [f + '_variants_emulation' for f in FAMILIES] and G.worlds(d) == WORLDS['a']
    emu = G.job_list(EMULATION_SESSION, d)
    ids = [j['id'] for j in emu]
    assert len(set(ids)) == 43 and ids[:9] == ['gate_eurollm_17b'] + [f'f_eval_eurollm_17b_{w}' for w in WORLDS['a']] and ids[9:13] == [f'emu_eurollm_17b_a_11_{p}' for p in K.POLICIES]
    assert ids[-2:] == ['emu_eurollm_17b_a_11_C_again', 'emu10_eurollm_17b_a_11_Z'] and emu[-2]['same_as'] == 'emu_eurollm_17b_a_11_C'
    assert all(j['lr'] == 1e-07 for j in emu if j['kind'] == 'emu') and emu[-1]['lr'] == pytest.approx(1e-06) and emu[-1]['scaled_job'] == 'emu_eurollm_17b_a_11_Z' and emu[-1]['kind'] == 'emu10'
    assert sum(1 for j in emu if j['kind'] in ('emu', 'emu10')) == d['emulation']['emulations']['per_family'] == 34
    for bad in (lambda: K.job_list('qwen3_17b_variants_confirm_c', d), lambda: K.job_list(EMULATION_SESSION, d), lambda: G.job_list(SESSION, d)):
        with pytest.raises(RuntimeError):
            bad()
    if K.DESIGN_SHA is None:                                                                             # before the freeze only the test mode runs
        env = {k: v for k, v in os.environ.items() if not k.startswith('LLM_PILOT_')}
        for script, session in (('run_llm_variants_confirmatory_v01.py', SESSION), ('run_llm_variants_emulation_v01.py', EMULATION_SESSION)):
            assert subprocess.run([sys.executable, str(SCRIPTS / script), '--session', session, '--list'], capture_output=True, text=True, env=env).returncode != 0


# ---- runners (CPU test mode) -------------------------------------------------------------------------------------------------

def test_a_training_job_is_the_training_of_the_pilot_runner_at_the_rate_of_the_design(worlds, tmp_path):
    job_id = 'train_eurollm_17b_b_13_Z_complement_H'
    rep = run(worlds, 'eurollm_17b_variants_confirm_b', job_id, tmp_path / 'mine')
    assert rep['status'] == 'passed' and rep['steps_completed'] == 2 and rep['final_state_sha256'] != rep['initial_state_sha256'] and rep['job']['lr'] == 1e-05 and rep['job']['cell'] == 'b'
    other, report = tmp_path / 'module' / 'jobs' / job_id, {}
    other.mkdir(parents=True)
    R.run_model_job(rep['job'], other, tmp_path / 'module', report, K.design())                         # the training branch of the frozen function, same job
    assert (report['final_state_sha256'], report['losses'], report['grad_norms_before_clipping'], report['learning_rates'], report['evaluation']['arrays'], report['intended_batches']) == \
           (rep['final_state_sha256'], rep['losses'], rep['grad_norms_before_clipping'], rep['learning_rates'], rep['evaluation']['arrays'], rep['intended_batches'])
    assert sorted(p.name for p in (tmp_path / 'mine/jobs' / job_id).iterdir()) == ['evaluation.npz', 'generation.npz', 'result.json', 'teacher_forced.npz']
    assert rep['generation']['limit'] == 6 and rep['pieces_sha256'] == R.file_sha(worlds / 'pieces/eurollm_17b.json') and rep['design_frozen'] is (K.DESIGN_SHA is not None)
    with pytest.raises(FileExistsError):
        run(worlds, 'eurollm_17b_variants_confirm_b', job_id, tmp_path / 'mine')                       # a job folder is written once
    sym = run(worlds, SYMBOLIC_SESSION, 'train_granite4_1b_b_22_Q_H', tmp_path / 'symbolic')
    assert sym['status'] == 'passed' and sym['job']['cell'] == 'b' and sym['job']['lr'] == 3e-07 and sym['worlds_manifest_sha256'] == R.file_sha(worlds / 'symbolic_worlds/manifest.json')
    assert sym['worlds_manifest_sha256'] != rep['worlds_manifest_sha256'] == R.file_sha(worlds / 'worlds/manifest.json')


def test_a_nonfinite_training_ends_as_nonfinite(worlds, tmp_path, monkeypatch):
    job_id = 'train_granite4_1b_a_17_Q_H'
    monkeypatch.setattr(R, 'TEST_FORCE_NONFINITE', job_id)
    rep = run(worlds, 'granite4_1b_variants_confirm_a2', job_id, tmp_path)
    assert rep['status'] == 'nonfinite' and rep['nonfinite']['stage'] == 'loss' and 'evaluation' not in rep and 'generation' not in rep
    assert sorted(p.name for p in (tmp_path / 'jobs' / job_id).iterdir()) == ['result.json']


def test_an_emulation_job_is_the_frozen_emulation_and_scales_its_displacement(worlds, tmp_path, monkeypatch):
    session, out = 'granite4_1b_variants_emulation', tmp_path / 'mine'
    z = run(worlds, session, 'emu_granite4_1b_a_12_Z', out)
    assert z['status'] == 'passed' and z['steps_completed'] == 2 and z['parameters_unchanged_by_emulation'] is True and z['job']['lr'] == 3e-08 and z['displacement_scale'] == 10
    assert len({z['initial_state_sha256'], z['final_state_sha256'], z['scaled_state_sha256']}) == 3 and z['displacement_norm'] > 0
    assert sorted(p.name for p in (out / 'jobs/emu_granite4_1b_a_12_Z').iterdir()) == ['evaluation.npz', 'evaluation_x10.npz', 'result.json']
    other, report = tmp_path / 'frozen' / 'jobs' / z['job']['id'], {}
    other.mkdir(parents=True)
    P.run_emulation(z['job'], other, tmp_path / 'frozen', report, G.design())                           # the frozen function, same job
    assert (report['final_state_sha256'], report['scaled_state_sha256'], report['losses'], report['evaluation']['arrays'], report['evaluation_scaled']['arrays']) == \
           (z['final_state_sha256'], z['scaled_state_sha256'], z['losses'], z['evaluation']['arrays'], z['evaluation_scaled']['arrays'])
    first = run(worlds, session, 'emu_granite4_1b_a_11_Z', out)
    direct = run(worlds, session, 'emu10_granite4_1b_a_11_Z', out)
    c = direct['scaled_comparison']
    assert direct['job']['lr'] == pytest.approx(3e-07) and c['of'] == 'emu_granite4_1b_a_11_Z' and c['displacement_norm_ratio'] == pytest.approx(10, rel=1e-5)
    assert c['max_abs_difference_loss_target'] < 1e-3 and 'evaluation_scaled' not in direct and first['evaluation_scaled']['finite'] is True
    f = run(worlds, session, 'f_eval_granite4_1b_a_12', out)
    assert f['status'] == 'passed' and f['initial_state_sha256'] == z['initial_state_sha256'] and f['evaluation']['finite'] is True
    monkeypatch.setattr(R, 'TEST_FORCE_NONFINITE', 'emu_granite4_1b_a_13_Q')
    bad = run(worlds, session, 'emu_granite4_1b_a_13_Q', out)
    assert bad['status'] == 'nonfinite' and 'evaluation' not in bad


# ---- verifiers (sessions of the test mode) -------------------------------------------------------------------------------------

NONFINITE = {SESSION: 'train_qwen3_17b_a_12_Q_H', SYMBOLIC_SESSION: None, EMULATION_SESSION: 'emu_eurollm_17b_a_14_Z_complement'}


def session_folder(root, base, session):
    """A run folder in the layout of an export (out/jobs, evidence) with every job of a session, run in the test mode; the job
    of NONFINITE is made to end non-finite."""
    module, d = (EV, G.design()) if session.endswith(G.SUFFIX) else (CV, K.design())
    jobs = (G if module is EV else K).job_list(session, d)
    folder, forced = base / (module.run_prefix(session) + 'test'), NONFINITE[session]
    R.TEST_FORCE_NONFINITE = forced or ''
    try:
        statuses = {job['id']: run(root, session, job['id'], folder / 'out')['status'] for job in jobs}
    finally:
        R.TEST_FORCE_NONFINITE = ''
    assert statuses == {job['id']: 'nonfinite' if job['id'] == forced else 'passed' for job in jobs}
    (folder / 'evidence').mkdir()
    for name, value in (('run.json', dict(run_id=folder.name, zip_sha256=None, started_utc=R.now())), ('gpu.json', dict(name='none (test mode)')), ('job_list.json', {session: jobs}),
                        ('jobs_completed.json', dict(count=len(jobs) - 1, ended='all jobs', nonfinite=[forced] if forced else []))):
        (folder / 'evidence' / name).write_text(json.dumps(value))
    return folder


@pytest.fixture(scope='module')
def runs(worlds, tmp_path_factory):
    base = tmp_path_factory.mktemp('runs')
    return {s: session_folder(worlds, base, s) for s in (SESSION, SYMBOLIC_SESSION, EMULATION_SESSION)}


def verify(root, session, folder):
    if session.endswith(G.SUFFIX):
        d = G.design()
        G.open_worlds(d, root / 'worlds')
        return EV.verify(session, folder, d)
    d, part = K.design(), K.parts(session)[1]
    K.open_worlds(d, part, root / ('symbolic_worlds' if part == 'symbolic' else 'worlds'))
    return CV.verify(session, folder, d, pieces_dir=root / 'pieces')


def changed(root, session, source, base, name, job, change):
    """The message with which the verifier refuses a copy of a run in which the record or the folder of one job is changed."""
    folder = base / name / source.name
    shutil.copytree(source, folder)
    path = folder / 'out/jobs' / job / 'result.json'
    report = json.loads(path.read_text())
    change(report, folder / 'out/jobs' / job)
    if path.parent.is_dir():
        path.write_text(json.dumps(report))
    with pytest.raises(RuntimeError) as error:
        verify(root, session, folder)
    return str(error.value)


def rewrite(folder, name, report, key, change):
    """Change the arrays of one file of a job and bring the hashes of its record in line."""
    with np.load(folder / name) as z:
        arrays = {k: z[k].copy() for k in z.files}
    arrays = change(arrays) or arrays
    np.savez(folder / name, **arrays)
    report[key].update(sha256=R.file_sha(folder / name), arrays={k: R.array_hash(v) for k, v in arrays.items()})


def other_file(name):
    def change(report, folder):
        with np.load(folder / name) as z:
            ev = {k: z[k].copy() for k in z.files}
        ev['loss_target'][0] += 0.5
        np.savez(folder / name, **ev)
    return change


def test_the_verifier_accepts_a_training_session_and_refuses_changes(worlds, runs, tmp_path):
    rec = verify(worlds, SESSION, runs[SESSION])
    assert rec['status'] == 'passed' and rec['complete'] and rec['test_mode'] and rec['jobs'] == 38 and rec['nonfinite_jobs'] == [NONFINITE[SESSION]] and rec['part'] == 'confirm_a1'
    assert rec['repeat'] == dict(job='train_qwen3_17b_a_11_C_r0_again', of='train_qwen3_17b_a_11_C_r0', identical=True, status='passed') and rec['started_utc'] is not None
    models = 4 + 32 - 1 + 1                                                # the released weights on four worlds, the trainings that passed, the repeat
    g = rec['generation']
    assert g['different'] == 0 and g['positions'] >= models * 64 and sum(g['stop_reasons'].values()) == models * 64 and g['new_tokens'] <= models * 64 * 6
    assert len(rec['result_sha256']) == 38 and rec['checks'] > 500 and rec['pieces_sha256'] == R.file_sha(worlds / 'pieces/qwen3_17b.json')
    refused = lambda name, job, change: changed(worlds, SESSION, runs[SESSION], tmp_path, name, job, change)
    job, first = 'train_qwen3_17b_a_13_Z_complement_H', 'train_qwen3_17b_a_11_C_r0'

    def shorter(arrays):                                                       # the last new token of the longest generation is dropped
        n = np.diff(arrays['gen_offsets'])
        i = int(np.argmax(n))
        assert n[i] >= 2
        arrays['gen_ids'] = np.delete(arrays['gen_ids'], arrays['gen_offsets'][i + 1] - 1)
        arrays['gen_offsets'][i + 1:] -= 1

    assert 'Evaluation file differs from its report' in refused('file', 'f_eval_qwen3_17b_a_11', other_file('evaluation.npz'))
    assert 'F evaluation did not pass' in refused('released', 'f_eval_qwen3_17b_a_12', lambda rep, _: rep.__setitem__('final_state_sha256', '0' * 64))
    assert 'Job record of another job' in refused('job', job, lambda rep, _: rep['job'].__setitem__('lr', 1e-07))
    assert 'Log of a job malformed' in refused('rate', job, lambda rep, _: rep['learning_rates'].__setitem__(1, 0.5))
    assert 'Batches or seed differ from the world' in refused('seed', job, lambda rep, _: rep.__setitem__('training_seed', 1))
    assert 'the state did not change' in refused('state', job, lambda rep, _: rep.__setitem__('final_state_sha256', rep['initial_state_sha256']))
    assert 'token-piece table or end-of-sequence ids' in refused('table', job, lambda rep, _: rep.__setitem__('pieces_sha256', '0' * 64))
    assert 'did not stop where the stop rule stops it' in refused('short', job, lambda rep, folder: rewrite(folder, 'generation.npz', rep, 'generation', shorter))
    assert 'Runner, design or worlds of a job differ' in refused('runner', job, lambda rep, _: rep.__setitem__('variants_pilot_runner_sha256', '0' * 64))
    assert 'The repeat within the run differs' in refused('repeat', first + '_again', lambda rep, _: rep['losses'].__setitem__(0, rep['losses'][0] + 1e-9))
    assert 'The repeat within the run differs' in refused('repeat2', first + '_again', lambda rep, _: rep.__setitem__('final_state_sha256', '0' * 64))
    assert 'does not hold every job' in refused('gone', job, lambda rep, folder: shutil.rmtree(folder))
    assert 'Learning rate or status' in refused('status', NONFINITE[SESSION], lambda rep, _: rep.__setitem__('status', 'failed'))
    with pytest.raises(RuntimeError) as error:                                 # a run is a run of its session
        verify(worlds, 'qwen3_17b_variants_confirm_a2', runs[SESSION])
    assert 'job list of the run differs' in str(error.value)
    with pytest.raises(RuntimeError) as error:
        CV.main(['--session', SESSION, '--export', str(tmp_path)])
    assert 'no test mode' in str(error.value)


def test_the_verifier_reads_the_cell_of_every_job_of_a_symbolic_session(worlds, runs, tmp_path):
    rec = verify(worlds, SYMBOLIC_SESSION, runs[SYMBOLIC_SESSION])
    assert rec['status'] == 'passed' and rec['jobs'] == 22 and rec['part'] == 'symbolic' and rec['nonfinite_jobs'] == [] and rec['worlds_manifest_sha256'] == R.file_sha(worlds / 'symbolic_worlds/manifest.json')
    assert sum(rec['generation']['stop_reasons'].values()) == (4 + 16 + 1) * 64
    message = changed(worlds, SYMBOLIC_SESSION, runs[SYMBOLIC_SESSION], tmp_path, 'cell', 'train_granite4_1b_b_21_Z_H', lambda rep, _: rep['job'].__setitem__('cell', 'a'))
    assert 'Job record of another job' in message


def test_the_verifier_accepts_a_session_of_the_calculation_without_training_and_refuses_changes(worlds, runs, tmp_path):
    rec = verify(worlds, EMULATION_SESSION, runs[EMULATION_SESSION])
    assert rec['status'] == 'passed' and rec['complete'] and rec['test_mode'] and rec['jobs'] == 43 and rec['nonfinite_jobs'] == [NONFINITE[EMULATION_SESSION]] and rec['scaled_nonfinite_jobs'] == []
    assert rec['repeat'] == dict(job='emu_eurollm_17b_a_11_C_again', of='emu_eurollm_17b_a_11_C', identical=True, status='passed') and rec['checks'] > 500
    assert rec['scaled_comparison']['of'] == 'emu_eurollm_17b_a_11_Z' and rec['scaled_comparison']['displacement_norm_ratio'] == pytest.approx(10, rel=1e-5)
    refused = lambda name, job, change: changed(worlds, EMULATION_SESSION, runs[EMULATION_SESSION], tmp_path, name, job, change)
    job, first = 'emu_eurollm_17b_a_16_Q', 'emu_eurollm_17b_a_11_C'
    assert 'Emulation incomplete, or without a displacement' in refused('weights', job, lambda rep, _: rep.__setitem__('parameters_unchanged_by_emulation', False))
    assert 'Scaled state of a job malformed' in refused('scaled', job, lambda rep, _: rep.__setitem__('scaled_state_sha256', rep['final_state_sha256']))
    assert 'Scaled evaluation file differs from its report' in refused('file', job, other_file('evaluation_x10.npz'))
    assert 'Log of a job malformed' in refused('rate', job, lambda rep, _: rep['learning_rates'].__setitem__(0, 1e-06))
    assert 'Job record of another job' in refused('job', job, lambda rep, _: rep['job'].__setitem__('lr', 1e-06))
    assert 'Runner, design or worlds of a job differ' in refused('runner', job, lambda rep, _: rep.__setitem__('precheck_runner_sha256', '0' * 64))
    assert 'The comparison at ten times the learning rate differs' in refused('ten', 'emu10_eurollm_17b_a_11_Z', lambda rep, _: rep['scaled_comparison'].__setitem__('max_abs_difference_loss_target', 0.5))
    assert 'The repeat within the run differs' in refused('repeat', first + '_again', lambda rep, _: rep.__setitem__('scaled_state_sha256', '0' * 64))
    assert 'does not hold every job' in refused('gone', job, lambda rep, folder: shutil.rmtree(folder))
    with pytest.raises(RuntimeError) as error:
        EV.main(['--session', EMULATION_SESSION, '--export', str(tmp_path)])
    assert 'no test mode' in str(error.value)


# ---- readings (constructed world-level numbers) ---------------------------------------------------------------------------------

def test_the_sign_flip_test_is_exact():
    def brute(values):
        n, m, count = len(values), abs(sum(values)) / len(values), 0
        for bits in range(2 ** n):
            flipped = abs(sum(v if bits >> i & 1 else -v for i, v in enumerate(values))) / n
            count += flipped >= m * (1 - 1e-12)
        return count / 2 ** n
    rng = np.random.default_rng(5)
    for n in (2, 3, 6, 8, 11):
        for shift in (0.0, 0.4, 1.5):
            v = list(rng.normal(shift, 1.0, n))
            t = AN.sign_flip(v)
            assert t['p'] == pytest.approx(brute(v), abs=1e-12) and t['mean'] == pytest.approx(np.mean(v)) and t['worlds'] == n and t['patterns'] == 2 ** n
    assert AN.sign_flip([-1.0, -2, -3, -4, -5, -6, -7, -8])['p'] == 2 / 256 and AN.sign_flip([1.0, 2, 3, 4, 5, 6])['p'] == 2 / 64 and AN.sign_flip([1.0, -1.0, 2.0, -2.0])['p'] == 1.0
    assert AN.sign_flip([0.0] * 8) == dict(mean=0.0, p=1.0, worlds=8, below_0=0, above_0=0, patterns=256)
    assert AN.sign_flip([-1.0] * 7 + [1.0])['p'] == pytest.approx(2 * (1 + 8) / 256)                     # at least as extreme: all of one sign, or one other
    for bad in ([1.0], [1.0, float('nan')]):
        with pytest.raises(RuntimeError):
            AN.sign_flip(bad)


def rows_of(tau, sigma_x, tau_q=None, sib=None, far=None):
    n = len(tau)
    tau_q, sib, far = tau_q or tau, sib or [0.0] * n, far or [0.0] * n
    return {f'w{i:02d}': dict(tau_half=tau[i], sigma_X_half=sigma_x[i], Ghat_half=tau[i] - sigma_x[i], tau_Q=tau_q[i], sigma_sib=sib[i], sigma_far=far[i],
                              sib_minus_far=sib[i] - far[i], sigma_X_Q=(sib[i] + 2 * far[i]) / 3) for i in range(n)}


def test_the_readings_follow_the_rules_of_the_design():
    tau = [-1.0, -1.2, -0.8, -1.1, -0.9, -1.3, -0.7, -1.0]
    half = [0.5 * t for t in tau]
    s = AN.stratum(rows_of(tau, half, sib=[0.4 * t for t in tau], far=[0.1 * t for t in tau]), -1)
    r = s['readings']
    assert s['evaluable'] and (r['E_half'], r['E_quarter'], r['B'], r['S']) == ('established',) * 4 and 'underestimates' in r['B_direction'] and r['S_direction'] == 'siblings favoured over far units'
    assert all(s['tests'][k]['p'] == 2 / 256 for k in ('tau_half', 'tau_Q', 'sigma_X_half', 'sib_minus_far'))
    p = s['pooled']
    assert p['lambda_X'] == pytest.approx(0.5) and p['G_over_tau'] == pytest.approx(0.5) and p['lambda_sib'] == pytest.approx(0.4) and p['lambda_far'] == pytest.approx(0.1)
    assert p['sib_minus_far_over_tau'] == pytest.approx(0.3) and p['lambda_X_Q'] == pytest.approx(0.2) and p['tau_half'] == pytest.approx(-1.0)
    assert all(lo == pytest.approx(v) == hi for (lo, hi), v in ((s['intervals'][k], p[k]) for k in ('lambda_X', 'G_over_tau', 'lambda_sib', 'lambda_far', 'sib_minus_far_over_tau')))
    worse = AN.stratum(rows_of(tau, [-0.3 * t for t in tau], sib=[-0.2 * t for t in tau], far=[0.1 * t for t in tau]), -1)['readings']
    assert worse['B'] == 'established' and 'overestimates' in worse['B_direction'] and worse['S'] == 'established' and worse['S_direction'] == 'far units favoured over siblings'
    mixed = AN.stratum(rows_of(tau, [0.2, -0.2, 0.1, -0.1, 0.3, -0.3, 0.05, -0.05]), -1)
    assert mixed['readings']['E_half'] == 'established' and mixed['readings']['B'] == 'not established' and mixed['readings']['B_direction'] is None and mixed['readings']['S'] == 'not established'
    assert mixed['intervals']['lambda_X'][0] < mixed['pooled']['lambda_X'] < mixed['intervals']['lambda_X'][1]
    assert AN.stratum(rows_of(tau, [0.2, -0.2, 0.1, -0.1, 0.3, -0.3, 0.05, -0.05]), -1)['intervals'] == mixed['intervals']                 # the same draws every time
    weak = AN.stratum(rows_of([-1.0, -1.2, -0.8, -1.1, -0.9, -1.3, -0.7, 9.0], half), -1)['readings']                # the premise does not hold: nothing is read
    assert (weak['E_half'], weak['B'], weak['E_quarter'], weak['S']) == ('not established', 'undetermined', 'not established', 'undetermined')
    harm = AN.stratum(rows_of([-t for t in tau], half), -1)['readings']
    assert (harm['E_half'], harm['B'], harm['E_quarter'], harm['S']) == ('opposite', 'undetermined', 'opposite', 'undetermined')
    split = AN.stratum(rows_of(tau, half, tau_q=[-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.1], sib=half), -1)['readings']   # half and quarter saturation are read apart
    assert (split['E_half'], split['B'], split['E_quarter'], split['S']) == ('established', 'established', 'not established', 'undetermined')
    accuracy = AN.stratum(rows_of([-t for t in tau], [-h for h in half]), 1)['readings']                             # a benefit is positive for an accuracy
    assert accuracy['E_half'] == 'established' and accuracy['B'] == 'established' and 'underestimates' in accuracy['B_direction']
    six = AN.stratum(rows_of(tau[:6], half[:6]), -1)
    assert six['evaluable'] and six['tests']['tau_half']['p'] == 2 / 64 and six['readings']['B'] == 'established'
    five = AN.stratum(rows_of(tau[:5], half[:5]), -1)
    assert not five['evaluable'] and set(five['readings'].values()) == {'not evaluable'} and 'tests' not in five and five['pooled']['lambda_X'] == pytest.approx(0.5)
    plain = AN.stratum(rows_of(tau[:2], half[:2]), -1, test=False)
    assert sorted(plain) == ['by_world', 'pooled', 'worlds'] and plain['worlds'] == ['w00', 'w01']
    assert AN.side(dict(p=0.04, mean=-1.0), -1) == 'benefit' and AN.side(dict(p=0.04, mean=-1.0), 1) == 'harm' and AN.side(dict(p=0.05, mean=-1.0), -1) is None and AN.side(dict(p=0.01, mean=0.0), -1) is None


def test_the_order_of_prediction_registration_and_training():
    prediction, reg = dict(created_utc='2026-12-01T03:00:00+00:00'), dict(design_sha256='d', prediction_record=dict(sha256='p'), registered_utc='2026-12-01T05:00:00.500000+00:00', registration_url='url')
    started = dict(one='2026-12-02T01:00:00+00:00', two='2026-12-01T06:00:00+00:00')
    order = AN.check_order(prediction, 'p', reg, 'd', started)
    assert order == dict(prediction_record_created_utc=prediction['created_utc'], registered_utc=reg['registered_utc'], first_training_run='two', first_training_run_started_utc=started['two'], registration_url='url')
    for bad in (lambda: AN.check_order(prediction, 'q', reg, 'd', started), lambda: AN.check_order(prediction, 'p', reg, 'e', started),
                lambda: AN.check_order(dict(created_utc='2026-12-01T05:30:00+00:00'), 'p', reg, 'd', started), lambda: AN.check_order(prediction, 'p', reg, 'd', dict(started, three='2026-12-01T04:59:00+00:00'))):
        with pytest.raises(RuntimeError):
            bad()


# ---- analysis (constructed arrays) -----------------------------------------------------------------------------------------------

EFFECT, CONTROL = dict(r0=0.05, H=0.4), dict(r0=0.9, H=0.7)
size = lambda j, rate: EFFECT[rate] * (1 + 0.05 * j)             # the fall of the loss of an exposed unit in the j-th world of a cell


def fabricate(root, run_dir, family, world, j, rates, share, sign=lambda j, rate: 1, nonfinite=()):
    """The jobs of one world in a run folder, with constructed arrays. Released weights: token losses 2 + noise. Control at a
    learning rate: those times CONTROL. Policy: the loss of every target token of an exposed unit changes by -sign * size; that
    of a target token of the sibling of an exposed unit by share(rate)[class of the token] times as much; nothing else
    changes. Teacher-forced tokens and generated answers are right for the exposed units of a policy and wrong elsewhere. The
    jobs in `nonfinite` end non-finite."""
    meta, texts, arrays = load(root, world)
    cell, pieces = meta['cell'], pieces_of(root, family)
    ids, off, start = arrays[f'{family}__unit_ids'], arrays[f'{family}__unit_offsets'], arrays[f'{family}__unit_target_start']
    tok_off = np.concatenate([[0], np.cumsum(np.diff(off) - 1)])
    target = [np.arange(tok_off[i] + start[i] - 1, tok_off[i + 1]) for i in range(64)]                # the positions that predict the target tokens
    tokens = [ids[off[i] + start[i]:off[i + 1]] for i in range(64)]                                  # the target tokens
    classes = [np.asarray(A.token_classes(cell, texts['units'][i][u['bounds'][0]:], [pieces[int(t)] for t in tokens[i]])) for i, u in enumerate(meta['units'])]
    reference = np.concatenate([ids[off[i] + 1:off[i + 1]] for i in range(64)]).astype(np.int32)
    base = 2 + np.random.default_rng(zlib.crc32(f'{family}_{world}'.encode())).random(tok_off[-1])

    def save(job, nll=None, right=()):
        folder = run_dir / 'jobs' / job
        folder.mkdir(parents=True)
        if nll is None:
            (folder / 'result.json').write_text(json.dumps(dict(status='nonfinite')))
            return
        nll, top = nll.astype(np.float32), reference + 1
        for i in right:
            top[target[i]] = reference[target[i]]
        new = [tokens[i] if i in right else tokens[TWIN[i]] for i in range(64)]                      # the answer of the sibling is another number
        files = dict(evaluation=('evaluation.npz', dict(token_nll=nll, token_offsets=tok_off, target_start=start,
                                                       loss_target=np.array([nll[target[i]].astype(np.float64).mean() for i in range(64)]))),
                     teacher_forced=(X.FILES['teacher_forced'], dict(token_argmax=top.astype(np.int32), token_offsets=tok_off, target_start=start)),
                     generation=(X.FILES['generation'], dict(gen_ids=np.concatenate(new).astype(np.int32), gen_offsets=np.concatenate([[0], np.cumsum([len(x) for x in new])]),
                                                             stop_reason=np.ones(64, dtype=np.int8), context_tokens=start)))
        rec = dict(status='passed')
        for key, (name, values) in files.items():
            np.savez(folder / name, **values)
            rec[key] = dict(file=name, sha256=R.file_sha(folder / name))
        (folder / 'result.json').write_text(json.dumps(rec))

    save(f'f_eval_{family}_{world}', base)
    for rate in rates:
        C, t = base * CONTROL[rate], size(j, rate) * sign(j, rate)
        for policy in K.POLICIES:
            job = f'train_{family}_{world}_{policy}_{rate}'
            if job in nonfinite:
                save(job)
                continue
            m, nll = arrays[f'mask_{policy}'].astype(int), C.copy()
            for u in range(64):
                if m[u]:
                    nll[target[u]] -= t
                elif m[TWIN[u]]:
                    nll[target[u]] -= t * np.array([share(rate)[A.CLASSES[c]] for c in classes[u]])
            save(job, nll, right=[u for u in range(64) if m[u]])


def fabricate_emulation(root, run_dir, family, share, not_finite=()):
    """A run folder of the calculation without training with constructed unit losses: exposure changes the loss of an exposed
    unit by -0.02 and that of its sibling by -share[1] * 0.02; at the scaled evaluation by -0.2 and -share[10] * 0.2. The
    scaled evaluation of the jobs in `not_finite` is marked as not finite."""
    rng = np.random.default_rng(zlib.crc32(('before_' + family).encode()))
    for world in WORLDS['a']:
        arrays = load(root, world)[2]

        def save(job, **files):
            folder = run_dir / 'jobs' / job
            folder.mkdir(parents=True)
            rec = dict(status='passed')
            for key, (name, values) in files.items():
                np.savez(folder / name, loss_target=values)
                rec[key] = dict(file=name, sha256=R.file_sha(folder / name), finite=not (key == 'evaluation_scaled' and job in not_finite))
            (folder / 'result.json').write_text(json.dumps(rec))
        F = 2 + rng.random(64)
        C = 0.7 * F
        save(f'f_eval_{family}_{world}', evaluation=('evaluation.npz', F))
        for policy in K.POLICIES:
            m = arrays[f'mask_{policy}'].astype(int)
            effect = lambda scale: -0.02 * scale * (m + share[scale] * (1 - m) * m[TWIN])
            save(f'emu_{family}_{world}_{policy}', evaluation=('evaluation.npz', C + effect(1)), evaluation_scaled=('evaluation_x10.npz', C + effect(10)))


def sibling_share(root, family, worlds, share, policies):
    """What the construction gives for sigma of the unexposed siblings over tau on the primary loss: over the policies and the
    worlds, the size-weighted mean of the mean share of the target tokens of the siblings of exposed units."""
    pieces, num, den = pieces_of(root, family), 0.0, 0.0
    for world in worlds:
        meta, texts, arrays = load(root, world)
        ids, off, start = arrays[f'{family}__unit_ids'], arrays[f'{family}__unit_offsets'], arrays[f'{family}__unit_target_start']
        weight = 1 + 0.05 * WORLDS['a'].index(world)                           # the sizes of the worlds
        for policy in policies:
            m, f = arrays[f'mask_{policy}'].astype(int), []
            for i, u in enumerate(meta['units']):
                if not m[i] and m[TWIN[i]]:
                    classes = A.token_classes('a', texts['units'][i][u['bounds'][0]:], [pieces[int(t)] for t in ids[off[i] + start[i]:off[i + 1]]])
                    f.append(np.mean([share[A.CLASSES[c]] for c in classes]))
            num, den = num + weight * np.mean(f), den + weight
    return float(num / den)


uniform = lambda s: (lambda rate: dict(other=s, results=s, answer=s))
QWEN_A = dict(other=0.6, results=0.1, answer=0.0)
LEFT_OUT = dict(a=['a_13', 'a_16'], b=['b_11', 'b_14', 'b_18'])
PLANS = {('qwen3_17b', 'a'): dict(share=lambda rate: QWEN_A), ('qwen3_17b', 'b'): dict(share=uniform(0.2)),
         ('eurollm_17b', 'a'): dict(share=lambda rate: uniform(0.4 if rate == 'r0' else 0.8)(rate), nonfinite={'train_eurollm_17b_a_13_Q_H', 'train_eurollm_17b_a_16_Z_H'}),
         ('eurollm_17b', 'b'): dict(share=uniform(-0.3), nonfinite={'train_eurollm_17b_b_11_C_r0', 'train_eurollm_17b_b_14_Z_complement_r0', 'train_eurollm_17b_b_18_Q_r0'}),
         ('granite4_1b', 'a'): dict(share=uniform(0.5), sign=lambda j, rate: (1 if j % 2 else -1) if rate == 'r0' else -1), ('granite4_1b', 'b'): dict(share=uniform(0.0))}
BEFORE = dict(qwen3_17b={1: 0.5, 10: 0.45}, eurollm_17b={1: 0.1, 10: 1.7}, granite4_1b={1: -0.4, 10: 0.5})
NOT_FINITE = {'emu_granite4_1b_a_12_Z_complement'}


@pytest.fixture(scope='module')
def constructed(worlds, tmp_path_factory):
    """Twelve constructed sessions, three constructed runs of the calculation without training, the prediction record of them
    and the analysis."""
    base = tmp_path_factory.mktemp('constructed')
    session_runs, before = {s: base / s for s in K.sessions(K.design())}, {f: base / f'before_{f}' for f in FAMILIES}
    for (family, cell), plan in PLANS.items():
        for j, world in enumerate(WORLDS[cell]):
            part = 'confirm_b' if cell == 'b' else 'confirm_a1' if j < 4 else 'confirm_a2'
            fabricate(worlds, session_runs[f'{family}{K.MARK}{part}'], family, world, j, K.RATES, **plan)
    for family in FAMILIES:
        for cell in 'ab':
            for j, world in enumerate(SYMBOLIC[cell]):
                fabricate(worlds, session_runs[f'{family}{K.MARK}symbolic'], family, world, j, ('H',), uniform(0.25))
        fabricate_emulation(worlds, before[family], family, BEFORE[family], NOT_FINITE if family == 'granite4_1b' else ())
    record = base / 'predictions.json'
    record.write_text(json.dumps(PR.predictions(before, worlds / 'worlds', worlds / 'pieces')))
    args = (session_runs, worlds / 'worlds', worlds / 'symbolic_worlds', worlds / 'pieces')
    return args, before, record, AN.analyze(*args, before, record)


def test_the_prediction_record_holds_the_constructed_predictions(constructed):
    _, _, path, _ = constructed
    rec = json.loads(path.read_text())
    assert rec['test_mode'] is True and rec['cell'] == 'a' and rec['rule'] == AN.PREDICTION and rec['verification_records_sha256'] is None and rec['verified_training_sessions_of_the_design'] == 0
    for family, share in BEFORE.items():
        for rate, scale in (('r0', 1), ('H', 10)):
            e = rec['families'][family][rate]
            if family == 'granite4_1b' and rate == 'H':
                assert e == dict(displacement_scale=10, available=False)
                continue
            assert e['available'] and e['displacement_scale'] == scale and e['worlds'] == WORLDS['a'] and sorted(e['by_world']) == WORLDS['a']
            assert e['lambda_X'] == pytest.approx(share[scale]) and e['measured_lambda_X_that_confirms'] == pytest.approx(sorted([share[scale] / 2, share[scale] * 2]))
            assert e['pooled']['tau_half'] == pytest.approx(-0.02 * scale) and e['sib_minus_far_over_tau'] == pytest.approx(share[scale]) and e['pooled']['lambda_far'] == pytest.approx(0, abs=1e-12)
            assert e['interval_lambda_X'] == pytest.approx([share[scale]] * 2)
    with pytest.raises(RuntimeError):
        PR.main(['--out', str(path)])                                          # a record is written once


def test_the_analysis_recovers_the_constructed_effects(worlds, constructed):
    _, _, record, res = constructed
    near = lambda v: pytest.approx(v, abs=2e-6)
    assert res['test_mode'] is True and res['max_identity_residual'] < 1e-9 and res['prediction_record_sha256'] == R.file_sha(record) and res['order'] is None
    assert res['nonfinite_jobs'] == sorted(PLANS[('eurollm_17b', 'a')]['nonfinite'] | PLANS[('eurollm_17b', 'b')]['nonfinite'])
    cell = res['families']['qwen3_17b']['cells']['a']
    for rate in K.RATES:
        mean_size = np.mean([size(j, rate) for j in range(8)])
        for name, s in dict(QWEN_A, primary=None, results_and_answer=None).items():
            p = cell[rate][name]
            assert p['worlds'] == WORLDS['a'] and p['left_out'] == [] and p['evaluable'] and p['pooled']['tau_half'] == near(-mean_size) and p['pooled']['tau_Q'] == near(-mean_size)
            assert p['by_world']['a_14']['tau_Z'] == near(-size(3, rate)) and p['by_world']['a_14']['tau_Z_complement'] == near(-size(3, rate)) and p['role'] == AN.ROLE.get(name, 'reported')
            if s is not None:                                               # a class: the share of the class
                assert p['pooled']['lambda_X'] == near(s) and p['pooled']['G_over_tau'] == near(1 - s) and p['pooled']['lambda_sib'] == near(s) and p['pooled']['lambda_far'] == near(0)
                assert p['pooled']['sib_minus_far_over_tau'] == near(s) and p['pooled']['lambda_X_Q'] == near(s / 3)        # 16 siblings and 32 far units
                assert p['readings']['B'] == ('established' if s else 'not established') and p['readings']['S'] == ('established' if s else 'not established')
        p = cell[rate]['primary']
        assert p['pooled']['lambda_X'] == near(sibling_share(worlds, 'qwen3_17b', WORLDS['a'], QWEN_A, ('Z', 'Z_complement')))
        assert p['pooled']['sib_minus_far_over_tau'] == near(sibling_share(worlds, 'qwen3_17b', WORLDS['a'], QWEN_A, ('Q',))) and 0.3 < p['pooled']['lambda_X'] < 0.6
        assert p['readings'] == dict(E_half='established', E_quarter='established', B='established', S='established',
                                     B_direction='the unexposed variants improve too: the audit underestimates the exposure effect', S_direction='siblings favoured over far units')
        assert p['tests']['tau_half']['p'] == p['tests']['sigma_X_half']['p'] == 2 / 256 and p['intervals']['lambda_X'][0] <= p['pooled']['lambda_X'] <= p['intervals']['lambda_X'][1]
        assert p['mean_control_loss'] == pytest.approx(CONTROL[rate] * p['mean_released_loss'], rel=1e-6) and 2.4 < p['mean_released_loss'] < 2.6
        g = cell[rate]['generated']
        assert g['pooled']['tau_half'] == 1.0 and g['pooled']['sigma_X_half'] == 0.0 and g['readings']['E_half'] == 'established' and g['readings']['B'] == 'not established' and g['role'] == 'secondary'
        groups = g['accuracy_by_group']
        assert groups['Z'] == dict(exposed=dict(units=256, policy=1.0, control=0.0, released=0.0), sibling=dict(units=256, policy=0.0, control=0.0, released=0.0))
        assert groups['Q']['far'] == dict(units=256, policy=0.0, control=0.0, released=0.0) and groups['Q']['exposed']['units'] == groups['Q']['sibling']['units'] == 128
        assert cell[rate]['forced_answer']['pooled']['tau_half'] == 1.0 and cell[rate]['forced_results']['role'] == 'reported'
    b = res['families']['qwen3_17b']['cells']['b']
    assert sorted(b['r0']) == sorted(AN.LOSSES['b'] + AN.ACCURACIES['b']) and b['H']['primary']['pooled']['lambda_X'] == near(0.2) and b['r0']['primary']['pooled']['G_over_tau'] == near(0.8)
    e = res['families']['eurollm_17b']['cells']
    assert e['a']['r0']['primary']['pooled']['lambda_X'] == near(0.4) and e['a']['r0']['primary']['worlds'] == WORLDS['a']
    strong = e['a']['H']['primary']                                             # two worlds with a non-finite training leave the learning rate
    assert strong['left_out'] == LEFT_OUT['a'] and strong['worlds'] == [w for w in WORLDS['a'] if w not in LEFT_OUT['a']] and strong['evaluable'] and strong['tests']['tau_half']['p'] == 2 / 64
    assert strong['pooled']['lambda_X'] == near(0.8) and strong['readings']['B'] == 'established'
    few = e['b']['r0']['primary']                                               # five worlds are too few
    assert few['left_out'] == LEFT_OUT['b'] and len(few['worlds']) == 5 and not few['evaluable'] and set(few['readings'].values()) == {'not evaluable'} and few['pooled']['lambda_X'] == near(-0.3)
    worse = e['b']['H']['primary']
    assert worse['pooled']['lambda_X'] == near(-0.3) and worse['pooled']['G_over_tau'] == near(1.3) and worse['readings']['B'] == 'established' and 'overestimates' in worse['readings']['B_direction']
    assert worse['readings']['S_direction'] == 'far units favoured over siblings'
    g = res['families']['granite4_1b']['cells']
    r = g['a']['r0']['primary']['readings']                                     # the sign of the effect changes from world to world: the premise does not hold
    assert (r['E_half'], r['B'], r['E_quarter'], r['S']) == ('not established', 'undetermined', 'not established', 'undetermined') and g['a']['r0']['primary']['pooled']['lambda_X'] == near(0.5)
    r = g['a']['H']['primary']['readings']
    assert (r['E_half'], r['B'], r['E_quarter'], r['S']) == ('opposite', 'undetermined', 'opposite', 'undetermined')
    r = g['b']['H']['primary']
    assert r['readings']['E_half'] == 'established' and r['readings']['B'] == 'not established' and r['readings']['S'] == 'not established' and r['pooled']['lambda_X'] == near(0)
    for family in FAMILIES:                                                     # GSM-Symbolic: described, not tested
        sym = res['symbolic'][family]
        assert sorted(sym['a']) == sorted(AN.SYMBOLIC_VALUES['a']) and sorted(sym['b']) == sorted(AN.SYMBOLIC_VALUES['b']) and 'results' not in sym['a']
        for c in 'ab':
            p = sym[c]['primary']
            assert p['worlds'] == SYMBOLIC[c] and 'tests' not in p and 'readings' not in p and p['pooled']['lambda_X'] == near(0.25) and p['pooled']['sib_minus_far_over_tau'] == near(0.25)
            assert sym[c]['generated']['pooled']['tau_half'] == 1.0


def test_the_summary_counts_the_models_and_their_directions(constructed):
    summary = constructed[3]['summary']
    under = 'the unexposed variants improve too: the audit underestimates the exposure effect'
    over = 'the unexposed variants get worse: the audit overestimates the exposure effect'
    for rate in K.RATES:
        a = summary['a'][rate]
        assert sorted(a) == ['generated', 'primary', 'results'] and a['primary']['role'] == 'main' and a['results']['role'] == a['generated']['role'] == 'secondary'
        assert a['primary']['E_half'] == dict(families=['qwen3_17b', 'eurollm_17b'], k=2, stated=True) and a['primary']['E_quarter']['k'] == 2
        assert a['primary']['B'] == dict(families=['qwen3_17b', 'eurollm_17b'], k=2, by_direction={under: ['qwen3_17b', 'eurollm_17b']}, stated=True, direction=under)
        assert a['primary']['S']['stated'] and a['primary']['S']['direction'] == 'siblings favoured over far units' and a['generated']['B']['k'] == 0 and a['generated']['E_half']['k'] == 3
        assert a['primary']['p_values']['granite4_1b']['tau_half'] > 0.05 if rate == 'r0' else a['primary']['p_values']['granite4_1b']['tau_half'] == 2 / 256
    b = summary['b']
    assert sorted(b['r0']) == ['generated', 'primary'] and b['r0']['primary']['E_half'] == dict(families=['qwen3_17b', 'granite4_1b'], k=2, stated=True)
    assert b['r0']['primary']['B'] == dict(families=['qwen3_17b'], k=1, by_direction={under: ['qwen3_17b']}, stated=False, direction=None) and b['r0']['primary']['p_values']['eurollm_17b'] is None
    assert b['H']['primary']['E_half']['k'] == 3 and b['H']['primary']['B'] == dict(families=['qwen3_17b', 'eurollm_17b'], k=2, by_direction={under: ['qwen3_17b'], over: ['eurollm_17b']},
                                                                              stated=False, direction=None)        # two models, two directions: not stated


def test_the_predictions_are_compared_with_the_measured_values(constructed):
    args, before, record, res = constructed
    pred = res['predictions']
    assert pred['evaluated'] and pred['confirmed'] == dict(r0=['qwen3_17b'], H=['qwen3_17b']) and pred['k_of_3'] == dict(r0=1, H=1)
    measured = {f: {rate: res['families'][f]['cells']['a'][rate]['primary']['pooled']['lambda_X'] for rate in K.RATES} for f in FAMILIES}
    for family in FAMILIES:
        for rate, scale in (('r0', 1), ('H', 10)):
            c = pred['families'][family][rate]
            assert c['displacement_scale'] == scale and c['lambda_X']['measured'] == measured[family][rate]
            if family == 'granite4_1b' and rate == 'H':                         # no finite losses at the scale: no prediction, not confirmed
                assert c['lambda_X']['predicted'] is None and c['predicted_over_measured'] is None and c['confirmed'] is False
                continue
            assert c['lambda_X']['predicted'] == pytest.approx(BEFORE[family][scale]) and c['predicted_over_measured'] == pytest.approx(BEFORE[family][scale] / measured[family][rate])
            assert c['sib_minus_far_over_tau']['predicted'] == pytest.approx(BEFORE[family][scale]) and c['tau_half']['predicted'] == pytest.approx(-0.02 * scale)
    q, e, g = (pred['families'][f] for f in FAMILIES)
    assert 0.5 < q['r0']['predicted_over_measured'] < 2 and 0.5 < q['H']['predicted_over_measured'] < 2 and q['r0']['worlds'] == WORLDS['a']
    assert e['r0']['predicted_over_measured'] == pytest.approx(0.25, abs=1e-5) and e['H']['predicted_over_measured'] == pytest.approx(2.125, abs=1e-5)           # outside 0.5 to 2 on either side
    assert e['H']['worlds'] == [w for w in WORLDS['a'] if w not in LEFT_OUT['a']]                                 # the worlds that enter the measured value
    assert g['r0']['predicted_over_measured'] == pytest.approx(-0.8, abs=1e-5) and g['r0']['confirmed'] is False                                              # the other sign
    without = AN.analyze(*args)                                                 # without runs of the calculation nothing is compared
    assert without['predictions'] == dict(evaluated=False, families={f: None for f in FAMILIES}, confirmed=None, k_of_3=None) and without['prediction_record_sha256'] is None
    assert without['summary'] == res['summary']
    with pytest.raises(RuntimeError):
        AN.analyze(*args, None, record)                                         # a prediction record needs its runs


def test_the_analysis_refuses_another_prediction_record(constructed, tmp_path):
    args, before, record, _ = constructed
    rec = json.loads(record.read_text())

    def refused(name, change):
        other = json.loads(json.dumps(rec))
        change(other)
        path = tmp_path / f'{name}.json'
        path.write_text(json.dumps(other))
        with pytest.raises(RuntimeError) as error:
            AN.analyze(*args, before, path)
        return str(error.value)
    assert 'The predictions differ from the prediction record: eurollm_17b, r0' in refused('number', lambda r: r['families']['eurollm_17b']['r0']['by_world']['a_15'].__setitem__('sigma_X_half', -0.004))
    assert 'The predictions differ from the prediction record: granite4_1b, H' in refused('there', lambda r: r['families']['granite4_1b']['H'].__setitem__('available', True))
    assert 'not the one of this design and of these runs' in refused('design', lambda r: r.__setitem__('design_sha256', '0' * 64))
    assert 'not the one of this design and of these runs' in refused('mode', lambda r: r.__setitem__('test_mode', False))
    assert 'not the one of this design and of these runs' in refused('rule', lambda r: r['rule'].__setitem__('ratio_max', 3.0))


def test_the_analysis_needs_every_session_and_the_rules_of_the_design(constructed, tmp_path):
    (session_runs, *folders), before, record, _ = constructed
    with pytest.raises(RuntimeError):
        AN.analyze({s: p for s, p in session_runs.items() if s != SYMBOLIC_SESSION}, *folders)
    with pytest.raises(RuntimeError):
        AN.analyze(session_runs, *folders, {f: p for f, p in before.items() if f != 'qwen3_17b'})
    out = tmp_path / 'RESULT.json'
    out.write_text('{}')
    with pytest.raises(RuntimeError):
        AN.main(['--out', str(out)])                                           # a result is written once
    d = K.design()
    read, rule = d['readings'], d['predictions']
    assert (read['level'], read['worlds'], read['min_worlds'], read['families_min']) == (AN.LEVEL, AN.WORLDS, AN.MIN_WORLDS, AN.FAMILIES_MIN) == (0.05, 8, 6, 2)
    assert {k: rule[k] for k in AN.PREDICTION} == AN.PREDICTION and rule['scales'] == dict(r0=1, H=P.SCALE) and read['intervals']['draws'] == AN.INTERVALS['draws'] == 10000


# ---- bundles and notebooks -----------------------------------------------------------------------------------------------------------

def test_the_bundles_and_the_notebooks(worlds):
    d = K.design()
    pieces = d['generation']['pieces']
    tables = {f"{pieces['folder']}/{spec['file']}": worlds / 'pieces' / f'{f}.json' for f, spec in pieces['files'].items()}
    built = {stage: CB.build(stage, require_frozen=False, worlds=worlds / 'worlds', symbolic=worlds / 'symbolic_worlds', files=tables) for stage in CB.STAGES}
    for stage, (payload, notebooks, manifest, instructions) in built.items():
        with zipfile.ZipFile(io.BytesIO(payload)) as z:
            names = sorted(z.namelist())
            checks = json.loads(z.read(CB.PREFIX + 'SOURCE_CHECKSUMS.json'))
            assert all(hashlib.sha256(z.read(CB.PREFIX + rel)).hexdigest() == digest for rel, digest in checks.items())
        assert names == sorted([CB.PREFIX + rel for rel in checks] + [CB.PREFIX + 'SOURCE_CHECKSUMS.json']) and checks == manifest['files'] and not any(n.endswith('texts.json') for n in names)
        assert manifest['mode'] == stage and manifest['zip_sha256'] == hashlib.sha256(payload).hexdigest() and manifest['design_sha256'] == R.file_sha(K.DESIGN)
        assert manifest['design_frozen'] is (K.DESIGN_SHA is not None) and manifest['zip_name'] in instructions and all(n in instructions for n in notebooks)
        for name, data in notebooks.items():
            nb = json.loads(data)
            code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
            session = next(s for s in manifest['sessions'] if repr([s]) in code[4])
            assert len(code) == 8 and manifest['zip_sha256'] in code[0] and manifest['notebooks'][name] == hashlib.sha256(data).hexdigest()
            assert f"RUNNER = PROJECT / '{EV.RUNNER if stage == 'emulation' else CV.RUNNER}'" in code[4] and (EV if stage == 'emulation' else CV).run_prefix(session) in code[0]
            assert ("kind'] in ('emu', 'emu10')" in code[5]) == (stage == 'emulation') and "ended='all jobs'" in code[5] and "'all jobs'" in code[6]
    _, notebooks, manifest, _ = built['emulation']
    assert list(notebooks) == [f'{166 + i}_colab_llm_variants_emulation_{f}_v01.ipynb' for i, f in enumerate(FAMILIES)] and manifest['sessions'] == {f + G.SUFFIX: 43 for f in FAMILIES}
    assert manifest['worlds'] == WORLDS['a'] and manifest['worlds_manifest_sha256'] == R.file_sha(worlds / 'worlds/manifest.json') and not any('token_pieces' in rel or 'b_1' in rel or 'symbolic' in rel for rel in manifest['files'])
    assert all(rel in manifest['files'] for rel in (EV.RUNNER, EV.DESIGN, EV.CONFIRMATORY_RUNNER, EV.PRECHECK_RUNNER, EV.PILOT_RUNNER, EV.EMULATION, CV.VARIANTS_PILOT_RUNNER, CV.ANSWERS))
    assert len([rel for rel in manifest['files'] if rel.endswith('arrays.npz')]) == 8
    _, notebooks, manifest, instructions = built['training']
    assert list(notebooks) == [f"{169 + 4 * i + k}_colab_llm_variants_confirm_{f}_{p.replace('confirm_', '')}_v01.ipynb" for i, f in enumerate(FAMILIES) for k, p in enumerate(K.PARTS)]
    assert list(manifest['sessions'].values()) == [38, 38, 74, 22] * 3 and manifest['worlds'] == dict(worlds=WORLDS['a'] + WORLDS['b'], symbolic=SYMBOLIC['a'] + SYMBOLIC['b'])
    assert manifest['worlds_manifest_sha256'] == dict(worlds=R.file_sha(worlds / 'worlds/manifest.json'), symbolic=R.file_sha(worlds / 'symbolic_worlds/manifest.json'))
    assert all(rel in manifest['files'] for rel in (CV.RUNNER, CV.DESIGN, CV.VARIANTS_PILOT_RUNNER, CV.PILOT_RUNNER, CV.ANSWERS, *tables)) and EV.RUNNER not in manifest['files']
    assert len([rel for rel in manifest['files'] if rel.endswith('arrays.npz')]) == 20 and 'not distributed' in manifest['distribution'] and 'GSM-Symbolic' in instructions
    assert manifest['prediction_record_sha256'] is None and manifest['registration_record_sha256'] is None                  # a test build carries no registration
    assert CB.REGISTRATION == AN.REGISTRATION == d['registration']['record'] and d['symbolic']['folder'] == S2.FOLDER and d['symbolic']['pin'] == S2.PIN
    if K.DESIGN_SHA is None:
        for stage in CB.STAGES:
            with pytest.raises(RuntimeError):
                CB.build(stage)                                                 # nothing is built for a design that is not frozen


def test_the_training_bundle_needs_the_registered_prediction_record(tmp_path):
    d, d_raw = K.design(), K.DESIGN.read_bytes()
    design_sha, name = hashlib.sha256(d_raw).hexdigest(), d['emulation']['prediction_record']['path']

    def records(prediction, registration):
        root = tmp_path / str(len(list(tmp_path.iterdir())))
        for rel, value in ((name, prediction), (CB.REGISTRATION, registration)):
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(json.dumps(value))
        return root, hashlib.sha256((root / name).read_bytes()).hexdigest()
    prediction = dict(design_sha256=design_sha, test_mode=False, design_frozen=True, created_utc='2026-12-01T03:00:00+00:00')
    sha = hashlib.sha256(json.dumps(prediction).encode()).hexdigest()
    registration = dict(design_sha256=design_sha, prediction_record=dict(path=name, sha256=sha), registered_utc='2026-12-01T05:00:00+00:00', registration_url='url')
    root, _ = records(prediction, registration)
    reg_raw, pred_raw = CB.read_registration(d_raw, d, root)
    assert json.loads(reg_raw) == registration and json.loads(pred_raw) == prediction
    for bad in (records(dict(prediction, created_utc='2026-12-01T05:00:01+00:00'), registration), records(dict(prediction, test_mode=True), registration),
                records(prediction, dict(registration, design_sha256='0' * 64)), records(prediction, dict(registration, prediction_record=dict(path=name, sha256='0' * 64)))):
        with pytest.raises(RuntimeError):
            CB.read_registration(d_raw, d, bad[0])
