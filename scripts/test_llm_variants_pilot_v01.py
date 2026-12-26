"""Tests of the scripts of the pilot with training of the language-model variants study: the answers module
(llm_variants_answers_v01.py), the check of the token-piece tables (build_llm_variants_token_pieces_v01.py), the runner
(run_llm_variants_pilot_v01.py), the verifier (verify_llm_variants_pilot_session_v01.py), the analysis
(analyze_llm_variants_pilot_v01.py) and the bundle builder (build_llm_variants_pilot_colab_v01.py).
The worlds are built with a small stand-in tokenizer and stand-in MGSM files; the runner is called in the CPU test mode of
the pilot runner of the module (a small random model, two steps, six new tokens); the analysis is called on constructed
arrays with known effects. Nothing here is evidence. Run this file on its own: the test mode is fixed when the pilot runner
of the module is imported.
"""
from pathlib import Path
import hashlib, io, json, os, re, shutil, subprocess, sys, zipfile, zlib

os.environ.update(LLM_PILOT_TEST='1', LLM_PILOT_TEST_STEPS='2', LLM_VARIANTS_TEST_LIMIT='6', PYTHONDONTWRITEBYTECODE='1')
for _name in ('LLM_PILOT_REHEARSAL', 'LLM_PILOT_TEST_FORCE_NONFINITE'):
    os.environ.pop(_name, None)

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import analyze_llm_variants_pilot_v01 as N
import build_llm_variants_token_pieces_v01 as T
import prepare_llm_variants_worlds_v01 as B
import run_llm_variants_pilot_v01 as X
import verify_llm_variants_pilot_session_v01 as Y
from test_llm_variants_precheck_v01 import write_mgsm

A, R, S = X.A, X.R, N.S
FAMILIES = ('qwen3_17b', 'eurollm_17b', 'granite4_1b')
CELLS = dict(a=['a_01', 'a_02', 'a_03'], b=['b_01', 'b_02', 'b_03'])
SESSION = 'qwen3_17b_variants_pilot_a'


class Tok:
    """Stand-in tokenizer: words, single digits and single other characters, each with the white space before it; ids in the
    order of first appearance (0 padding, 1 the special first token), so that a table of pieces exists."""
    PATTERN = re.compile(r'\s*(?:[A-Za-z]+|[0-9]|[^\sA-Za-z0-9])')

    def __init__(self):
        self.vocab = {}

    def __call__(self, text, add_special_tokens=True, return_offsets_mapping=False):
        spans = [m.span() for m in self.PATTERN.finditer(text)]
        assert ''.join(text[a:b] for a, b in spans) == text
        out = dict(input_ids=[1] + [self.vocab.setdefault(text[a:b], len(self.vocab) + 2) for a, b in spans])
        if return_offsets_mapping:
            out['offset_mapping'] = [(0, 0)] + spans
        return out

    def pieces(self):
        return ['', ''] + sorted(self.vocab, key=self.vocab.get)


@pytest.fixture(scope='module')
def worlds(tmp_path_factory):
    """(folder with worlds/ and pieces/, worlds manifest): the twelve worlds of the builder and the tables of the tokenizers."""
    assert R.TEST_MODE and X.TEST_LIMIT == 6 and R.TEST_STEPS == 2, 'run this file on its own'
    root = tmp_path_factory.mktemp('pilot')
    write_mgsm(root / 'mgsm')
    toks = {f: Tok() for f in FAMILIES}
    manifest = B.build(root / 'worlds', toks, dict(note='test'), root / 'mgsm', test=True)
    (root / 'pieces').mkdir()
    for f, tok in toks.items():
        assert len(tok.vocab) + 2 < A.TEST_EOS                                  # the ids stay below the vocabulary of the test model
        (root / 'pieces' / f'{f}.json').write_text(json.dumps(tok.pieces()))
    return root, manifest


def load(root, key):
    folder = root / 'worlds' / key
    meta, texts = json.loads((folder / 'world_metadata.json').read_text()), json.loads((folder / 'texts.json').read_text())
    with np.load(folder / 'arrays.npz') as z:
        return meta, texts, {k: z[k] for k in z.files}


def pieces_of(root, family):
    return json.loads((root / 'pieces' / f'{family}.json').read_text())


def run(root, session, job, out):
    X.main(['--session', session, '--job', job, '--out', str(out), '--worlds', str(root / 'worlds'), '--pieces', str(root / 'pieces')])
    return json.loads((Path(out) / 'jobs' / job / 'result.json').read_text())


# ---- answers module ----------------------------------------------------------------------------------------------------------

def test_stop_rule_and_scoring():
    stops = lambda cell, text: A.stop_reason(cell, False, text, 1, 99)
    assert [stops('b', t) for t in (' 87', ' 87\n', ' 87.', ' 87.\n', ' 87.5', ' 87.5 ', ' 1,234', ' 1,234 x', ' The 3 scores', ' -')] == [None, 'answer', None, 'answer', None, 'answer', None, 'answer', 'answer', None]
    assert [stops('a', t) for t in ('3+4 = <<3+4=7>>7.\n#### 7', 'x\n#### 7\n', '####7.', '####7. ', '#### $7 and #### 8 ', 'no marker 12 ')] == [None, 'answer', None, 'answer', 'answer', None]
    assert A.stop_reason('a', True, '#### 7\n', 3, 99) == 'eos' and A.stop_reason('a', False, 'text', 5, 5) == 'limit' and A.stop_reason('b', False, ' 8 ', 5, 5) == 'answer'
    assert [A.answer_of('b', t) for t in (' 87', ' 87.5 ', ' 1,234 x', 'none', ' -5\n', ' The 3 scores add to 87')] == ['87', '87.5', '1234', None, '-5', '3']
    assert [A.answer_of('a', t) for t in ('#### 87', 'x 12 #### 1,200.', '#### $7 and #### 8 ', '12 and 13', '####7')] == ['87', '1200', None, None, '7']
    assert [A.correct('b', t, 87) for t in (' 87', ' 87.0', ' 87.5', ' 88', ' 087', 'none', ' 8,7')] == [True, True, False, False, True, False, True]
    assert A.correct('a', 'The sum is 80+7 = <<80+7=87>>87.\n#### 87', 87) and not A.correct('a', 'The sum is 87.', 87) and not A.correct('a', '#### 86\n#### 87', 87)
    assert [A.begins_with_answer('b', t, 87) for t in (' 87', ' 8700 kilograms', ' 87.5', ' 0087', ' 78', ' 8', ' -87', 'none')] == [True, True, True, True, False, False, False, False]
    assert A.begins_with_answer('a', 'x\n#### 870', 87) and not A.begins_with_answer('a', '870\n#### 78', 87) and A.begins_with_answer('b', ' -52', -5) and not A.begins_with_answer('b', ' 52', -5)
    table = [' 8', '7', '\n', 'x', '####', ' and']
    assert A.text_of(table, [4, 0, 1, 99, -1]) == '#### 87'                                      # an id outside the table has an empty piece
    assert A.replay('b', table, [0, 1, 2, 3], {5}, 16) == (3, 'answer') and A.replay('b', table, [0, 1, 1, 1], {5}, 3) == (3, 'limit')
    assert A.replay('b', table, [3, 5, 0], {5}, 16) == (2, 'eos') and A.replay('a', table, [0, 1, 2], {5}, 16) == (None, None)
    assert A.replay('a', table, [3, 4, 0, 1, 2, 3], {5}, 16) == (5, 'answer')


def test_token_classes():
    target = 'The scores add up to 83+84 = <<83+84=167>>167.\nHalf is 167/2 = <<167/2=83>>83 points.\n#### 83'
    pieces = Tok.PATTERN.findall(target)
    classes = A.token_classes('a', target, pieces)
    named = [(p, A.CLASSES[c]) for p, c in zip(pieces, classes) if A.CLASSES[c] != 'other']
    assert named == [('1', 'results'), ('6', 'results'), ('7', 'results'), ('8', 'results'), ('3', 'results'), (' 8', 'answer'), ('3', 'answer')]
    assert len(classes) == len(pieces) and A.token_classes('a', target, ['The scores add up to 83+84 = <<83+84=', '167>>167.\nHalf is 167/2 = <<167/2=83', '>>83 points.\n####', ' 83']) == [2, 0, 2, 1]
    assert A.token_classes('b', ' 83', [' ', '8', '3']) == [2, 1, 1] and A.class_spans('b', ' 83') == dict(results=[], answer=[(1, 3)])
    for bad in (lambda: A.token_classes('a', target, pieces[:-1]), lambda: A.token_classes('a', target + '\nmore', pieces + ['\n', 'more']), lambda: A.class_spans('b', ' 83 points'),
                lambda: A.token_classes('a', '<<1+1=2>>2\n#### 2', ['<<1+1=2>>2\n#### 2'])):
        with pytest.raises(RuntimeError):
            bad()


def test_the_tables_give_the_fragments_of_the_worlds(worlds, tmp_path):
    root, _ = worlds
    keys = [w for cell in CELLS.values() for w in cell]
    for f in FAMILIES:
        assert T.check_worlds(f, pieces_of(root, f), worlds=root / 'worlds', keys=keys) == dict(fragments=1920, targets=384, sequence_start_space=False)
    table = pieces_of(root, FAMILIES[0])
    _, _, arrays = load(root, 'a_01')
    broken = list(table)
    broken[int(arrays[f'{FAMILIES[0]}__unit_ids'][5])] += '!'
    with pytest.raises(RuntimeError):
        T.check_worlds(FAMILIES[0], broken, worlds=root / 'worlds', keys=keys)
    assert A.load_pieces(root / 'pieces' / f'{FAMILIES[0]}.json', hashlib.sha256((root / 'pieces' / f'{FAMILIES[0]}.json').read_bytes()).hexdigest()) == table
    with pytest.raises(RuntimeError):
        A.load_pieces(root / 'pieces' / f'{FAMILIES[0]}.json', '0' * 64)


# ---- runner (CPU test mode) --------------------------------------------------------------------------------------------------

def test_the_job_list_of_a_session(worlds):
    root, man = worlds
    d = X.design()
    X.open_worlds(d, root / 'worlds')
    assert X.sessions(d) == [f'{f}_variants_pilot_{c}' for f in FAMILIES for c in 'ab'] and X.parts(SESSION) == ('qwen3_17b', 'a')
    jobs = X.job_list(SESSION, d, man)
    ids = [j['id'] for j in jobs]
    assert len(ids) == len(set(ids)) == 50 and ids[:4] == ['gate_qwen3_17b'] + [f'f_eval_qwen3_17b_{w}' for w in CELLS['a']]
    assert ids[4:13] == [f'train_qwen3_17b_a_01_{p}_lr{i}' for i in (0, 1, 2) for p in ('C', 'Z', 'Q')] and ids[-2:] == ['train_qwen3_17b_a_03_Q_lr4', 'train_qwen3_17b_a_01_C_lr0_again']
    assert jobs[-1]['same_as'] == 'train_qwen3_17b_a_01_C_lr0' and jobs[4] == dict(id='train_qwen3_17b_a_01_C_lr0', kind='train', stage='A', family='qwen3_17b', cell='a', world='a_01',
                                                                                 policy='C', lr_index=0, lr=d['families']['qwen3_17b']['learning_rate'])
    rates = [j['lr'] for j in jobs if j['kind'] == 'train' and j['world'] == 'a_02' and j['policy'] == 'Z']
    assert rates == d['learning_rates']['qwen3_17b'] and rates[1] == pytest.approx(10 * rates[0])
    assert [j['world'] for j in X.job_list('granite4_1b_variants_pilot_b', d, man)[1:4]] == CELLS['b']
    with pytest.raises(RuntimeError):
        X.job_list('qwen3_17b_variants_pilot_c', d, man)
    if X.DESIGN_SHA is None:                                                                             # before the freeze only the test mode runs
        env = {k: v for k, v in os.environ.items() if not k.startswith('LLM_PILOT_')}
        assert subprocess.run([sys.executable, str(SCRIPTS / 'run_llm_variants_pilot_v01.py'), '--session', SESSION, '--list'], capture_output=True, text=True, env=env).returncode != 0


def test_a_training_job_is_the_training_of_the_pilot_runner_and_keeps_three_evaluations(worlds, tmp_path):
    root, man = worlds
    job_id = 'train_eurollm_17b_b_02_Z_lr3'
    rep = run(root, 'eurollm_17b_variants_pilot_b', job_id, tmp_path / 'mine')
    assert rep['status'] == 'passed' and rep['steps_completed'] == 2 and rep['final_state_sha256'] != rep['initial_state_sha256'] and rep['job']['lr'] == 1e-05
    other, report = tmp_path / 'module' / 'jobs' / job_id, {}
    other.mkdir(parents=True)
    R.run_model_job(rep['job'], other, tmp_path / 'module', report, X.design())                         # the training branch of the frozen function, same job
    assert (report['final_state_sha256'], report['losses'], report['grad_norms_before_clipping'], report['learning_rates'], report['evaluation']['arrays'], report['intended_batches']) == \
           (rep['final_state_sha256'], rep['losses'], rep['grad_norms_before_clipping'], rep['learning_rates'], rep['evaluation']['arrays'], rep['intended_batches'])
    meta, _, arrays = load(root, 'b_02')
    folder = tmp_path / 'mine/jobs' / job_id
    ev, forced, gen = (dict(np.load(folder / n)) for n in ('evaluation.npz', 'teacher_forced.npz', 'generation.npz'))
    starts = arrays['eurollm_17b__unit_target_start']
    assert forced['token_argmax'].dtype == np.int32 and forced['token_argmax'].shape == ev['token_nll'].shape and np.array_equal(forced['token_offsets'], ev['token_offsets'])
    assert np.array_equal(gen['context_tokens'], starts) and gen['gen_offsets'].shape == (65,) and 64 <= len(gen['gen_ids']) <= 64 * 6 and rep['generation']['limit'] == 6
    assert rep['generation']['stop_reasons'] == {r: int((gen['stop_reason'] == k).sum()) for k, r in enumerate(A.REASONS)} and rep['generation']['nonfinite_steps'] == 0
    assert rep['generation']['agreement_with_teacher_forced']['positions'] >= 64 and rep['pieces_sha256'] == R.file_sha(root / 'pieces/eurollm_17b.json')
    with pytest.raises(FileExistsError):
        run(root, 'eurollm_17b_variants_pilot_b', job_id, tmp_path / 'mine')                           # a job folder is written once


def small_model():
    import torch
    model, _ = R.load_model('qwen3_17b', X.design())
    return torch, model


def test_the_teacher_forced_pass_and_the_generation_follow_the_model(worlds):
    root, _ = worlds
    torch, model = small_model()
    R.STATE.update(worlds_dir=root / 'worlds', manifest=json.loads((root / 'worlds/manifest.json').read_text()))
    meta, arrays = R.load_world('a_02')
    units, starts = R.sequences(arrays, 'qwen3_17b', 'unit'), arrays['qwen3_17b__unit_target_start']
    ev = R.evaluate(torch, model, units, starts, [u['bounds'][1] - u['bounds'][0] for u in meta['units']])
    top, again = X.teacher_forced(torch, model, units)
    assert np.array_equal(again, ev['token_nll']) and top.shape == again.shape
    off = ev['token_offsets']
    with torch.no_grad():
        for i in (0, 9, 63):                                                                             # the unit alone, without padding
            alone = model(input_ids=torch.as_tensor(units[i][None])).logits[0, :-1].argmax(dim=-1).numpy()
            assert np.array_equal(alone, top[off[i]:off[i + 1]])
    pieces, limit = pieces_of(root, 'qwen3_17b'), 5
    contexts = [u[:int(s)] for u, s in zip(units, starts)]
    gen, bad = X.generate(torch, model, contexts, pieces, 'a', limit, {A.TEST_EOS})
    assert bad == 0 and np.array_equal(gen['context_tokens'], starts)
    with torch.no_grad():
        for i in (0, 31):                                                                                # every new token is the most probable one after the tokens before it
            new = gen['gen_ids'][gen['gen_offsets'][i]:gen['gen_offsets'][i + 1]]
            seq = list(contexts[i])
            for t in new:
                assert int(model(input_ids=torch.as_tensor([seq])).logits[0, -1].argmax()) == t
                seq.append(int(t))
            assert A.replay('a', pieces, new, {A.TEST_EOS}, limit) == (len(new), A.REASONS[int(gen['stop_reason'][i])])
    first = [int(gen['gen_ids'][gen['gen_offsets'][i]]) for i in range(64)]
    assert first == [int(top[off[i] + int(starts[i]) - 1]) for i in range(64)]                           # the first new token is the teacher-forced token at the first target position
    agree = X.agreement(units, starts, top, off, gen)
    assert agree['different'] == 0 and agree['positions'] >= 64


class Scripted:
    """A model that puts the largest logit on the next token of a script, whatever the input."""
    def __init__(self, torch, script, size=64):
        self.torch, self.script, self.size, self.calls = torch, script, size, []

    def __call__(self, input_ids, attention_mask):
        assert input_ids.shape[0] == 1 and bool(attention_mask.all())
        self.calls.append(input_ids[0].tolist())
        logits = self.torch.zeros(1, input_ids.shape[1], self.size)
        logits[0, -1, self.script[len(self.calls) - 1]] = 5.0
        return type('Out', (), dict(logits=logits))()


def test_the_generation_stops_by_the_rule_and_one_unit_at_a_time():
    import torch
    table = [' 8', '7', '\n', 'x', '####', ' and', '<end>']
    script = [3, 4, 0, 1, 2] + [3, 6] + [3, 3, 3, 3, 3]           # unit 0: x #### 87 newline (answer); unit 1: x then the end token; unit 2: five tokens (limit)
    model = Scripted(torch, script)
    contexts = [np.array([10, 11]), np.array([12]), np.array([13, 14, 15])]
    gen, bad = X.generate(torch, model, contexts, table, 'a', 5, {6})
    assert gen['gen_ids'].tolist() == script and gen['gen_offsets'].tolist() == [0, 5, 7, 12] and gen['stop_reason'].tolist() == [A.REASONS.index(r) for r in ('answer', 'eos', 'limit')] and bad == 0
    assert gen['gen_ids'].dtype == np.int32 and gen['context_tokens'].tolist() == [2, 1, 3]
    assert model.calls[0] == [10, 11] and model.calls[4] == [10, 11, 3, 4, 0, 1] and model.calls[5] == [12] and model.calls[7] == [13, 14, 15]      # the whole sequence at every step
    units, starts = [np.array([10, 11, 3, 4, 0, 9]), np.array([12, 3, 6]), np.array([13, 14, 15, 3, 3])], [2, 1, 3]
    top, offsets = np.array([0, 3, 4, 0, 1, 3, 5, 0, 0, 3, 7], dtype=np.int32), np.array([0, 5, 7, 11])
    # unit 0: the generation follows the reference for 3 tokens and leaves it at the fourth (1 instead of 9): 4 positions, the teacher-forced token differs at none
    # unit 1: 2 positions, the second differs (6 generated, 5 forced); unit 2: 2 reference tokens, 2 positions, the second differs
    assert X.agreement(units, starts, top, offsets, gen) == dict(positions=8, different=2)


def test_a_nonfinite_training_ends_as_nonfinite(worlds, tmp_path, monkeypatch):
    root, _ = worlds
    job_id = 'train_granite4_1b_a_01_Q_lr4'
    monkeypatch.setattr(R, 'TEST_FORCE_NONFINITE', job_id)
    rep = run(root, 'granite4_1b_variants_pilot_a', job_id, tmp_path)
    assert rep['status'] == 'nonfinite' and rep['nonfinite']['stage'] == 'loss' and rep['steps_completed'] == 1 and 'evaluation' not in rep and 'generation' not in rep
    assert sorted(p.name for p in (tmp_path / 'jobs' / job_id).iterdir()) == ['result.json']


# ---- verifier (a session of the test mode) -------------------------------------------------------------------------------------

NONFINITE_JOB = 'train_qwen3_17b_a_02_Q_lr4'


@pytest.fixture(scope='module')
def session_run(worlds, tmp_path_factory):
    """A run folder in the layout of an export (out/jobs, evidence) with the 50 jobs of one session, run in the test mode; one
    training job is made to end non-finite."""
    root, man = worlds
    d = X.design()
    X.open_worlds(d, root / 'worlds')
    jobs = X.job_list(SESSION, d, man)
    folder = tmp_path_factory.mktemp('run') / (Y.run_prefix(SESSION) + 'test')
    R.TEST_FORCE_NONFINITE = NONFINITE_JOB
    try:
        statuses = {job['id']: run(root, SESSION, job['id'], folder / 'out')['status'] for job in jobs}
    finally:
        R.TEST_FORCE_NONFINITE = ''
    assert statuses == {job['id']: 'nonfinite' if job['id'] == NONFINITE_JOB else 'passed' for job in jobs}
    (folder / 'evidence').mkdir()
    for name, value in (('run.json', dict(run_id=folder.name, zip_sha256=None)), ('gpu.json', dict(name='none (test mode)')), ('job_list.json', {SESSION: jobs}),
                        ('jobs_completed.json', dict(count=len(jobs) - 1, ended='all jobs', nonfinite=[NONFINITE_JOB]))):
        (folder / 'evidence' / name).write_text(json.dumps(value))
    return folder


def verify(root, folder):
    d = X.design()
    X.open_worlds(d, root / 'worlds')
    return Y.verify(SESSION, folder, d, pieces_dir=root / 'pieces')


def rewrite(folder, key, report, change):
    """Change the arrays of one evaluation file of a job and bring the hashes of its record in line."""
    name = 'evaluation.npz' if key == 'evaluation' else X.FILES[key]
    with np.load(folder / name) as z:
        arrays = {k: z[k].copy() for k in z.files}
    arrays = change(arrays) or arrays
    np.savez(folder / name, **arrays)
    report[key].update(sha256=R.file_sha(folder / name), arrays={k: R.array_hash(v) for k, v in arrays.items()})


def test_the_verifier_accepts_the_session_and_refuses_changes(worlds, session_run, tmp_path):
    root, _ = worlds
    rec = verify(root, session_run)
    assert rec['status'] == 'passed' and rec['complete'] and rec['test_mode'] and rec['jobs'] == 50 and rec['nonfinite_jobs'] == [NONFINITE_JOB] and rec['cell'] == 'a'
    assert rec['repeat'] == dict(job='train_qwen3_17b_a_01_C_lr0_again', of='train_qwen3_17b_a_01_C_lr0', identical=True, status='passed')
    g = rec['generation']
    models = 3 + 45 - 1 + 1                                                # the released weights on three worlds, the trainings that passed, the repeat
    assert g['limit'] == 6 and g['different'] == 0 and g['positions'] >= models * 64 and sum(g['stop_reasons'].values()) == models * 64 and g['new_tokens'] <= models * 64 * 6
    assert len(rec['result_sha256']) == 50 and rec['checks'] > 500 and rec['pieces_sha256'] == R.file_sha(root / 'pieces/qwen3_17b.json')

    def changed(name, job, change):
        folder = tmp_path / name / session_run.name
        shutil.copytree(session_run, folder)
        path = folder / 'out/jobs' / job / 'result.json'
        report = json.loads(path.read_text())
        change(report, folder / 'out/jobs' / job)
        path.write_text(json.dumps(report))
        with pytest.raises(RuntimeError) as error:
            verify(root, folder)
        return str(error.value)

    job, first = 'train_qwen3_17b_a_03_Z_lr2', 'train_qwen3_17b_a_01_C_lr0'

    def other_losses(report, folder):
        with np.load(folder / 'evaluation.npz') as z:
            ev = {k: z[k].copy() for k in z.files}
        ev['loss_target'][0] += 0.5
        np.savez(folder / 'evaluation.npz', **ev)

    def shorter(arrays):                                                       # the last new token of the longest generation is dropped
        n = np.diff(arrays['gen_offsets'])
        i = int(np.argmax(n))
        assert n[i] >= 2
        arrays['gen_ids'] = np.delete(arrays['gen_ids'], arrays['gen_offsets'][i + 1] - 1)
        arrays['gen_offsets'][i + 1:] -= 1

    def other_reason(arrays):
        arrays['stop_reason'][7] = (arrays['stop_reason'][7] + 1) % 3

    def other_token(arrays):                                                   # the teacher-forced token at the first target position of unit 0
        arrays['token_argmax'][arrays['target_start'][0] - 1] += 1

    assert 'Evaluation file differs from its report' in changed('file', 'f_eval_qwen3_17b_a_01', other_losses)
    assert 'Log of a job malformed' in changed('rate', job, lambda rep, _: rep['learning_rates'].__setitem__(1, 0.5))
    assert 'Batches or seed differ from the world' in changed('seed', job, lambda rep, _: rep.__setitem__('training_seed', 1))
    assert 'the state did not change' in changed('state', job, lambda rep, _: rep.__setitem__('final_state_sha256', rep['initial_state_sha256']))
    assert 'token-piece table or end-of-sequence ids' in changed('table', job, lambda rep, _: rep.__setitem__('pieces_sha256', '0' * 64))
    assert 'did not stop where the stop rule stops it' in changed('short', job, lambda rep, folder: rewrite(folder, 'generation', rep, shorter))
    assert 'did not stop where the stop rule stops it' in changed('reason', job, lambda rep, folder: rewrite(folder, 'generation', rep, other_reason))
    assert 'Counts of the generation differ from its record' in changed('count', job, lambda rep, _: rep['generation'].__setitem__('new_tokens', 1))
    assert 'differs from its recomputation' in changed('forced', job, lambda rep, folder: rewrite(folder, 'teacher_forced', rep, other_token))
    assert 'Arrays of teacher_forced differ from their report' in changed('hash', job, lambda rep, folder: rep['teacher_forced']['arrays'].__setitem__('token_argmax', '0' * 64))
    assert 'The repeat within the run differs' in changed('repeat', first + '_again', lambda rep, _: rep['losses'].__setitem__(0, rep['losses'][0] + 1e-9))
    assert 'The repeat within the run differs' in changed('repeat2', first + '_again', lambda rep, _: rep.__setitem__('final_state_sha256', '0' * 64))
    assert 'does not hold every job' in changed('gone', job, lambda rep, folder: shutil.rmtree(folder.parent / 'train_qwen3_17b_a_03_Q_lr2'))
    assert 'Learning rate or status' in changed('status', NONFINITE_JOB, lambda rep, _: rep.__setitem__('status', 'failed'))


def test_the_released_weights_are_compared_with_the_calculation_without_training(session_run, tmp_path):
    before = tmp_path / 'before'
    for w in CELLS['a']:
        (before / 'jobs' / f'f_eval_qwen3_17b_{w}').mkdir(parents=True)
        shutil.copy(session_run / 'out/jobs' / f'f_eval_qwen3_17b_{w}' / 'evaluation.npz', before / 'jobs' / f'f_eval_qwen3_17b_{w}' / 'evaluation.npz')
    same = Y.compare_released(session_run, 'qwen3_17b', CELLS['a'], before, 'gpu one', 'gpu one')
    assert same['identical_in_every_world'] and same['same_gpu_model'] and all(v == dict(identical=True, max_abs_difference=0.0) for v in same['worlds'].values())
    path = before / 'jobs/f_eval_qwen3_17b_a_02/evaluation.npz'
    with np.load(path) as z:
        ev = {k: z[k].copy() for k in z.files}
    ev['token_nll'][3] += np.float32(0.25)
    np.savez(path, **ev)
    other = Y.compare_released(session_run, 'qwen3_17b', CELLS['a'], before, 'gpu two', 'gpu one')
    assert not other['identical_in_every_world'] and not other['same_gpu_model'] and other['worlds']['a_02']['identical'] is False
    assert other['worlds']['a_02']['max_abs_difference'] == pytest.approx(0.25, abs=1e-6) and other['worlds']['a_01']['identical'] is True


# ---- analysis (constructed arrays) -----------------------------------------------------------------------------------------------

EFFECT = (0.05, 0.2, 0.45, 0.9, 1.2)                       # the loss of every target token of an exposed unit falls by this much, by learning rate
TWIN = np.arange(64) ^ 1


def fabricate(root, run_dir, family, cell, share, control, nonfinite=(), positive=()):
    """A run folder with constructed arrays. Released weights: token losses 2 + noise. Control at learning rate i: those times
    control[i]. Policy: the loss of every target token of an exposed unit falls by EFFECT[i]; that of a target token of the
    sibling of an exposed unit by share(i)[class of the token] * EFFECT[i]; nothing else changes. Teacher-forced tokens and
    generated answers are right for the exposed units of a policy; for their siblings the teacher-forced tokens of the class
    results are right; everything else is wrong. The jobs in `nonfinite` end non-finite; the effect has the other sign in the
    (world, policy, learning rate index) of `positive`."""
    rng = np.random.default_rng(zlib.crc32(f'{family}_{cell}'.encode()))
    pieces, results = pieces_of(root, family), A.CLASSES.index('results')
    for world in CELLS[cell]:
        meta, texts, arrays = load(root, world)
        ids, off, start = arrays[f'{family}__unit_ids'], arrays[f'{family}__unit_offsets'], arrays[f'{family}__unit_target_start']
        tok_off = np.concatenate([[0], np.cumsum(np.diff(off) - 1)])
        target = [np.arange(tok_off[i] + start[i] - 1, tok_off[i + 1]) for i in range(64)]                # the positions that predict the target tokens
        tokens = [ids[off[i] + start[i]:off[i + 1]] for i in range(64)]                                  # the target tokens
        classes = [np.asarray(A.token_classes(cell, texts['units'][i][u['bounds'][0]:], [pieces[int(t)] for t in tokens[i]])) for i, u in enumerate(meta['units'])]
        reference = np.concatenate([ids[off[i] + 1:off[i + 1]] for i in range(64)]).astype(np.int32)
        base = 2 + rng.random(tok_off[-1])

        def save(job, nll=None, right=(), partly=()):
            folder = run_dir / 'jobs' / job
            folder.mkdir(parents=True)
            if nll is None:
                (folder / 'result.json').write_text(json.dumps(dict(status='nonfinite')))
                return
            nll, top = nll.astype(np.float32), reference + 1
            for i in right:
                top[target[i]] = reference[target[i]]
            for i in partly:
                top[target[i][classes[i] == results]] = reference[target[i][classes[i] == results]]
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
            rec['generation'].update(new_tokens=int(sum(len(x) for x in new)), stop_reasons=dict(eos=0, answer=64, limit=0), nonfinite_steps=0,
                                     agreement_with_teacher_forced=dict(positions=64, different=0))
            (folder / 'result.json').write_text(json.dumps(rec))

        save(f'f_eval_{family}_{world}', base)
        for i in range(5):
            C = base * control[i]
            for policy in X.POLICIES:
                job = f'train_{family}_{world}_{policy}_lr{i}'
                if job in nonfinite:
                    save(job)
                    continue
                m = arrays[f'mask_{policy}'].astype(int)
                t, nll = EFFECT[i] * (-1 if (world, policy, i) in positive else 1), C.copy()
                for u in range(64):
                    if m[u]:
                        nll[target[u]] -= t
                    elif m[TWIN[u]]:
                        nll[target[u]] -= t * np.array([share(i)[A.CLASSES[c]] for c in classes[u]])
                save(job, nll, right=[u for u in range(64) if m[u]], partly=[u for u in range(64) if not m[u] and m[TWIN[u]]])


def fabricate_precheck(root, run_dir, family, share):
    """A run folder of the calculation without training with constructed unit losses: exposure changes the loss of an exposed
    unit by -0.02 and that of its sibling by -share * 0.02; ten times that at the scaled evaluation."""
    rng = np.random.default_rng(zlib.crc32(family.encode()))
    for world in CELLS['a'] + CELLS['b']:
        _, _, arrays = load(root, world)

        def save(job, **files):
            folder = run_dir / 'jobs' / job
            folder.mkdir(parents=True)
            rec = dict(status='passed')
            for key, (name, values) in files.items():
                np.savez(folder / name, loss_target=values)
                rec[key] = dict(file=name, sha256=R.file_sha(folder / name), finite=True)
            (folder / 'result.json').write_text(json.dumps(rec))
        F = 2 + rng.random(64)
        C = 0.7 * F
        save(f'f_eval_{family}_{world}', evaluation=('evaluation.npz', F))
        save(f'emu_{family}_{world}_C', evaluation=('evaluation.npz', C), evaluation_scaled=('evaluation_x10.npz', C))
        for policy in ('Z', 'Q'):
            m = arrays[f'mask_{policy}'].astype(int)
            effect = -0.02 * m - share * 0.02 * (1 - m) * m[TWIN]
            save(f'emu_{family}_{world}_{policy}', evaluation=('evaluation.npz', C + effect), evaluation_scaled=('evaluation_x10.npz', C + 10 * effect))


def sibling_share(root, family, cell, share, policy):
    """What the construction gives for sigma of the siblings over tau on the primary loss: the mean, over the siblings of
    exposed units and the worlds, of the mean share of the target tokens of the sibling."""
    pieces, per_world = pieces_of(root, family), []
    for world in CELLS[cell]:
        meta, texts, arrays = load(root, world)
        ids, off, start, m = arrays[f'{family}__unit_ids'], arrays[f'{family}__unit_offsets'], arrays[f'{family}__unit_target_start'], arrays[f'mask_{policy}'].astype(int)
        f = []
        for i, u in enumerate(meta['units']):
            if not m[i] and m[TWIN[i]]:
                classes = A.token_classes(cell, texts['units'][i][u['bounds'][0]:], [pieces[int(t)] for t in ids[off[i] + start[i]:off[i + 1]]])
                f.append(np.mean([share[A.CLASSES[c]] for c in classes]))
        per_world.append(np.mean(f))
    return float(np.mean(per_world))


def control_tau_rel(root, run_dir, family, cell, i):
    """tau_rel and the mean control loss of a learning rate, from the files of the run."""
    num = den = 0.0
    means = []
    for world in CELLS[cell]:
        m = load(root, world)[2]['mask_Z'].astype(bool)
        c, z = (np.load(run_dir / 'jobs' / f'train_{family}_{world}_{p}_lr{i}' / 'evaluation.npz')['loss_target'] for p in ('C', 'Z'))
        num, den = num + (z[m] - c[m]).sum(), den + c[m].sum()
        means.append(c)
    return num / den, float(np.concatenate(means).mean())


@pytest.fixture(scope='module')
def constructed(worlds, tmp_path_factory):
    """Six constructed sessions and three constructed runs of the calculation without training; the analysis of them."""
    root, _ = worlds
    base = tmp_path_factory.mktemp('constructed')
    a = lambda i: dict(other=0.6, results=0.1, answer=0.0)
    b_weak, b_grows = (lambda i: dict(answer=0.1, other=0.1)), (lambda i: dict(answer=0.1 if i == 0 else 0.3, other=0.1 if i == 0 else 0.3))
    level = (0.9, 0.7, 0.6, 0.65, 0.8)
    plans = {('qwen3_17b', 'a'): dict(share=a, control=level), ('qwen3_17b', 'b'): dict(share=b_grows, control=level),
             ('eurollm_17b', 'a'): dict(share=a, control=level, nonfinite={'train_eurollm_17b_a_02_Q_lr2'}), ('eurollm_17b', 'b'): dict(share=b_grows, control=level),
             ('granite4_1b', 'a'): dict(share=a, control=(0.9, 0.7, 0.9, 1.0, 1.2), positive={('a_03', 'Q', 0)}), ('granite4_1b', 'b'): dict(share=b_weak, control=level)}
    runs = {}
    for (family, cell), plan in plans.items():
        runs[f'{family}{X.MARK}{cell}'] = base / f'{family}_{cell}'
        fabricate(root, runs[f'{family}{X.MARK}{cell}'], family, cell, **plan)
    before = {}
    for family, share in zip(FAMILIES, (0.5, 0.3, 1.5)):
        before[family] = base / f'before_{family}'
        fabricate_precheck(root, before[family], family, share)
    return runs, before, N.analyze(runs, root / 'worlds', root / 'pieces', before)


def test_the_analysis_recovers_the_constructed_effects(worlds, constructed):
    root, _ = worlds
    runs, _, res = constructed
    near = lambda v: pytest.approx(v, abs=2e-6)
    cell = res['families']['qwen3_17b']['cells']['a']
    assert cell['worlds'] == CELLS['a'] and [r['lr'] for r in cell['rates']] == X.design()['learning_rates']['qwen3_17b'] and all(r['complete'] for r in cell['rates'])
    shares = dict(other=0.6, results=0.1, answer=0.0)
    for i, rate in enumerate(cell['rates']):
        for name, s in dict(shares, results_and_answer=None, primary=None).items():
            p = rate['loss'][name]
            assert p['half']['tau'] == near(-EFFECT[i]) and p['quarter']['tau'] == near(-EFFECT[i]) and p['tau_negative_in_every_record']
            if s is not None:                                               # a class: the share of the class
                assert p['half']['lambda_X'] == near(s) and p['half']['recovery_G'] == near(1 - s + p['half']['bG_over_tau']) and p['half']['direct_share'] == near(1 - s) and p['quarter']['lambda_sib'] == near(s) and p['quarter']['lambda_far'] == near(0)
                assert p['quarter']['sib_minus_far_over_tau'] == near(s) and p['quarter']['lambda_X'] == near(s / 3)        # 4 siblings and 8 far units per stratum
        p = rate['loss']['primary']
        assert p['half']['lambda_X'] == near(sibling_share(root, 'qwen3_17b', 'a', shares, 'Z')) and p['quarter']['sib_minus_far_over_tau'] == near(sibling_share(root, 'qwen3_17b', 'a', shares, 'Q'))
        assert 0.0 < rate['loss']['results_and_answer']['half']['lambda_X'] < 0.1                        # a mixture of the classes results (0.1) and answer (0)
        tau_rel, mean_control = control_tau_rel(root, runs['qwen3_17b_variants_pilot_a'], 'qwen3_17b', 'a', i)
        assert p['tau_rel'] == pytest.approx(tau_rel) and rate['mean_control_loss'] == pytest.approx(mean_control) and p['mean_control_loss'] == pytest.approx(mean_control)
        assert rate['control_over_released'] == pytest.approx((0.9, 0.7, 0.6, 0.65, 0.8)[i], rel=1e-6) and rate['control_ratio'] == pytest.approx((1, 1, 1, 0.65 / 0.6, 0.8 / 0.6)[i], rel=1e-6)
        assert sorted(p['by_world']) == CELLS['a'] and p['by_world']['a_02']['Q']['lambda_far'] == near(0) and p['by_world']['a_02']['Z']['tau'] == near(-EFFECT[i])
        acc = rate['accuracy']
        assert acc['forced_answer']['half'] == dict(tau=1.0, sigma_X=0.0) and acc['forced_answer']['quarter'] == dict(tau=1.0, sigma_X=0.0, sigma_sib=0.0, sigma_far=0.0)
        assert acc['forced_results']['half'] == dict(tau=1.0, sigma_X=1.0) and acc['forced_results']['quarter'] == dict(tau=1.0, sigma_X=pytest.approx(1 / 3), sigma_sib=1.0, sigma_far=0.0)
        assert acc['generated']['half'] == dict(tau=1.0, sigma_X=0.0) and acc['generated']['control'] == 0.0 and acc['generated']['released'] == 0.0
        prefix = acc['generated_prefix']['groups']['Z']                       # the answer of a sibling may begin with the digits of the answer of the unit
        assert prefix['exposed']['policy'] == 1.0 and 0.0 <= prefix['sibling']['policy'] == prefix['sibling']['control'] < 0.5 and acc['generated_prefix']['control'] >= acc['generated']['control']
        groups = acc['forced_results']['groups']
        assert groups['Z'] == dict(exposed=dict(units=96, policy=1.0, control=0.0, released=0.0), sibling=dict(units=96, policy=1.0, control=0.0, released=0.0))
        assert groups['Q']['far'] == dict(units=96, policy=0.0, control=0.0, released=0.0) and groups['Q']['exposed']['units'] == groups['Q']['sibling']['units'] == 48
        assert acc['generated']['groups']['Q']['exposed']['policy'] == 1.0 and acc['generated']['groups']['Q']['sibling']['policy'] == 0.0
        assert sorted(rate['generation']) == ['C', 'Q', 'Z'] and rate['generation']['Z']['stop_reasons'] == dict(eos=0, answer=192, limit=0) and rate['generation']['Z']['new_tokens'] > 192
        assert rate['generation']['Q']['agreement_with_teacher_forced'] == dict(positions=192, different=0) and rate['generation']['C']['nonfinite_steps'] == 0
    assert cell['released_weights']['generated']['mean'] == 0.0 and 2.4 < cell['released_weights']['primary']['mean'] < 2.6
    b = res['families']['qwen3_17b']['cells']['b']['rates']
    assert sorted(b[0]['loss']) == ['primary'] and sorted(b[0]['accuracy']) == ['forced_answer', 'generated', 'generated_prefix']
    assert b[0]['loss']['primary']['half']['lambda_X'] == near(0.1) and b[3]['loss']['primary']['half']['lambda_X'] == near(0.3)
    assert res['max_identity_residual'] < 1e-9 and res['test_mode'] is True


def test_the_rules_of_the_design_on_the_constructed_sessions(worlds, constructed, tmp_path):
    root, _ = worlds
    runs, before, res = constructed
    cells = {f: res['families'][f]['cells'] for f in FAMILIES}
    # rule 1: the learning rate nearest to tau_rel -0.30 among the complete ones with a control ratio of at most 1.10
    q = cells['qwen3_17b']['a']['strong_learning_rate']
    rows = {r['lr_index']: r for r in q['table']}
    assert sorted(rows) == [1, 2, 3, 4] and [rows[i]['admissible'] for i in (1, 2, 3, 4)] == [True, True, True, False] and rows[4]['control_ratio'] == pytest.approx(0.8 / 0.6, rel=1e-6)
    nearest = min((1, 2, 3), key=lambda i: abs(np.log(rows[i]['tau_rel'] / -0.30)))
    assert (q['selected_index'], q['flag']) == (nearest, None) and q['selected_lr'] == X.design()['learning_rates']['qwen3_17b'][nearest] and nearest == 2
    e = cells['eurollm_17b']['a']
    assert e['rates'][2]['complete'] is False and e['rates'][2]['statuses']['train_eurollm_17b_a_02_Q_lr2'] == 'nonfinite' and 'loss' not in e['rates'][2]
    assert e['rates'][2]['support'] == dict(not_evaluated='a training job of the learning rate has no finite losses', supports=False) and e['rates'][2]['control_ratio'] == pytest.approx(1.0)
    assert e['strong_learning_rate']['selected_index'] == 3 and [r['admissible'] for r in e['strong_learning_rate']['table']] == [True, False, True, False]
    g = cells['granite4_1b']['a']
    assert g['strong_learning_rate']['selected_index'] == 1 and [r['admissible'] for r in g['strong_learning_rate']['table']] == [True, False, False, False]
    # rule 2: tau < 0 in the six records, |lambda_X| >= 0.20, |contrast| >= 0.15
    assert cells['qwen3_17b']['a']['rates'][0]['support'] == dict(tau_negative_in_every_record=True, lambda_X_half_large=True, sibling_contrast_large=True, supports=True)
    assert g['rates'][0]['support'] == dict(tau_negative_in_every_record=False, lambda_X_half_large=True, sibling_contrast_large=True, supports=False) and g['rates'][1]['support']['supports']
    assert cells['qwen3_17b']['b']['rates'][0]['support'] == dict(tau_negative_in_every_record=True, lambda_X_half_large=False, sibling_contrast_large=False, supports=False)
    assert cells['qwen3_17b']['b']['rates'][2]['support']['supports'] and not any(r['support']['supports'] for r in cells['granite4_1b']['b']['rates'])
    # rule 3: two families at the learning rate of the module, or two at their strong learning rates
    assert res['decision']['a'] == dict(families_supporting_at_r0=['qwen3_17b', 'eurollm_17b'], families_supporting_at_strong=list(FAMILIES),
                                        strong_learning_rates={f: X.design()['learning_rates'][f][i] for f, i in zip(FAMILIES, (2, 3, 1))}, enters_the_confirmatory_experiment=True)
    assert res['decision']['b']['families_supporting_at_r0'] == [] and res['decision']['b']['families_supporting_at_strong'] == ['qwen3_17b', 'eurollm_17b']
    assert res['decision']['b']['enters_the_confirmatory_experiment'] and res['any_cell_enters_the_confirmatory_experiment']
    # rule 4 and the comparison with the calculation without training
    measured = {f: cells[f]['a']['rates'][0]['loss']['primary']['half']['lambda_X'] for f in FAMILIES}
    ratios = res['predictions']['lambda_X_predicted_over_measured']
    assert ratios == {f: pytest.approx(p / measured[f], rel=1e-6) for f, p in zip(FAMILIES, (0.5, 0.3, 1.5))} and ratios['granite4_1b'] > 2 > ratios['qwen3_17b'] > 0.5
    assert res['predictions'] == dict(evaluated=True, lambda_X_predicted_over_measured=ratios, families_within_the_range=['qwen3_17b', 'eurollm_17b'], predictions_are_registered=True)
    cmp = cells['eurollm_17b']['b']['predicted_against_measured']
    assert cmp['r0']['displacement_scale'] == 1 and cmp['r1']['displacement_scale'] == 10 and cmp['r1']['half']['tau'] == dict(predicted=pytest.approx(-0.2), measured=pytest.approx(-EFFECT[1], abs=2e-6))
    assert cmp['r0']['half']['lambda_X'] == dict(predicted=pytest.approx(0.3), measured=pytest.approx(0.1, abs=2e-6)) and cmp['r0']['quarter']['sib_minus_far_over_tau']['predicted'] == pytest.approx(0.3)
    assert cmp['r1']['lambda_X_predicted_over_measured'] == pytest.approx(1.0, abs=1e-4) and sorted(cmp['r0']['by_world']) == CELLS['b']
    # without the runs of the calculation without training no prediction is compared; the output is written once
    out = tmp_path / 'RESULT.json'
    args = ['--worlds', str(root / 'worlds'), '--pieces', str(root / 'pieces'), '--out', str(out)] + [x for s, p in runs.items() for x in ('--run', f'{s}={p}')]
    N.main(args)
    alone = json.loads(out.read_text())
    assert alone['predictions'] == dict(evaluated=False, lambda_X_predicted_over_measured={}, families_within_the_range=[], predictions_are_registered=False)
    assert alone['decision'] == res['decision'] and alone['families']['qwen3_17b']['cells']['a']['predicted_against_measured'] is None
    with pytest.raises(RuntimeError):
        N.main(args)
    with pytest.raises(RuntimeError):
        N.analyze({k: v for k, v in runs.items() if k != SESSION}, root / 'worlds', root / 'pieces')


# ---- bundle and notebooks ----------------------------------------------------------------------------------------------------------

def test_the_bundle_and_the_notebooks(worlds):
    import build_llm_variants_pilot_colab_v01 as K
    root, man = worlds
    d = json.loads((K.ROOT / K.DESIGN).read_text())
    tables = {f"{d['generation']['pieces']['folder']}/{v['file']}": root / 'pieces' / v['file'] for v in d['generation']['pieces']['files'].values()}
    payload, notebooks, manifest, instructions = K.build(require_frozen=False, worlds=root / 'worlds', files=tables)
    wdir, keys = d['worlds']['folder'], CELLS['a'] + CELLS['b']
    expected = [K.DESIGN, K.RUNNER, K.PILOT_RUNNER, K.ANSWERS, f'{wdir}/manifest.json', 'SOURCE_CHECKSUMS.json'] + list(tables)
    expected += [f'{wdir}/{w}/{n}' for w in keys for n in ('world_metadata.json', 'arrays.npz')]
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        assert sorted(z.namelist()) == sorted(K.PREFIX + p for p in expected)
        assert json.loads(z.read(K.PREFIX + 'SOURCE_CHECKSUMS.json')) == manifest['files'] and z.read(K.PREFIX + K.RUNNER) == (K.ROOT / K.RUNNER).read_bytes()
        assert not any('texts.json' in n for n in z.namelist())
    assert list(notebooks) == [f'{160 + k}_colab_llm_variants_pilot_{f}_{c}_v01.ipynb' for k, (f, c) in enumerate((f, c) for f in d['families'] for c in 'ab')]
    assert manifest['sessions'] == {s: 50 for s in X.sessions(d)} and manifest['zip_sha256'] == hashlib.sha256(payload).hexdigest() and manifest['worlds'] == keys
    for name, data in notebooks.items():
        family, cell = name.split('_colab_llm_variants_pilot_')[1][:-len('_v01.ipynb')].rsplit('_', 1)
        session = f'{family}_variants_pilot_{cell}'
        nb = json.loads(data)
        code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
        assert len(code) == 8 and 'scripts/run_llm_variants_pilot_v01.py' in code[4] and 'run_llm_module_pilot_v01.py' not in code[4]
        assert manifest['zip_sha256'] in code[0] and f"'llm_{session}_v01_'" in code[0] and 'do not rerun' not in code[0] and 'def release_runtime' in code[0]
        assert d['families'][family]['repo'] in code[3] and 'train=7200' in code[5] and "'ended') != 'all jobs'" in code[6] and code[7].startswith('release_runtime(')
        assert not re.search(r'__[A-Z][A-Z_]*__', ''.join(code)) and f'{session} completed' in code[6] and repr([session]) in code[4]
        assert K.CELL_NAMES[cell] in ''.join(nb['cells'][0]['source']) and '自动断开' in ''.join(nb['cells'][0]['source'])
    assert all(n in instructions for n in notebooks)
    with pytest.raises(RuntimeError):
        K.build(require_frozen=False, worlds=root / 'worlds', files=dict(tables, **{next(iter(tables)): root / 'missing.json'}))
