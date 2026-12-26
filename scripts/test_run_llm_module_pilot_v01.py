"""Tests of scripts/run_llm_module_pilot_v01.py in its CPU test mode (a small random model; synthetic worlds)."""
import json, os

os.environ['LLM_PILOT_TEST'] = '1'

import numpy as np
import pytest
import torch

import run_llm_module_pilot_v01 as R
from test_prepare_llm_module_worlds_v01 import TOKS, acquisition, build, similarity_file

FAMILY = 'qwen3_17b'


@pytest.fixture(scope='module')
def env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('llm_run')
    acq = acquisition(tmp / 'acq')
    man = build(acq, similarity_file(acq), tmp / 'worlds', test=True)
    saved = R.DESIGN_SHA
    R.DESIGN_SHA = None                                     # the test mode runs with the design as it is, pinned or not
    d = R.design()
    R.open_worlds(d, tmp / 'worlds')
    try:
        yield dict(tmp=tmp, worlds=tmp / 'worlds', design=d, manifest=man)
    finally:
        R.DESIGN_SHA = saved


@pytest.fixture(scope='module')
def world(env):
    meta, arrays = R.load_world('pilot_01')
    return dict(meta=meta, arrays=arrays)


def model_of(env, world):
    R.set_determinism(torch)
    return R.load_model(FAMILY, env['design'])[0]


def test_job_list(env):
    d, man = env['design'], env['manifest']
    assert R.sessions(d) == ['qwen3_17b_pilot', 'eurollm_17b_pilot', 'granite4_1b_pilot'] and man['worlds'] == 4
    jobs = R.job_list('qwen3_17b_pilot', d, man)
    ids = [j['id'] for j in jobs]
    assert len(jobs) == 1 + 4 + 20 + 1 + 8 and len(set(ids)) == len(ids) and ids[0] == 'gate_qwen3_17b' and ids[1:5] == [f'f_eval_qwen3_17b_pilot_0{i}' for i in range(1, 5)]
    assert ids[5:9] == ['train_qwen3_17b_pilot_01_C_lr0', 'train_qwen3_17b_pilot_01_Z_lr0', 'train_qwen3_17b_pilot_01_C_lr1', 'train_qwen3_17b_pilot_01_Z_lr1']
    assert ids[15] == 'train_qwen3_17b_pilot_02_C_lr0' and ids[25] == 'select_qwen3_17b' and ids[26:28] == ['train_qwen3_17b_pilot_01_C_sel', 'train_qwen3_17b_pilot_01_Q_sel']
    assert [j['lr'] for j in jobs[5:15:2]] == d['learning_rate_rule']['grid'] == [1e-07, 3e-07, 1e-06, 3e-06, 1e-05]
    assert [j['id'] for j in jobs if 'repeat_of' in j] == ['train_qwen3_17b_pilot_01_C_sel', 'train_qwen3_17b_pilot_02_C_sel']
    assert (R.STEPS, R.BATCH, R.MICRO) == (d['training']['steps'], d['training']['batch_size'], 2) and R.ALLOWED_GPUS == ('NVIDIA A100-SXM4-40GB', 'NVIDIA A100-SXM4-80GB')
    with pytest.raises(RuntimeError, match='Unknown session'):
        R.job_list('other_pilot', d, man)


def test_fragments_of_a_policy(world):
    a = world['arrays']
    unit, reserve, background = (R.sequences(a, FAMILY, k) for k in ('unit', 'reserve', 'background'))
    for policy in ('C', 'Z', 'Q', 'T'):
        frag, mask = R.policy_fragments(a, FAMILY, policy), a[f'mask_{policy}']
        assert all(np.array_equal(x, y) for x, y in zip(frag[:192], background))
        assert all(np.array_equal(frag[192 + i], unit[i] if mask[i] else reserve[i]) for i in range(64))
    batches = R.intended_batches(R.policy_fragments(a, FAMILY, 'Z'), a['schedule'])
    assert len(batches) == 96 and batches[5]['fragment_ids'] == a['schedule'][5].tolist() and len(batches[5]['fragment_ids']) == 8
    control = R.intended_batches(R.policy_fragments(a, FAMILY, 'C'), a['schedule'])
    differ = [s for s in range(96) if batches[s]['tokens_hash'] != control[s]['tokens_hash']]
    exposed = {192 + int(i) for i in np.flatnonzero(a['mask_Z'])}
    assert differ == [s for s in range(96) if exposed & set(a['schedule'][s].tolist())]


def test_losses_against_a_plain_computation(env, world):
    model = model_of(env, world)
    seqs = R.sequences(world['arrays'], FAMILY, 'unit')[:8]
    with torch.no_grad():
        plain = []
        for s in seqs:                                       # one sequence alone, no padding, log-softmax by hand
            logits = model(input_ids=torch.as_tensor(s)[None]).logits[0].double()
            logp = logits[:-1] - torch.logsumexp(logits[:-1], dim=-1, keepdim=True)
            plain.append(-logp[torch.arange(len(s) - 1), torch.as_tensor(s[1:])].numpy())
        nll, valid = R.token_nll(torch, model, seqs)
        for i, s in enumerate(seqs):
            assert valid[i].sum() == len(s) - 1 and np.allclose(nll[i, :len(s) - 1].numpy(), plain[i], rtol=1e-4, atol=1e-5)
        mean = sum(p.sum() for p in plain) / sum(len(p) for p in plain)
        assert R.batch_loss(torch, model, seqs, backward=False) == pytest.approx(mean, rel=1e-5)
        assert R.batch_loss(torch, model, seqs, micro=8, backward=False) == pytest.approx(mean, rel=1e-5)
    starts = world['arrays'][f'{FAMILY}__unit_target_start']
    units = R.sequences(world['arrays'], FAMILY, 'unit')
    chars = [u['bounds'][1] - u['bounds'][0] for u in world['meta']['units']]
    ev = R.evaluate(torch, model, units, starts, chars)
    assert ev['token_offsets'].tolist() == np.cumsum([0] + [len(u) - 1 for u in units]).tolist() and ev['token_nll'].dtype == np.float32
    for i in range(8):
        target = plain[i][starts[i] - 1:]                    # the token at index t is predicted at position t - 1
        assert len(target) == len(units[i]) - starts[i] == world['meta']['target_tokens'][FAMILY][i]
        assert ev['loss_target'][i] == pytest.approx(target.mean(), rel=1e-4) and ev['loss_all'][i] == pytest.approx(plain[i].mean(), rel=1e-4)
        assert ev['loss_target_per_char'][i] == pytest.approx(target.sum() / chars[i], rel=1e-4)


def test_training_steps(env, world):
    frag = R.policy_fragments(world['arrays'], FAMILY, 'Z')
    batches = [[frag[int(i)] for i in ids] for ids in world['arrays']['schedule']][:4]
    states, logs = [], []
    for _ in range(2):
        model = model_of(env, world)
        first = R.state_sha(model)
        torch.manual_seed(7)
        log, bad = R.train(torch, model, batches, 1e-3, R.STEPS)
        assert bad is None and len(log) == 4 and not model.training
        states.append(R.state_sha(model))
        logs.append(log)
    assert states[0] == states[1] != first and logs[0] == logs[1]
    assert [x[2] for x in logs[0]] == pytest.approx([1e-3 * (96 - s) / 96 for s in range(4)]) and all(x[1] > 0 for x in logs[0])
    model = model_of(env, world)                             # one step by hand: gradient of the mean token loss, clipped, AdamW
    reference = model_of(env, world)
    R.train(torch, model, batches[:1], 1e-3, R.STEPS)
    opt = torch.optim.AdamW(reference.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    reference.train()
    nll, valid = R.token_nll(torch, reference, batches[0])
    ((nll * valid).sum() / valid.sum()).backward()
    torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
    opt.step()
    worst = max(float((a - b).abs().max()) for a, b in zip(model.parameters(), reference.parameters()))
    assert worst < 1e-5
    model = model_of(env, world)
    log, bad = R.train(torch, model, batches, 1e-3, R.STEPS, force_nonfinite=True)
    assert len(log) == 1 and bad['stage'] == 'loss' and bad['step'] == 1


def test_learning_rate_rule():
    rule = dict(tau_ref=-0.009, control_ratio_max=1.1)

    def rows(taus, ratios=None, complete=None):
        return [dict(lr_index=i, lr=lr, complete=True if complete is None else complete[i], tau_rel=t, control_ratio=1.0 if ratios is None else ratios[i])
                for i, (lr, t) in enumerate(zip((1e-7, 3e-7, 1e-6, 3e-6, 1e-5), taus))]
    pick = lambda *a, **k: R.select_learning_rate(rows(*a, **k), rule)
    assert pick([-0.0001, -0.001, -0.004, -0.02, -0.2])['selected_lr'] == 3e-6          # |ln(0.02/0.009)| = 0.80 is smaller than |ln(0.004/0.009)| = 0.81
    tie = R.select_learning_rate(rows([-0.0001, -0.001, -0.004, -0.016, -0.2]), dict(tau_ref=-0.008, control_ratio_max=1.1))
    assert tie['selected_lr'] == 1e-6 and tie['table'][2]['distance'] == tie['table'][3]['distance']      # a tie goes to the smaller learning rate
    assert pick([-0.0001, -0.001, -0.004, -0.012, -0.2])['selected_lr'] == 3e-6
    assert pick([-0.0001, -0.001, -0.004, -0.012, -0.2], ratios=[1, 1, 1, 1.11, 1])['selected_lr'] == 1e-6      # the control got worse by more than 10%
    assert pick([-0.0001, -0.001, -0.004, -0.012, -0.2], complete=[True, True, True, False, True])['selected_lr'] == 1e-6
    none = pick([0.001, 0.0, 0.002, 0.001, 0.003], ratios=[1, 1, 1, 1, 1.2])
    assert none['selected_lr'] == 3e-6 and none['flag'] == 'no_detectable_effect' and none['selected_index'] == 3
    out = pick([-0.01] * 5, ratios=[2] * 5)
    assert out['selected_lr'] is None and out['flag'] == 'no_admissible_learning_rate' and not any(r['admissible'] for r in out['table'])
    c, z = [np.array([1.0, 2.0, 3.0]), np.array([2.0, 2.0])], [np.array([0.9, 2.5, 2.7]), np.array([1.0, 9.0])]
    m = [np.array([True, False, True]), np.array([True, False])]
    assert R.tau_rel(c, z, m) == pytest.approx(((0.9 - 1) + (2.7 - 3) + (1 - 2)) / (1 + 3 + 2))


def run(env, job_id, out, session='qwen3_17b_pilot'):
    R.main(['--session', session, '--job', job_id, '--out', str(out), '--worlds', str(env['worlds'])])
    return json.loads((out / 'jobs' / job_id / 'result.json').read_text())


def test_a_whole_session(env, monkeypatch):
    out = env['tmp'] / 'session'
    jobs = R.job_list('qwen3_17b_pilot', env['design'], env['manifest'])
    monkeypatch.setattr(R, 'TEST_FORCE_NONFINITE', 'train_qwen3_17b_pilot_02_Z_lr4')
    with pytest.raises(RuntimeError, match='selection of the learning rate is missing'):
        run(env, 'train_qwen3_17b_pilot_01_C_sel', env['tmp'] / 'early')
    reports = {}
    for job in jobs:
        reports[job['id']] = run(env, job['id'], out)
    statuses = {k: v['status'] for k, v in reports.items()}
    assert statuses.pop('train_qwen3_17b_pilot_02_Z_lr4') == 'nonfinite' and set(statuses.values()) == {'passed'}
    gate = reports['gate_qwen3_17b']
    assert gate['gate_passed'] and gate['gate']['bitwise_repeat'] and gate['gate']['parameters_changed'] and gate['gate']['restored_state_sha256'] == gate['initial_state_sha256']
    assert gate['gate']['differences']['batch_loss_relative'] <= R.GATE_LOSS_TOL and gate['gate']['differences']['token_absolute'] <= R.GATE_TOKEN_TOL
    assert gate['test_mode'] is True and gate['rehearsal'] is False and gate['gate']['fragments'].startswith('policy C') and 'evaluation' not in gate
    assert len({r['initial_state_sha256'] for r in reports.values() if 'initial_state_sha256' in r}) == 1       # every job starts from the same weights
    sel = reports['select_qwen3_17b']['selection']
    assert [r['complete'] for r in sel['table']] == [True, True, True, True, False] and sel['table'][4]['statuses']['pilot_02_Z'] == 'nonfinite'
    assert sel['selected_lr'] in (1e-7, 3e-7, 1e-6, 3e-6) and sel['table'] == R.select_learning_rate(R.stage_a_rows(out, FAMILY, env['design']), R.rule_of(env['design']))['table']
    i = sel['selected_index']
    with np.load(out / 'jobs' / f'train_qwen3_17b_pilot_01_C_lr{i}' / 'evaluation.npz') as z:
        c = z['loss_target'].copy()
    with np.load(out / 'jobs' / f'train_qwen3_17b_pilot_01_Z_lr{i}' / 'evaluation.npz') as z:
        zz = z['loss_target'].copy()
    assert not np.array_equal(c, zz) and sel['table'][i]['tau_rel'] is not None
    for w in ('pilot_01', 'pilot_02'):
        rep = reports[f'train_qwen3_17b_{w}_C_sel']
        assert rep['repeat'] == dict(of=f'train_qwen3_17b_{w}_C_lr{i}', identical=True) and rep['lr'] == sel['selected_lr']
    q = reports['train_qwen3_17b_pilot_03_Q_sel']
    assert q['steps_completed'] == R.TEST_STEPS == 3 and len(q['intended_batches']) == 96 and q['learning_rates'][0] == sel['selected_lr']
    assert q['evaluation']['finite'] and q['training_seed'] == R.load_world('pilot_03')[0]['training_seed'] and q['design_frozen'] is False
    with pytest.raises(FileExistsError):
        run(env, 'gate_qwen3_17b', out)


def test_refusals(env, monkeypatch):
    monkeypatch.setattr(R, 'TEST_MODE', False)
    with pytest.raises(RuntimeError, match='not frozen; only the test mode'):
        R.design()
    monkeypatch.setattr(R, 'REHEARSAL', True)               # the rehearsal: the gate job only, design not frozen
    assert R.design()['design_id'] == 'llm_module_pilot_v01'
    assert [j['id'] for j in R.job_list('eurollm_17b_pilot', env['design'], env['manifest'])] == ['gate_eurollm_17b']
    monkeypatch.setattr(R, 'REHEARSAL', False)
    with pytest.raises(RuntimeError, match='only in the test mode'):
        R.open_worlds(env['design'], env['worlds'])
    monkeypatch.setattr(R, 'TEST_MODE', True)
    path = env['worlds'] / 'pilot_02' / 'world_metadata.json'
    keep = path.read_text()
    path.write_text(keep + ' ')
    try:
        with pytest.raises(RuntimeError, match='differs from the worlds manifest'):
            R.load_world('pilot_02')
    finally:
        path.write_text(keep)
    assert R.load_world('pilot_02')[0]['world_key'] == 'pilot_02'
