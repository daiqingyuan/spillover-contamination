"""Tests of scripts/freeze_llm_module_lr_extension_v01.py on a copy of the files it reads, set back to the draft state."""
import json, re, shutil

import pytest

import freeze_llm_module_lr_extension_v01 as F

ROOT = F.ROOT


def have_pilot():
    return (ROOT / 'evidence/llm_module_v01/pilot/analysis/G1_RESULT.json').is_file() and (ROOT / F.PILOT_COPIES).is_dir()


def draft_root(tmp):
    """The files of the freeze in tmp; design and runner as they were before the freeze."""
    x = json.loads((ROOT / F.DESIGN).read_text())
    b = x['base']
    d = json.loads((ROOT / b['pilot_design']).read_text())
    wdir = d['worlds']['folder']
    files = [F.DESIGN, F.RUNNER, F.VERIFIER, *F.OTHERS, b['pilot_design'], b['pilot_freeze_record'], b['pilot_runner'], b['pilot_verifier'], b['pilot_g1_result'],
             wdir + '/manifest.json'] + [f'{wdir}/{w}/{n}' for w in x['worlds'] for n in F.WORLD_FILES]
    for family, pin in x['pilot_sessions'].items():
        files.append(pin['verification_record'])
        files += [f"{F.PILOT_COPIES}/{pin['run_id']}/out/jobs/{job}/result.json" for job in (f'f_eval_{family}_pilot_01', f'f_eval_{family}_pilot_02', f'train_{family}_pilot_01_C_lr0')]
    for rel in dict.fromkeys(files):
        (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, tmp / rel)
    x.update(status='draft_not_frozen', frozen_utc=None)
    (tmp / F.DESIGN).write_text(json.dumps(x, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    runner = (tmp / F.RUNNER).read_text()
    runner, n = re.subn(r"DESIGN_SHA = '[0-9a-f]{64}'      # frozen extension design \([^)]*\)\n", F.RUNNER_LINE, runner)
    assert n == 1 or runner.count(F.RUNNER_LINE) == 1
    (tmp / F.RUNNER).write_text(runner, encoding='utf-8')
    return x


@pytest.mark.skipif(not have_pilot(), reason='the verified pilot sessions are not in this copy of the project')
def test_freeze_and_refusals(tmp_path):
    draft_root(tmp_path)
    before = {p: F.sha(tmp_path / p) for p in (F.VERIFIER,) + F.OTHERS}
    rec = F.freeze(tmp_path, now='2026-11-12T14:00:00+00:00')
    x = json.loads((tmp_path / F.DESIGN).read_text())
    assert x['status'] == 'frozen_before_extension_training' and x['frozen_utc'] == '2026-11-12T14:00:00+00:00' and rec['design']['sha256'] == F.sha(tmp_path / F.DESIGN)
    runner = (tmp_path / F.RUNNER).read_text()
    assert f"DESIGN_SHA = '{rec['design']['sha256']}'" in runner and F.RUNNER_LINE not in runner and rec['runner_sha256'] == F.sha(tmp_path / F.RUNNER)
    assert rec['verifier_sha256'] == before[F.VERIFIER] and rec['files'] == {p: before[p] for p in F.OTHERS} and json.loads((tmp_path / F.RECORD).read_text()) == rec
    assert set(rec['pilot_sessions']) == {'qwen3_17b', 'eurollm_17b', 'granite4_1b'} and rec['base'] == x['base']
    assert all(v['gpu'].startswith('NVIDIA A100-SXM4') for v in rec['pilot_sessions'].values())
    with pytest.raises(RuntimeError, match='Already frozen'):
        F.freeze(tmp_path)


CASES = {
    'not a draft': (lambda t, x: (t / F.DESIGN).write_text(json.dumps(dict(x, status='frozen_before_extension_training')), encoding='utf-8'), 'not a draft'),
    'bundle exists': (lambda t, x: ((t / 'dist').mkdir(), (t / F.LATER[0]).write_bytes(b'z')), 'precedes the bundle'),
    'results exist': (lambda t, x: (t / F.LATER[2]).mkdir(parents=True), 'precedes the bundle'),
    'pilot runner': (lambda t, x: (t / x['base']['pilot_runner']).write_text('x'), 'differs from its pin in the design'),
    'pilot record': (lambda t, x: (t / x['pilot_sessions']['eurollm_17b']['verification_record']).write_text('{}'), 'pilot verification record differs'),
    'pilot job': (lambda t, x: (t / F.PILOT_COPIES / x['pilot_sessions']['qwen3_17b']['run_id'] / 'out/jobs/train_qwen3_17b_pilot_01_C_lr0/result.json').write_text('{}'), 'missing or changed'),
    'world': (lambda t, x: (t / 'data/llm_module_v01/pilot/worlds/pilot_02/arrays.npz').write_bytes(b'x'), 'world file differs'),
    'grid': (lambda t, x: (t / F.DESIGN).write_text(json.dumps(dict(x, grid_extension=[1e-08, 2e-07])), encoding='utf-8'), 'not an extension of stage A'),
    'missing file': (lambda t, x: (t / F.VERIFIER).rename(t / 'moved.py'), 'Missing files'),
}


@pytest.mark.skipif(not have_pilot(), reason='the verified pilot sessions are not in this copy of the project')
@pytest.mark.parametrize('name', sorted(CASES))
def test_freeze_refuses(name, tmp_path):
    x = draft_root(tmp_path)
    edit, message = CASES[name]
    edit(tmp_path, x)
    state = {p.relative_to(tmp_path).as_posix(): F.sha(p) for p in tmp_path.rglob('*') if p.is_file()}
    with pytest.raises(RuntimeError, match=message):
        F.freeze(tmp_path)
    assert {p.relative_to(tmp_path).as_posix(): F.sha(p) for p in tmp_path.rglob('*') if p.is_file()} == state and not (tmp_path / F.RECORD).exists()      # nothing written
