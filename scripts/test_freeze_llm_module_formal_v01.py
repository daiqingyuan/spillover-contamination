"""Tests of scripts/freeze_llm_module_formal_v01.py on copies of the files of the project (put back into the draft state when
the project is frozen already), so that the tests hold before and after the freeze."""
import json, os, re, shutil, subprocess, sys

import pytest

import freeze_llm_module_formal_v01 as F

NOW = '2026-11-13T01:00:00+00:00'


def needed():
    rels = {F.ACQ_DESIGN, F.WORLDS_DESIGN, F.DESIGN, F.INPUTS, F.RUNNER, *F.NAMED.values(), *F.OTHERS}
    for rel in (F.ACQ_DESIGN, F.WORLDS_DESIGN, F.DESIGN):
        base = json.loads((F.ROOT / rel).read_text())['base']
        rels |= {base[k] for k in base if k + '_sha256' in base}
    return rels | set(json.loads((F.ROOT / F.DESIGN).read_text())['analysis']['base_sha256'])


def project(tmp):
    """A copy of the files that the freeze reads, as drafts."""
    for rel in needed():
        (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(F.ROOT / rel, tmp / rel)
    for rel in (F.ACQ_DESIGN, F.WORLDS_DESIGN, F.DESIGN):
        d = json.loads((tmp / rel).read_text())
        d.update(status='draft_not_frozen', frozen_utc=None)
        if rel == F.WORLDS_DESIGN:
            d['acquisition']['design_sha256'] = None
        if rel == F.DESIGN:
            d['base'].update(acquisition_design_sha256=None, worlds_design_sha256=None)
        (tmp / rel).write_text(F.dump(d), encoding='utf-8')
    for rel, lines in ((F.INPUTS, dict(ACQ_DESIGN_SHA=F.INPUT_LINES[0], WORLDS_DESIGN_SHA=F.INPUT_LINES[1])), (F.RUNNER, dict(DESIGN_SHA=F.RUNNER_LINE))):
        text = (tmp / rel).read_text(encoding='utf-8')
        for name, line in lines.items():
            text = re.sub(rf"^{name} = '[0-9a-f]{{64}}'.*\n", line, text, flags=re.M)
        (tmp / rel).write_text(text, encoding='utf-8')
    return tmp


def rewrite(root, rel, change):
    d = json.loads((root / rel).read_text())
    change(d)
    (root / rel).write_text(F.dump(d), encoding='utf-8')


def test_freeze_writes_the_chain_of_hashes(tmp_path):
    root = project(tmp_path)
    record = F.freeze(root, NOW)
    acq, worlds, d = (json.loads((root / rel).read_text()) for rel in (F.ACQ_DESIGN, F.WORLDS_DESIGN, F.DESIGN))
    assert {x['status'] for x in (acq, worlds, d)} == {F.STATUS} and {x['frozen_utc'] for x in (acq, worlds, d)} == {NOW} and 'draft_note' not in d
    assert worlds['acquisition']['design_sha256'] == d['base']['acquisition_design_sha256'] == record['acquisition_design']['sha256'] == F.sha(root / F.ACQ_DESIGN)
    assert d['base']['worlds_design_sha256'] == record['worlds_design']['sha256'] == F.sha(root / F.WORLDS_DESIGN) and record['design']['sha256'] == F.sha(root / F.DESIGN)
    inputs, runner = (root / F.INPUTS).read_text(), (root / F.RUNNER).read_text()
    assert f"\nACQ_DESIGN_SHA = '{record['acquisition_design']['sha256']}'" in inputs and f"\nWORLDS_DESIGN_SHA = '{record['worlds_design']['sha256']}'" in inputs and 'SHA = None' not in inputs
    assert f"\nDESIGN_SHA = '{record['design']['sha256']}'" in runner and record['runner_sha256'] == F.sha(root / F.RUNNER) and record['inputs_sha256'] == F.sha(root / F.INPUTS)
    for name in ('verifier', 'analysis', 'comparison', 'criteria', 'scorer', 'main_analysis', 'emulation', 'pilot_runner', 'builder', 'repack'):          # the fields that the scripts read
        assert record[name + '_sha256'] == F.sha(root / F.NAMED[name])
    assert record['learning_rates'] == dict(qwen3_17b=1e-07, eurollm_17b=1e-07, granite4_1b=3e-08) and set(record['files']) == set(F.OTHERS) and record['base'] == d['base']
    assert record['state_at_freeze']['rehearsal'] == {} and json.loads((root / F.RECORD).read_text()) == record
    for key in ('emulation', 'prediction_comparison', 'analysis', 'reading_rules'):
        assert key in d
    assert all(d['reading_rules'][k]['passes'] for k in ('R1', 'R2', 'R3')) and d['prediction_comparison']['criteria_sha256'] == record['criteria_sha256']
    with pytest.raises(RuntimeError, match='Already frozen'):
        F.freeze(root, NOW)
    env = {k: v for k, v in os.environ.items() if k not in ('LLM_PILOT_TEST', 'LLM_PILOT_REHEARSAL')}          # the frozen runner accepts its design and has no rehearsal any more
    run = subprocess.run([sys.executable, str(root / F.RUNNER), '--session', 'qwen3_17b_rehearsal', '--list'], capture_output=True, text=True, env=dict(env, LLM_FORMAL_REHEARSAL='1'))
    assert run.returncode != 0 and 'The rehearsal runs before the freeze only' in run.stderr
    rewrite(root, F.DESIGN, lambda x: x.update(purpose='changed'))
    run = subprocess.run([sys.executable, str(root / F.RUNNER), '--session', 'qwen3_17b_emu_a', '--list'], capture_output=True, text=True, env=env)
    assert run.returncode != 0 and 'The formal design differs from the frozen one' in run.stderr


CASES = {
    'something of the formal run exists': (lambda r: (r / 'data/llm_module_v01/formal/acquisition').mkdir(parents=True), 'The freeze precedes the acquisition'),
    'a pin exists': (lambda r: (r / 'protocol/llm_module_formal_worlds_pin_v01.json').write_text('{}'), 'The freeze precedes the acquisition'),
    'pinned file changed': (lambda r: (r / 'scripts/llm_module_emulation_v01.py').write_text((r / 'scripts/llm_module_emulation_v01.py').read_text() + '\n# changed\n'), 'differs from its pin'),
    'learning rate': (lambda r: rewrite(r, F.DESIGN, lambda d: d['families']['granite4_1b'].update(learning_rate=1e-07)), 'not the selected one'),
    'family pin': (lambda r: rewrite(r, F.DESIGN, lambda d: d['families']['qwen3_17b'].update(revision='0' * 40)), 'A family differs from the pilot design'),
    'layout': (lambda r: (r / F.ACQ_DESIGN).write_text(json.dumps(json.loads((r / F.ACQ_DESIGN).read_text()), indent=2)), 'not in the layout'),
    'not a draft': (lambda r: rewrite(r, F.WORLDS_DESIGN, lambda d: d.update(status='frozen_x')), 'Not a draft'),
    'section': (lambda r: rewrite(r, F.DESIGN, lambda d: d.pop('reading_rules')), 'has no section reading_rules'),
    'criteria': (lambda r: rewrite(r, F.DESIGN, lambda d: d['prediction_comparison'].update(criteria_sha256='0' * 64)), 'criteria module or a base file'),
    'runner line': (lambda r: (r / F.RUNNER).write_text((r / F.RUNNER).read_text().replace(F.RUNNER_LINE, "DESIGN_SHA = 'x'\n")), 'No line to pin'),
    'missing file': (lambda r: (r / 'scripts/repack_llm_module_formal_mirror_v01.py').unlink(), 'Missing files: scripts/repack_llm_module_formal_mirror_v01.py'),
}


@pytest.mark.parametrize('name', sorted(CASES))
def test_refusals_write_nothing(name, tmp_path):
    root = project(tmp_path)
    change, message = CASES[name]
    change(root)
    before = {rel: (root / rel).read_bytes() for rel in (F.ACQ_DESIGN, F.WORLDS_DESIGN, F.DESIGN, F.INPUTS, F.RUNNER) if (root / rel).is_file()}
    with pytest.raises(RuntimeError, match=message):
        F.freeze(root, NOW)
    assert not (root / F.RECORD).exists() and all((root / rel).read_bytes() == data for rel, data in before.items())
