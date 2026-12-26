"""Equivalence of the registered two-domain flow before and after the single-domain amendment while the amendment is not in
force (no launch record, or a launch record that names no registration): the four scripts changed for the amendment, as
drafts before the change (evidence/single_domain_amendment_v01/drafts_before_amendment/) and as they are now, on the same
inputs.

  1. scripts/freeze_tpami_domain_runs_v01.py: the freeze of temporary projects built alike (formal-marked copies of the
     GHCN rehearsal worlds for both domains, as in its tests; each project holding its own version of the changed scripts),
     twice for the current version: without a launch record, and with a launch record that names no registration (the
     amendment frozen, registered only after the launch). The design, runner, plan and analysis script written must be
     equal byte for byte to those of the draft; the records equal except the SHA-256 of changed scripts and the pin of
     the new module.
  2. scripts/build_gradpred_domain_colab_v01.py: the dry run (rehearsal worlds of both domains): bundle and notebooks
     equal, manifests equal except the SHA-256 of the builder itself.
  3. scripts/build_tpami_domain_colab_v01.py: the build of both domains on their rehearsal worlds in the runner's test mode
     (as its tests build it): bundle and notebooks equal, manifests equal except the SHA-256 of the builder itself; and
     prediction_files with both archive manifests present returns the same list.
  4. scripts/freeze_gradpred_domain_later_v01.py: the inputs of the bundle freeze are the same list.
The drafts run in a mirror of the project: a temporary folder whose entries link to the project's entries, its scripts
folder holding links to the project's scripts except the four drafts, which are copied in. Each version runs in its own
process. Writes evidence/single_domain_amendment_v01/EQUIVALENCE_v02.json (EQUIVALENCE_v01.json: the same check before the
end-to-end changes of 2026-11-18, without the second variant).
Usage (project root): python3 scripts/check_single_domain_equivalence_v01.py
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, importlib.util, json, os, shutil, subprocess, sys, tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
DRAFTS = ROOT / 'evidence/single_domain_amendment_v01/drafts_before_amendment'
CHANGED = ('freeze_tpami_domain_runs_v01.py', 'build_gradpred_domain_colab_v01.py', 'freeze_gradpred_domain_later_v01.py',
           'build_tpami_domain_colab_v01.py')
OUT = ROOT / 'evidence/single_domain_amendment_v01/EQUIVALENCE_v02.json'
sha = lambda b: hashlib.sha256(b).hexdigest()

SNIPPETS = dict(
    gradpred_dry_run='''
import build_gradpred_domain_colab_v01 as B
payload, manifest, notebooks = B.build(dry_run=True)
out = dict(payload=sha(payload), manifest=manifest, notebooks={n: sha(b) for n, b in notebooks.items()})
''',
    training_build='''
import build_tpami_domain_colab_v01 as D
d = json.loads(D.M.DESIGN.read_text())
for dom in D.M.DOMAINS:
    d['domains'][dom]['worlds'] = f'data/domains_rehearsal_v01/{dom}_2020_worlds'
    d['input_pins'][dom] = None
D.M.P.TEST_MODE = True
payload, manifest, notebooks = D.build(d, domains=D.M.DOMAINS, files=[f for f in D.FILES if not f.endswith('tpami_domain_runs_freeze_record_v01.json')])
tmp = Path(sys.argv[1])
for p in D.PREDICTION_MANIFESTS:
    (tmp / p).parent.mkdir(parents=True, exist_ok=True); (tmp / p).write_text('{}')
out = dict(payload=sha(payload), manifest=manifest, notebooks={n: sha(b) for n, b in notebooks.items()}, prediction_files=D.prediction_files(tmp))
''',
    bundle_inputs='''
import freeze_gradpred_domain_later_v01 as FZ
out = dict(inputs=FZ.inputs('bundle', FZ.STATION))
''')
HEAD = '''import hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / 'scripts'))
sha = lambda b: hashlib.sha256(b).hexdigest()
'''
TAIL = '''
print('RESULT=' + json.dumps(out, sort_keys=True, default=str))
'''


def mirror(base):
    """A folder whose entries link to the project's; scripts/ links to every project script except the four drafts."""
    m = Path(base) / 'mirror'
    m.mkdir()
    for entry in ROOT.iterdir():
        if entry.name != 'scripts':
            os.symlink(entry, m / entry.name)
    (m / 'scripts').mkdir()
    for f in (ROOT / 'scripts').iterdir():
        if f.name in CHANGED or f.name == '__pycache__':
            continue
        os.symlink(f, m / 'scripts' / f.name)
    for name in CHANGED:
        shutil.copyfile(DRAFTS / name, m / 'scripts' / name)
    return m


def run(snippet, cwd, tmp):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    env.pop('PYTHONPATH', None)
    proc = subprocess.run([sys.executable, '-c', HEAD + snippet + TAIL, str(tmp)], cwd=cwd, env=env, capture_output=True, text=True, timeout=600)
    lines = [l for l in proc.stdout.splitlines() if l.startswith('RESULT=')]
    if proc.returncode != 0 or not lines:
        raise RuntimeError(f'{snippet[:40]!r} failed in {cwd}: {proc.stderr[-2000:]}')
    return json.loads(lines[-1][len('RESULT='):])


def dict_diff(a, b, prefix=''):
    """Keys whose values differ, with dotted paths."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            out += dict_diff(a.get(k), b.get(k), f'{prefix}{k}.')
        return out
    return [] if a == b else [prefix.rstrip('.')]


def launched_before_registration(root):
    """The amendment frozen, the formal acquisitions launched (launch record and log) and the amendment registered only
    afterwards: the launch record names no registration, so the amendment is not in force."""
    import formal_launch_v01 as FL
    import station_domain_set_v01 as AM
    import test_single_domain_gate_v01 as TG
    TG.amend(root, register=None)
    TG.launch(root)
    TG.register_amendment(root, 5, 6, 7)
    assert json.loads((root / AM.LAUNCH_RECORD).read_text())['registration'] is None and not AM.in_force(root)
    return root


def check_freeze(tmp, variant):
    import test_freeze_tpami_domain_runs_v01 as TF
    import freeze_tpami_domain_runs_v01 as NEW
    spec = importlib.util.spec_from_file_location('freeze_tpami_domain_runs_v01_draft', DRAFTS / 'freeze_tpami_domain_runs_v01.py')
    OLD = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(OLD)
    roots = dict(draft=TF.project(Path(tmp) / variant / 'draft'), now=TF.project(Path(tmp) / variant / 'now'))
    for name in CHANGED:                                            # each project holds its own version of the changed scripts
        if (roots['draft'] / 'scripts' / name).is_file():
            shutil.copyfile(DRAFTS / name, roots['draft'] / 'scripts' / name)
    if variant == 'launch_record_without_registration':
        launched_before_registration(roots['now'])
    when = '2026-11-21T00:00:00+00:00'
    recs = dict(draft=OLD.freeze(roots['draft'], now=when), now=NEW.freeze(roots['now'], now=when))
    written = {p: [sha((roots[v] / p).read_bytes()) for v in ('draft', 'now')] for p in (NEW.DESIGN, NEW.RUNNER, NEW.PLAN, NEW.ANALYSIS)}
    files = {v: recs[v].pop('files') for v in recs}
    differing = sorted(p for p in set(files['draft']) | set(files['now']) if files['draft'].get(p) != files['now'].get(p))
    expected = sorted({f'scripts/{n}' for n in CHANGED if f'scripts/{n}' in files['now']} | {'scripts/station_domain_set_v01.py'})
    return dict(written_equal=all(a == b for a, b in written.values()), written=written,
                records_equal_apart_from_files=recs['draft'] == recs['now'], differing_file_pins=differing,
                differing_file_pins_expected=expected, passed=all(a == b for a, b in written.values()) and recs['draft'] == recs['now'] and differing == expected)


def main():
    result = dict(check='single-domain amendment: the registered two-domain flow before and after the change, amendment not in force',
                  created_utc=datetime.now(timezone.utc).isoformat(), python=sys.version.split()[0],
                  drafts={n: sha((DRAFTS / n).read_bytes()) for n in CHANGED}, current={n: sha((ROOT / 'scripts' / n).read_bytes()) for n in CHANGED})
    with tempfile.TemporaryDirectory() as tmp:
        m = mirror(tmp)
        result['freeze_tpami_domain_runs'] = check_freeze(tmp, 'no_launch_record')
        result['freeze_tpami_domain_runs_launch_record_without_registration'] = check_freeze(tmp, 'launch_record_without_registration')
        for key, snippet in SNIPPETS.items():
            outs = {}
            for version, cwd in (('draft', m), ('now', ROOT)):
                scratch = Path(tmp) / f'{key}_{version}'
                scratch.mkdir()
                outs[version] = run(snippet, cwd, scratch)
            diff = dict_diff(outs['draft'], outs['now'])
            allowed = {'manifest.builder_sha256'}
            result[key] = dict(differing=diff, passed=set(diff) <= allowed,
                               summary={v: {k: (o[k] if k != 'manifest' else sha(json.dumps(o[k], sort_keys=True).encode())) for k in o} for v, o in outs.items()})
    FREEZES = ('freeze_tpami_domain_runs', 'freeze_tpami_domain_runs_launch_record_without_registration')
    result['passed'] = all(result[k]['passed'] for k in (*FREEZES, *SNIPPETS))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1, sort_keys=False) + '\n')
    print(json.dumps({k: (v['passed'] if isinstance(v, dict) and 'passed' in v else v) for k, v in result.items() if k not in ('drafts', 'current')}, indent=1))
    for k in (*FREEZES, *SNIPPETS):
        print(k, 'differing:', result[k].get('differing', result[k].get('differing_file_pins')))


if __name__ == '__main__':
    main()
