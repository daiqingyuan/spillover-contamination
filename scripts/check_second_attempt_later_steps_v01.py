"""Outputs of the later-step scripts before and after the changes for the second attempt of the station domains, on the
same inputs, with the second attempt not started and no world left out.

Two copies of the project as it was before the formal acquisitions of the first attempt (no launch record, no formal
acquisition, no gate record; the domain-run design draft with the paths of the first attempt) are built in a temporary
folder: 'now' holds the scripts as they are, 'before' the same scripts with the versions kept in
evidence/station_second_attempt_v01/later_steps/before_change/scripts/ in place of the changed ones. scripts/ and
protocol/ are copies, so that every module finds its own copy of the project; the other folders hold links to the
project's entries. Each snippet runs in its own process in each copy:

  job_lists      the job lists of every training and emulation session of both station domains on the 2020 rehearsal
                 worlds (runner test mode), and the emulation runner's input checks of the first world of each domain;
  run_freeze     the freeze of the domain runs in a temporary project (formal-marked copies of the GHCN rehearsal worlds
                 for both domains, as in its tests): the design, the plan and the analysis script written, the record;
  emulation_bundle   the dry run of the emulation bundle builder (both rehearsal domains);
  training_bundle    the training bundle of both domains on their rehearsal worlds in the runner's test mode;
  bundle_inputs  the inputs of the bundle freeze record;
  verification   a synthetic session export verified by the session verifier;
  analysis       the domain analysis of one family on the formal-marked rehearsal worlds with synthetic sessions
                 (scripts/test_second_attempt_gap_analysis_v01.py, all 16 worlds): records, bootstrap draws, result, the
                 prediction scoring of the same forecasts.
Outputs must be equal byte for byte. Where an output holds the SHA-256 of a changed script, of a bundle that contains
one, or of a record that pins one, that value is replaced by a label before the comparison; times and the temporary
folder are replaced likewise. Keys that are allowed to differ are listed with the result (the pins of the new modules in
the freeze record). Writes evidence/station_second_attempt_v01/later_steps/EQUIVALENCE_v01.json.
Usage (project root): python3 scripts/check_second_attempt_later_steps_v01.py [--only NAME ...]
With --only the named parts run and their results are added to the file (parts of other script versions are dropped);
passed is true when every part has run on the current scripts and passed.
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, hashlib, json, os, re, shutil, subprocess, sys, tempfile

ROOT = Path(__file__).resolve().parents[1]
BEFORE = ROOT / 'evidence/station_second_attempt_v01/later_steps/before_change'
OUT = ROOT / 'evidence/station_second_attempt_v01/later_steps/EQUIVALENCE_v01.json'
CHANGED = tuple(sorted(p.name for p in (BEFORE / 'scripts').glob('*.py')
                       if hashlib.sha256(p.read_bytes()).hexdigest() != hashlib.sha256((ROOT / 'scripts' / p.name).read_bytes()).hexdigest()))
COPIED = ('scripts', 'protocol')
LINKED_ENTRIES = ('dist', 'notebooks', 'evidence', 'dist_rehearsal', 'data')
ABSENT = ('protocol/single_domain_gate_record_v01.json', 'data/domains_v01/formal_launch_v01.json', 'data/domains_v01/formal_launches_v01.jsonl',
          'data/domains_v01/usgs', 'data/domains_v01/ghcn', 'data/domains_v01/usgs_formal_acquire.log', 'data/domains_v01/usgs_formal_build.log',
          'data/domains_v01/ghcn_formal_acquire.log', 'data/domains_v01/ghcn_formal_build.log', 'data/domains_v02')
sha = lambda b: hashlib.sha256(b).hexdigest()

HEAD = '''import hashlib, json, re, sys
from pathlib import Path
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / 'scripts'))
sha = lambda b: hashlib.sha256(b).hexdigest()
tmp = Path(sys.argv[1])
'''
TAIL = '''
print('RESULT=' + json.dumps(out, sort_keys=True, default=str))
'''
SNIPPETS = dict(
    job_lists='''
import run_tpami_domain_v01 as M
import run_gradpred_domain_v01 as GD
M.P.TEST_MODE = True
d = json.loads(M.DESIGN.read_text())
out = {}
for dom in M.DOMAINS:
    wd = ROOT / f'data/domains_rehearsal_v01/{dom}_2020_worlds'
    for s, (family, domain, group) in sorted(M.sessions().items()):
        if domain == dom:
            out['train_' + s] = M.job_list(s, d, wd)
    for s, (families, domain, group) in sorted(GD.sessions().items()):
        if domain == dom:
            out['emulate_' + s] = GD.job_list(s, wd)
    out['input_checks_' + dom] = GD.check_inputs(f'check_{dom}', wd)
''',
    run_freeze='''
import freeze_tpami_domain_runs_v01 as F
import test_freeze_tpami_domain_runs_v01 as TF
root = TF.project(tmp)
rec = F.freeze(root, now='2026-11-21T00:00:00+00:00')
out = dict(record=rec, written={p: sha((root / p).read_bytes()) for p in (F.DESIGN, F.PLAN, F.ANALYSIS)},
           runner_is_the_script_with_its_pin=(root / F.RUNNER).read_text() == (ROOT / F.RUNNER).read_text().replace(
               F.RUNNER_LINE, f"DESIGN_SHA = '{rec['design']['sha256']}'  # frozen design (protocol/tpami_domain_runs_freeze_record_v01.json)\\n"))
''',
    emulation_bundle='''
import build_gradpred_domain_colab_v01 as B
payload, manifest, notebooks = B.build(dry_run=True)
out = dict(manifest=manifest, notebooks={n: b.decode() for n, b in notebooks.items()})
''',
    training_bundle='''
import build_tpami_domain_colab_v01 as D
d = json.loads(D.M.DESIGN.read_text())
for dom in D.M.DOMAINS:
    d['domains'][dom]['worlds'] = f'data/domains_rehearsal_v01/{dom}_2020_worlds'
    d['input_pins'][dom] = None
D.M.P.TEST_MODE = True
payload, manifest, notebooks = D.build(d, domains=D.M.DOMAINS, files=[f for f in D.FILES if not f.endswith('tpami_domain_runs_freeze_record_v01.json')])
for p in D.PREDICTION_MANIFESTS:
    (tmp / p).parent.mkdir(parents=True, exist_ok=True); (tmp / p).write_text('{}')
out = dict(manifest=manifest, notebooks={n: b.decode() for n, b in notebooks.items()}, prediction_files=D.prediction_files(tmp))
''',
    bundle_inputs='''
import freeze_gradpred_domain_later_v01 as FZ
out = dict(inputs=FZ.inputs('bundle', FZ.STATION),
           earlier={f"{c['name']}.{k}": list(FZ.earlier_records(k, c)) for c in (FZ.STATION, FZ.WIND) for k in FZ.KINDS})
''',
    verification='''
import shutil
import run_tpami_domain_v01 as M
import test_verify_tpami_domain_session_v01 as TV
import verify_tpami_domain_session_v01 as V
worlds = tmp / 'worlds'                               # as the fixture of the verifier's tests: a formal-marked, pinned copy
shutil.copytree(TV.REHEARSAL, worlds)
man = json.loads((worlds / 'manifest.json').read_text())
man['mode'] = 'formal'
(worlds / 'manifest.json').write_text(json.dumps(man))
d = json.loads(M.DESIGN.read_text())
d['domains']['ghcn']['worlds'] = str(worlds)
d['input_pins']['ghcn'] = dict(manifest_sha256=sha((worlds / 'manifest.json').read_bytes()),
                               world_metadata_sha256={w: sha((worlds / w / 'world_metadata.json').read_bytes()) for w in M.world_names(man)})
M.design = lambda: d
M.DESIGN_SHA = 'ee' * 32
work = tmp / 'work'
work.mkdir()
export, manifest, freeze = TV.make_export(work, d)
V.MANIFEST, V.FREEZE_RECORD = manifest, freeze
V.main(['--session', TV.SESSION, '--export', str(export), '--dest', str(tmp / 'copies'), '--record', str(tmp / 'rec.json')])
out = dict(record=json.loads((tmp / 'rec.json').read_text()), jobs=M.job_list(TV.SESSION, d))
''',
    analysis='''
import test_second_attempt_gap_analysis_v01 as G
res = G.run(G.make_env(tmp / 'full'))
out = dict(rows=res['rows'], draws={k: sha(v.tobytes()) for k, v in sorted(res['keep'].items())}, result=res['result'],
           emulated=res['emulated'], sessions=res['sessions'], emulation=res['emulation'], input_checks=res['checks'])
''')
ALLOWED = dict(run_freeze=('record.files.scripts/station_domains_v02.py', 'record.files.scripts/station_second_attempt_v01.py',
                           'record.files.scripts/prepare_station_worlds_v02.py', 'record.files.scripts/second_attempt_input_pins_v01.py'))


def build_copy(base, name, before):
    m = Path(base) / name
    m.mkdir()
    for entry in ROOT.iterdir():
        if entry.name in COPIED:
            shutil.copytree(entry, m / entry.name, ignore=shutil.ignore_patterns('__pycache__'))
        elif entry.name in LINKED_ENTRIES:
            (m / entry.name).mkdir()
            for e in entry.iterdir():
                if f'{entry.name}/{e.name}' not in ABSENT and e.name != 'domains_v01':
                    os.symlink(e, m / entry.name / e.name)
        else:
            os.symlink(entry, m / entry.name)
    (m / 'data/domains_v01').mkdir()
    for e in (ROOT / 'data/domains_v01').iterdir():
        if f'data/domains_v01/{e.name}' not in ABSENT:
            os.symlink(e, m / 'data/domains_v01' / e.name)
    for rel in ABSENT:
        if (m / rel).exists() and not (m / rel).is_symlink():
            (m / rel).unlink()
    shutil.copyfile(BEFORE / 'protocol/tpami_domain_runs_design_v01.json', m / 'protocol/tpami_domain_runs_design_v01.json')
    if before:
        for script in CHANGED:
            shutil.copyfile(BEFORE / 'scripts' / script, m / 'scripts' / script)
    present = [rel for rel in ABSENT if (m / rel).exists()]
    if present:
        raise RuntimeError('The copy holds files of the formal acquisitions: ' + ', '.join(present))
    return m


def labels(copy):
    """Values that differ because a script changed: the SHA-256 of each changed script in this copy."""
    return {sha((copy / 'scripts' / n).read_bytes()): f'<sha256 of scripts/{n}>' for n in CHANGED}


def run(snippet, copy, scratch):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    for k in [k for k in env if k.startswith('TPAMI_PILOT_') or k in ('PYTHONPATH', 'USGS_API_KEY')]:
        env.pop(k)
    proc = subprocess.run([sys.executable, '-c', HEAD + snippet + TAIL, str(scratch)], cwd=copy, env=env, capture_output=True, text=True, timeout=900)
    lines = [l for l in proc.stdout.splitlines() if l.startswith('RESULT=')]
    if proc.returncode != 0 or not lines:
        raise RuntimeError(f'{snippet[:50]!r} failed in {copy}: {proc.stderr[-3000:]}')
    return lines[-1][len('RESULT='):]


def normalise(text, copy, scratch, extra):
    """The output with the copy's own paths, the times and the values that follow from a changed script replaced by labels."""
    for value, label in sorted({**labels(copy), **extra}.items(), key=lambda kv: -len(kv[0])):
        text = text.replace(value, label)
    text = text.replace(str(scratch), '<scratch>').replace(str(copy), '<copy>')
    return re.sub(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?\+00:00', '<utc>', text)


def derived(key, raw):
    """Values of an output that follow from the SHA-256 of a changed script, with their labels."""
    out = {}
    if key in ('emulation_bundle', 'training_bundle'):
        man = raw['manifest']
        out[man['zip_sha256']] = '<sha256 of the bundle>'
        out[f'"zip_bytes": {man["zip_bytes"]}'] = '"zip_bytes": "<size of the bundle>"'
        out.update({v: f'<sha256 of notebook {n}>' for n, v in man.get('notebooks', {}).items()})
    if key == 'run_freeze':
        out[raw['record']['runner_sha256']] = '<sha256 of the runner with its pin>'
    if key == 'verification':
        out[raw['record']['verifier_sha256']] = '<sha256 of the verifier>'
    if key == 'analysis':          # the stand-in freeze and verification records of the test hold the SHA-256 of the runner and the verifier
        out[raw['result']['freeze_record']['sha256']] = '<sha256 of the stand-in freeze record>'
        out.update({e['verification_record']['sha256']: f'<sha256 of the stand-in verification record of {s}>' for s, e in raw['result']['engineering'].items()})
    return out


def dict_diff(a, b, prefix=''):
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            out += dict_diff(a.get(k), b.get(k), f'{prefix}{k}.')
        return out
    return [] if a == b else [prefix.rstrip('.')]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', nargs='*', choices=sorted(SNIPPETS))
    a = ap.parse_args(argv)
    names = a.only or list(SNIPPETS)
    fresh = dict(check='later steps before and after the changes for the second attempt; second attempt not started, no world left out',
                  created_utc=datetime.now(timezone.utc).isoformat(), python=sys.version.split()[0], changed_scripts=list(CHANGED),
                  before={n: sha((BEFORE / 'scripts' / n).read_bytes()) for n in CHANGED}, now={n: sha((ROOT / 'scripts' / n).read_bytes()) for n in CHANGED},
                  replaced_before_comparison=('SHA-256 of the changed scripts, of bundles and notebooks that hold one, of the runner with its pin, of the '
                                              "stand-in freeze and verification records of the analysis test (they hold the runner's and the verifier's "
                                              'SHA-256); times; the path of the copy'))
    result = fresh
    if a.only and OUT.is_file():                           # a run in parts: the parts of the same script versions are kept
        kept = json.loads(OUT.read_text())
        if kept.get('before') == fresh['before'] and kept.get('now') == fresh['now']:
            result = dict(kept, created_utc=fresh['created_utc'])
    with tempfile.TemporaryDirectory() as tmp:
        copies = dict(before=build_copy(tmp, 'before', True), now=build_copy(tmp, 'now', False))
        for key in names:
            texts, raws = {}, {}
            for version, copy in copies.items():
                scratch = Path(tmp) / f'scratch_{key}'          # the same path for both versions: files written there are hashed
                scratch.mkdir()
                raw = run(SNIPPETS[key], copy, scratch)
                raws[version] = json.loads(raw)
                texts[version] = normalise(raw, copy, scratch, derived(key, raws[version]))
                shutil.rmtree(scratch, ignore_errors=True)
            views = {v: json.loads(t) for v, t in texts.items()}
            diff = dict_diff(views['before'], views['now'])
            allowed = set(ALLOWED.get(key, ()))
            result[key] = dict(equal_bytes=texts['before'] == texts['now'], differing=diff, allowed_to_differ=sorted(allowed),
                               passed=set(diff) <= allowed, output_sha256={v: sha(t.encode()) for v, t in texts.items()},
                               output_bytes={v: len(t) for v, t in texts.items()})
            print(key, 'passed' if result[key]['passed'] else 'FAILED', 'differing:', diff[:8], flush=True)
    done = [k for k in SNIPPETS if k in result]
    result['parts_run'] = done
    result['passed'] = len(done) == len(SNIPPETS) and all(result[k]['passed'] for k in SNIPPETS)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1) + '\n')
    print(json.dumps(dict(passed=result['passed'], out=str(OUT.relative_to(ROOT))), indent=1))


if __name__ == '__main__':
    main()
