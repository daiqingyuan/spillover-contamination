"""Freezes the control pretrained from scratch in the streamflow domain (E8) before any model of the study is trained on a GPU.

  1. protocol/pretrain_scratch_usgs_design_v01.json          status and frozen_utc
  2. scripts/run_pretrain_scratch_usgs_v01.py                DESIGN_SHA set
  3. protocol/pretrain_scratch_usgs_freeze_record_v01.json   the design, the scripts and tests of the study, every project file
                                                             that they import (base files, among them the frozen files of the
                                                             registered control), the corpus plan, the world pack, the Chinese
                                                             design text and the state at the freeze
Refuses unless the design is a draft and equals what the design script writes from the modules, the stored world pack equals
the pack that the modules build from the pinned world files, the corpus plan equals the pin of the design, and nothing of the
formal stages exists: the decision of the pilot, a registration record, bundles, session verifications, pilot or analysis
results. The CPU rehearsal and the record of the facts read for the design may exist and are recorded as not being evidence.
Usage: python3 scripts/freeze_pretrain_scratch_usgs_v01.py
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, sys

ROOT = Path(__file__).resolve().parents[1]
DESIGN, RECORD, RUNNER = 'protocol/pretrain_scratch_usgs_design_v01.json', 'protocol/pretrain_scratch_usgs_freeze_record_v01.json', 'scripts/run_pretrain_scratch_usgs_v01.py'
RUNNER_LINE = "DESIGN_SHA = None                      # pinned by the freeze\n"
STATUS = 'frozen_before_any_formal_session'
TEXT = 'protocol/PRETRAIN_SCRATCH_USGS_DESIGN_DRAFT_v02.md'
SCRIPTS = ('scripts/pretrain_scratch_usgs_v01.py', 'scripts/pretrain_scratch_usgs_standin_v01.py', 'scripts/pretrain_scratch_usgs_design_v01.py',
           'scripts/prepare_pretrain_scratch_usgs_v01.py', 'scripts/build_pretrain_scratch_usgs_colab_v01.py', 'scripts/verify_pretrain_scratch_usgs_session_v01.py',
           'scripts/analyze_pretrain_scratch_usgs_v01.py', 'scripts/freeze_pretrain_scratch_usgs_v01.py', 'scripts/rehearse_pretrain_scratch_usgs_v01.py',
           'scripts/pretrain_scratch_usgs_feasibility_v01.py')
TESTS = ('scripts/test_pretrain_scratch_usgs_v01.py', 'scripts/test_run_pretrain_scratch_usgs_v01.py', 'scripts/test_verify_pretrain_scratch_usgs_session_v01.py',
         'scripts/test_analyze_pretrain_scratch_usgs_v01.py', 'scripts/test_build_pretrain_scratch_usgs_colab_v01.py', 'scripts/test_freeze_pretrain_scratch_usgs_v01.py')
IMPORTED = ('pretrain_scratch_usgs_v01', 'pretrain_scratch_usgs_standin_v01', 'pretrain_scratch_usgs_design_v01', 'prepare_pretrain_scratch_usgs_v01',
            'build_pretrain_scratch_usgs_colab_v01', 'verify_pretrain_scratch_usgs_session_v01', 'analyze_pretrain_scratch_usgs_v01', 'run_pretrain_scratch_usgs_v01',
            'prepare_station_same_date_v01', 'analyze_tpami_domain_v01', 'score_tpami_wiki_v01', 'pretrain_scratch_corpus_v01')
EVIDENCE = 'evidence/pretrain_scratch_usgs_v01'
LATER = ('protocol/pretrain_scratch_usgs_pilot_decision_v01.json', 'protocol/pretrain_scratch_usgs_osf_registration_v01.json', EVIDENCE + '/sessions', EVIDENCE + '/pilot',
         EVIDENCE + '/analysis', EVIDENCE + '/exploratory', EVIDENCE + '/run_copies', EVIDENCE + '/exports', 'dist/pretrain_scratch_usgs_pilot_bundle_manifest_v01.json',
         'dist/pretrain_scratch_usgs_confirmatory_bundle_manifest_v01.json')
NOT_EVIDENCE = (EVIDENCE + '/feasibility/FEASIBILITY_v01.json', EVIDENCE + '/rehearsal_cpu_v01/RESULT.json', EVIDENCE + '/TESTS_BEFORE_FREEZE_v01.txt')


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(d):
    return json.dumps(d, indent=1) + '\n'


def imported_files(root=ROOT):
    """Every file under scripts/ that the modules of the study import, directly or not, other than the files of the study."""
    sys.path.insert(0, str(Path(root) / 'scripts'))
    for name in IMPORTED:
        __import__(name)
    scripts = (Path(root) / 'scripts').resolve()
    found = {Path(m.__file__).resolve() for m in list(sys.modules.values()) if getattr(m, '__file__', None)}
    rel = sorted('scripts/' + p.name for p in found if p.parent == scripts)
    return tuple(p for p in rel if p not in SCRIPTS + TESTS + (RUNNER,))


def check_design(d):
    """The draft equals what the design script writes now from the modules and the pinned files."""
    import pretrain_scratch_usgs_design_v01 as G
    require(G.build() == d, 'The design differs from what the design script writes')


def check_pack(d):
    """The stored world pack equals the pack that the modules build from the pinned world files."""
    import numpy as np
    import pretrain_scratch_usgs_v01 as U
    arrays, worlds, material, sources = U.build_pack()
    pack = ROOT / d['worlds']['pack']
    manifest = json.loads((pack / 'manifest.json').read_text(encoding='utf-8'))
    require(manifest['worlds'] == worlds and manifest['material'] == material and manifest['sources'] == sources == d['worlds']['sources'], 'The manifest of the world pack differs from the rebuilt material')
    with np.load(pack / 'worlds_v01.npz', allow_pickle=False) as z:
        require(sorted(z.files) == sorted(arrays) and all(z[k].dtype == a.dtype and z[k].shape == a.shape and z[k].tobytes() == a.tobytes() for k, a in arrays.items()),
                'The arrays of the world pack differ from the rebuilt material')
    return len(arrays)


def freeze(root=ROOT, now=None, base=None, checks=True):
    root = Path(root)
    require(not (root / RECORD).exists(), 'Already frozen: ' + RECORD)
    base = imported_files(root) if base is None else tuple(base)
    missing = [p for p in (DESIGN, RUNNER, TEXT) + SCRIPTS + TESTS + base if not (root / p).is_file()]
    require(not missing, 'Missing files: ' + ', '.join(missing))
    existing = [p for p in LATER if (root / p).exists()]
    require(not existing, 'The freeze precedes the stage records, the bundles and every result: ' + ', '.join(existing))
    text = (root / DESIGN).read_text(encoding='utf-8')
    d = json.loads(text)
    require(d['status'] == 'draft' and 'frozen_utc' not in d and dump(d) == text, 'Not a draft in the layout of the design script: ' + DESIGN)
    require(sha(root / d['corpus']['plan']) == d['corpus']['plan_sha256'], 'The corpus plan differs from the design')
    pack = json.loads((root / d['worlds']['pack'] / 'manifest.json').read_text())
    require(sha(root / d['worlds']['pack'] / 'worlds_v01.npz') == pack['worlds_sha256'] == d['worlds']['pack_sha256']
            and sha(root / d['worlds']['pack'] / 'manifest.json') == d['worlds']['pack_manifest_sha256'], 'The world pack differs from the design')
    require(all(sha(root / p) == h for p, h in d['relation']['called_files'].items()), 'A file of the registered control differs from the design')
    rebuilt = None
    if checks:
        check_design(d)
        rebuilt = check_pack(d)
    runner = (root / RUNNER).read_text(encoding='utf-8')
    require(runner.count(RUNNER_LINE) == 1, 'No line to pin in the runner')
    utc = now or datetime.now(timezone.utc).isoformat()
    d.update(status=STATUS, frozen_utc=utc)
    design_text = dump(d)
    design_sha = hashlib.sha256(design_text.encode()).hexdigest()
    runner_text = runner.replace(RUNNER_LINE, f"DESIGN_SHA = '{design_sha}'   # frozen design ({RECORD})\n")
    (root / DESIGN).write_text(design_text, encoding='utf-8', newline='\n')
    (root / RUNNER).write_text(runner_text, encoding='utf-8', newline='\n')
    record = dict(record_id='pretrain_scratch_usgs_freeze_record_v01', created_utc=utc, design=dict(path=DESIGN, sha256=design_sha),
                  runner=dict(path=RUNNER, sha256=hashlib.sha256(runner_text.encode()).hexdigest()), design_text=dict(path=TEXT, sha256=sha(root / TEXT)),
                  scripts={p: sha(root / p) for p in SCRIPTS}, tests={p: sha(root / p) for p in TESTS}, base_files={p: sha(root / p) for p in base},
                  registered_control=dict(registration='https://osf.io/2eqj4', design_sha256=d['relation']['registered_design_sha256'], called_files=d['relation']['called_files']),
                  corpus=dict(plan=d['corpus']['plan'], plan_sha256=d['corpus']['plan_sha256'], digest=d['corpus']['digest'], real=d['corpus']['real'], synthetic=d['corpus']['synthetic']),
                  world_pack=dict(path=d['worlds']['pack'], worlds_sha256=d['worlds']['pack_sha256'], manifest_sha256=d['worlds']['pack_manifest_sha256'], sources=d['worlds']['sources'],
                                  arrays_equal_to_the_rebuilt_material=rebuilt),
                  state_at_freeze=dict(
                      formal_sessions='none: no pilot session and no confirmatory session has run',
                      gpu_training='none: no model of this study was trained on a GPU',
                      cpu_rehearsal=('an engineering rehearsal in test mode (scripts/rehearse_pretrain_scratch_usgs_v01.py): a micro model, not the architecture of the study, was '
                                     'trained for 300 steps with 3 repeats on a toy corpus for the three arms of every session, on the material of world_01 and world_02 standing '
                                     'in for every world; it computed toy values of the pilot rule and of the readings, listed in its record; no material of a confirmatory world '
                                     'entered; the tests of the study train the same micro model on the same stand-in material'),
                      numbers_read='listed in the design text, section 8, and in the record of the facts read for the design',
                      not_evidence={p: sha(root / p) for p in NOT_EVIDENCE if (root / p).is_file()}),
                  note=('Frozen before the pilot and the confirmatory run. The runner refuses formal jobs unless the design equals DESIGN_SHA; the decision of the pilot is '
                        'written by scripts/analyze_pretrain_scratch_usgs_v01.py from the verified pilot session by the rule of the design; the local tools of the formal '
                        'stages refuse to run when a frozen file differs from this record.'))
    (root / RECORD).write_text(json.dumps(record, indent=1) + '\n', encoding='utf-8', newline='\n')
    require(sha(root / DESIGN) == design_sha and sha(root / RUNNER) == record['runner']['sha256'], 'Written files differ from the recorded hashes')
    return record


if __name__ == '__main__':
    r = freeze()
    print(json.dumps({k: r[k] for k in ('record_id', 'created_utc', 'design', 'runner', 'design_text', 'corpus', 'world_pack')}, indent=1))
    print('scripts', len(r['scripts']), 'tests', len(r['tests']), 'base files', len(r['base_files']))
