"""Freeze the worlds design of the pilot of the language-model module, after the acquisition and before the similarity
file and the worlds are written.

  1. protocol/llm_module_pilot_worlds_design_v01.json: status frozen_before_pilot_worlds, frozen_utc, and the SHA-256 of
     the acquisition manifest (acquisition.manifest_sha256)
  2. scripts/compute_llm_module_similarity_v01.py and scripts/prepare_llm_module_worlds_v01.py: DESIGN_SHA set
  3. protocol/llm_module_pilot_worlds_freeze_record_v01.json
Refuses unless the acquisition design is frozen and is the one this design names, the acquisition is complete, was made
with that design outside the test mode and its files equal its manifest, and neither the similarity file nor the worlds
folder exists. Everything is checked first; the files are written at the end, the record last.
Usage: python3 scripts/freeze_llm_module_pilot_worlds_v01.py
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json

ROOT = Path(__file__).resolve().parents[1]
DESIGN = 'protocol/llm_module_pilot_worlds_design_v01.json'
SCRIPTS = ('scripts/compute_llm_module_similarity_v01.py', 'scripts/prepare_llm_module_worlds_v01.py')
RECORD = 'protocol/llm_module_pilot_worlds_freeze_record_v01.json'
ACQUISITION_RECORD = 'protocol/llm_module_pilot_acquisition_freeze_record_v01.json'
OTHERS = ('scripts/llm_module_text_v01.py', 'scripts/tpami_policies_v01.py', 'scripts/tpami_wiki_worlds_v01.py',
          'scripts/test_compute_llm_module_similarity_v01.py', 'scripts/test_prepare_llm_module_worlds_v01.py',
          'scripts/freeze_llm_module_pilot_worlds_v01.py', 'scripts/test_freeze_llm_module_pilot_worlds_v01.py',
          'protocol/llm_module_pilot_acquisition_design_v01.json', ACQUISITION_RECORD)
SCRIPT_LINE = "DESIGN_SHA = None      # written when the worlds design is frozen\n"


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def acquisition_state(root, design):
    """The acquisition is the complete one of the frozen acquisition design; returns the SHA-256 of its manifest."""
    spec = design['acquisition']
    rec = json.loads((root / ACQUISITION_RECORD).read_text())
    require(rec['design']['path'] == spec['design'] and rec['design']['sha256'] == spec['design_sha256'] == sha(root / spec['design']),
            'The acquisition design is not the frozen one that the worlds design names')
    folder = root / spec['folder']
    require((folder / 'manifest.json').is_file(), 'The acquisition is not complete: ' + spec['folder'])
    man, report = json.loads((folder / 'manifest.json').read_text()), json.loads((folder / 'report.json').read_text())
    require(man['design_sha256'] == spec['design_sha256'] and report['design_frozen'] and not report['test']
            and report['master_seed'] == design['master_seed'], 'The acquisition was not made with the frozen acquisition design, or is a test run')
    for name, entry in man['files'].items():
        require(sha(folder / name) == entry['sha256'], 'A file of the acquisition differs from its manifest: ' + name)
    return sha(folder / 'manifest.json'), dict(pairs=report['accepted']['pairs'], background=report['accepted']['background'])


def freeze(root=ROOT, now=None):
    root = Path(root)
    require(not (root / RECORD).exists(), 'Already frozen: ' + RECORD)
    missing = [p for p in (DESIGN,) + SCRIPTS + OTHERS if not (root / p).is_file()]
    require(not missing, 'Missing files: ' + ', '.join(missing))
    design = json.loads((root / DESIGN).read_text())
    require(design['status'] == 'draft_not_frozen', 'The worlds design is not a draft')
    manifest_sha, accepted = acquisition_state(root, design)
    existing = [p for p in (design['outputs']['similarity'], design['outputs']['worlds'].split(' ')[0]) if (root / p).exists()]
    require(not existing, 'The freeze precedes the similarity file and the worlds: ' + ', '.join(existing))
    texts = {}
    for rel in SCRIPTS:
        text = (root / rel).read_text()
        require(text.count(SCRIPT_LINE) == 1, 'No line to pin in ' + rel)
        texts[rel] = text
    utc = now or datetime.now(timezone.utc).isoformat()
    design.update(status='frozen_before_pilot_worlds', frozen_utc=utc)
    design['acquisition']['manifest_sha256'] = manifest_sha
    design_text = json.dumps(design, indent=1, ensure_ascii=False) + '\n'
    design_sha = hashlib.sha256(design_text.encode()).hexdigest()
    pinned = f"DESIGN_SHA = '{design_sha}'      # frozen worlds design ({RECORD})\n"
    texts = {rel: text.replace(SCRIPT_LINE, pinned) for rel, text in texts.items()}
    record = dict(record_id='llm_module_pilot_worlds_freeze_record_v01', created_utc=utc, design=dict(path=DESIGN, sha256=design_sha),
                  scripts_sha256={rel: hashlib.sha256(text.encode()).hexdigest() for rel, text in texts.items()},
                  acquisition=dict(manifest_sha256=manifest_sha, accepted=accepted), files={p: sha(root / p) for p in OTHERS},
                  note=('Frozen after the pilot acquisition and before the similarity file and the worlds were written. The two scripts refuse '
                        'to run outside their test mode unless the design SHA-256 equals DESIGN_SHA and the acquisition manifest equals the pin.'))
    for rel, text in [(DESIGN, design_text), *texts.items(), (RECORD, json.dumps(record, indent=1) + '\n')]:
        (root / rel).write_text(text, encoding='utf-8', newline='\n')
    require(sha(root / DESIGN) == design_sha and all(sha(root / rel) == h for rel, h in record['scripts_sha256'].items()),
            'Written files differ from the recorded hashes')
    return record


if __name__ == '__main__':
    print(json.dumps(freeze(), indent=1))
