"""Freeze the acquisition design of the pilot of the language-model module, before any text of the acquisition is fetched.

  1. protocol/llm_module_pilot_acquisition_design_v01.json: status frozen_before_pilot_acquisition, frozen_utc
  2. scripts/acquire_llm_module_pilot_v01.py: DESIGN_SHA set to the SHA-256 of the frozen design
  3. protocol/llm_module_pilot_acquisition_freeze_record_v01.json: the SHA-256 of the design, of the acquisition script and
     of the other files below
Refuses when the record exists, when the design is not a draft, or when the pilot data folder exists. Everything is computed
in memory and checked first; the files are written at the end, the record last.
Usage: python3 scripts/freeze_llm_module_pilot_acquisition_v01.py
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json

ROOT = Path(__file__).resolve().parents[1]
DESIGN = 'protocol/llm_module_pilot_acquisition_design_v01.json'
SCRIPT = 'scripts/acquire_llm_module_pilot_v01.py'
RECORD = 'protocol/llm_module_pilot_acquisition_freeze_record_v01.json'
OTHERS = ('scripts/llm_module_text_v01.py', 'scripts/count_llm_module_feasibility_v01.py', 'scripts/test_acquire_llm_module_pilot_v01.py',
          'scripts/test_llm_module_text_v01.py', 'scripts/freeze_llm_module_pilot_acquisition_v01.py',
          'scripts/test_freeze_llm_module_pilot_acquisition_v01.py')
SCRIPT_LINE = "DESIGN_SHA = None      # written when the acquisition design is frozen\n"
DATA = 'data/llm_module_v01/pilot'


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze(root=ROOT, now=None):
    root = Path(root)
    require(not (root / RECORD).exists(), 'Already frozen: ' + RECORD)
    missing = [p for p in (DESIGN, SCRIPT) + OTHERS if not (root / p).is_file()]
    require(not missing, 'Missing files: ' + ', '.join(missing))
    require(not (root / DATA).exists(), 'The pilot data folder exists; the freeze precedes the acquisition: ' + DATA)
    design = json.loads((root / DESIGN).read_text())
    require(design['status'] == 'draft_not_frozen', 'The acquisition design is not a draft')
    script = (root / SCRIPT).read_text()
    require(script.count(SCRIPT_LINE) == 1, 'The acquisition script does not hold the line to pin')
    utc = now or datetime.now(timezone.utc).isoformat()
    design.update(status='frozen_before_pilot_acquisition', frozen_utc=utc)
    design_text = json.dumps(design, indent=1, ensure_ascii=False) + '\n'
    design_sha = hashlib.sha256(design_text.encode()).hexdigest()
    script_text = script.replace(SCRIPT_LINE, f"DESIGN_SHA = '{design_sha}'      # frozen acquisition design ({RECORD})\n")
    record = dict(record_id='llm_module_pilot_acquisition_freeze_record_v01', created_utc=utc, design=dict(path=DESIGN, sha256=design_sha),
                  acquisition_script_sha256=hashlib.sha256(script_text.encode()).hexdigest(), files={p: sha(root / p) for p in OTHERS},
                  note=('Frozen before the acquisition of the pilot texts. Test runs of the acquisition script before this freeze were made in '
                        'scratch folders and are not evidence (design: text.chunk_length, text.development). The acquisition script refuses to '
                        'run outside its test mode unless the design SHA-256 equals DESIGN_SHA.'))
    for rel, text in ((DESIGN, design_text), (SCRIPT, script_text), (RECORD, json.dumps(record, indent=1) + '\n')):
        (root / rel).write_text(text, encoding='utf-8', newline='\n')
    require(sha(root / DESIGN) == design_sha and sha(root / SCRIPT) == record['acquisition_script_sha256'], 'Written files differ from the recorded hashes')
    return record


if __name__ == '__main__':
    print(json.dumps(freeze(), indent=1))
