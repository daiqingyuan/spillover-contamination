"""Freeze the Wikipedia batch-2 design and write its freeze record (protocol/wiki_batch2_freeze_record_v01.json).

Sets the design status to frozen (only the status and frozen_utc fields change), then records the SHA-256 of the frozen
design, of the design document v03, of the analysis-plan draft and of every code and test file that batch 2 uses.
Refuses to run twice or after any batch-2 output exists. Makes no request and reads no page view.
Usage: python3 freeze_wiki_batch2_v01.py
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / 'protocol/wiki_batch2_design_v01.json'
RECORD = ROOT / 'protocol/wiki_batch2_freeze_record_v01.json'
FILES = ['protocol/TPAMI_DOMAIN_DESIGN_DRAFT_v03.md', 'protocol/tpami_analysis_plan_v01.json',
         'scripts/acquire_wiki_batch2_v01.py', 'scripts/tpami_wiki_worlds_v01.py', 'scripts/tpami_policies_v01.py',
         'scripts/prepare_wiki_batch2_v01.py', 'scripts/prepare_wiki_block1_extension_v01.py',
         'scripts/test_acquire_wiki_batch2_v01.py', 'scripts/test_tpami_wiki_worlds_v01.py', 'scripts/test_tpami_policies_v01.py',
         'scripts/freeze_wiki_batch2_v01.py']
sha = lambda p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def main():
    for p in ('data/raw/wiki_batch2_v01', 'data/wiki_batch2_v01', 'data/controlled/wiki_batch2_v01', 'data/controlled/wiki_block1_extension_v01'):
        if (ROOT / p).exists():
            raise RuntimeError('Batch-2 output already exists: ' + p)
    if RECORD.exists():
        raise RuntimeError('Already frozen')
    d = json.loads(DESIGN.read_text())
    if d['status'] != 'draft_not_frozen':
        raise RuntimeError('Unexpected design status: ' + d['status'])
    d['status'] = 'frozen_before_batch2_acquisition'
    d['frozen_utc'] = datetime.now(timezone.utc).isoformat()
    DESIGN.write_text(json.dumps(d, indent=1, ensure_ascii=False) + '\n')
    for key, pin in d['block1_pins'].items():
        if sha(pin['path']) != pin['sha256']:
            raise RuntimeError('Block-1 pin changed: ' + key)
    record = dict(record_id='wiki_batch2_freeze_record_v01', created_utc=d['frozen_utc'],
                  design=dict(path='protocol/wiki_batch2_design_v01.json', sha256=sha('protocol/wiki_batch2_design_v01.json')),
                  files={p: sha(p) for p in FILES}, block1_pins=d['block1_pins'],
                  note=('Frozen before any batch-2 request. The analysis plan is recorded here as a draft; it and the scorer are frozen '
                        'separately before any batch-2 or extension prediction is generated. Later changes to any file above are deviations.'))
    RECORD.write_text(json.dumps(record, indent=1, ensure_ascii=False) + '\n')
    print(json.dumps(dict(design_sha256=record['design']['sha256'], frozen_utc=record['created_utc']), indent=1))


if __name__ == '__main__':
    main()
