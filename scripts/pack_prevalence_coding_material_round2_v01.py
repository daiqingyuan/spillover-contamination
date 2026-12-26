"""Package and manifest of the round-2 (series-level) coding material of the prevalence study, version 2.0, written before
any round-2 coding (process step 5 of the registered design, protocol/prevalence_design_v01.json; https://osf.io/suy6g).

The material was built by scripts/make_prevalence_coding_material_round2_v01.py (evidence/prevalence_v01/coding_v01/
material_v2.0/: workbook, build record) and the two texts were written beforehand (第二轮补充说明_v2.0, 第二编码者说明_v2.0,
.md and .docx). This script checks that the workbook is the one the build record names and that the builder is the one it
was built with, then makes the package for the second coder (second_coder_v2.0: the two instructions and a copy of the blank
workbook), a copy of the blank workbook for the first coding (first_coder_v2.0), and the manifest MANIFEST_v2.0.json with
the SHA-256 of every file. The codebook v1.0 and the documents of round 1 (material_v1.0/文档) stay in use unchanged.
Refuses when an output exists. Every run first passes verify_registered().

Usage: python3 scripts/pack_prevalence_coding_material_round2_v01.py
"""
from __future__ import annotations

import datetime
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import record_prevalence_registration_v01 as REG

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'evidence/prevalence_v01/coding_v01'
MATERIAL, PACKAGE, FIRST = OUT / 'material_v2.0', OUT / 'second_coder_v2.0', OUT / 'first_coder_v2.0'
BUILDER = ROOT / 'scripts/make_prevalence_coding_material_round2_v01.py'
WORKBOOK = '编码表_v2.0.xlsx'
TEXTS = ('第二轮补充说明_v2.0.md', '第二轮补充说明_v2.0.docx', '第二编码者说明_v2.0.md', '第二编码者说明_v2.0.docx')
ROUND1 = ('material_v1.0/编码手册_v1.0.md', 'material_v1.0/编码手册_v1.0.docx')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(ok, msg):
    if not ok:
        raise SystemExit('Refused: ' + msg)


def main():
    reg = REG.verify_registered(ROOT)
    build = json.loads((MATERIAL / 'BUILD_v2.0.json').read_text(encoding='utf-8'))
    require(sha(MATERIAL / WORKBOOK) == build['workbook']['sha256'], 'The blank workbook changed after the build')
    require(sha(BUILDER) == build['script_sha256'], 'The builder changed after the build')
    require(all((MATERIAL / t).is_file() for t in TEXTS), 'Write the two texts first')
    require(all((OUT / r).is_file() for r in ROUND1), 'Codebook v1.0 missing')
    require(not PACKAGE.exists() and not FIRST.exists() and not (OUT / 'MANIFEST_v2.0.json').exists(), 'Exists already')
    PACKAGE.mkdir(parents=True)
    shutil.copyfile(MATERIAL / '第二编码者说明_v2.0.docx', PACKAGE / '1_第二编码者说明_v2.0.docx')
    shutil.copyfile(MATERIAL / '第二轮补充说明_v2.0.docx', PACKAGE / '2_第二轮补充说明_v2.0.docx')
    shutil.copyfile(MATERIAL / WORKBOOK, PACKAGE / '3_编码表_第二编码者_v2.0.xlsx')
    FIRST.mkdir(parents=True)
    shutil.copyfile(MATERIAL / WORKBOOK, FIRST / '编码表_第一编码者_v2.0.xlsx')
    files = sorted(p for d in (MATERIAL, PACKAGE, FIRST) for p in d.rglob('*') if p.is_file())
    out = dict(record='coding material of the prevalence study, round 2 (series level), version 2.0; written before any round-2 coding',
               decided='2026-11-23: the material as drafted (build record and the two texts)',
               created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'), registration=reg,
               build=dict(file='material_v2.0/BUILD_v2.0.json', sha256=sha(MATERIAL / 'BUILD_v2.0.json')),
               builder_sha256=build['script_sha256'], script_sha256=sha(__file__),
               files={str(p.relative_to(OUT)): sha(p) for p in files},
               round1_in_use={r: sha(OUT / r) for r in ROUND1}, round1_documents='material_v1.0/文档/ (as in MANIFEST_v1.0.json)',
               note='Blank material: no code of any coder.')
    (OUT / 'MANIFEST_v2.0.json').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(dict(package=sorted(p.name for p in PACKAGE.iterdir()), first=sorted(p.name for p in FIRST.iterdir()),
                          files=len(files), manifest_sha256=sha(OUT / 'MANIFEST_v2.0.json')), ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
