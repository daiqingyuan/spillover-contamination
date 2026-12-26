#!/usr/bin/env python3
"""Archive of the fifteenth OSF addendum (the language-model module with ten times the learning rates, E4).

Writes once osf_addendum_llm_strength_v01/Llm_strength_addendum_v01.zip (fixed member dates, sorted members) and MANIFEST.json;
README.md and the form texts are written by hand beside them and their SHA-256 are recorded here. Requires the freeze record
of E4 with every file it pins unchanged, and the emulation bundle built from the frozen design.
Usage: python3 scripts/build_osf_addendum_llm_strength_v01.py
"""
from pathlib import Path
import hashlib, io, json, sys, zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import freeze_llm_module_strength_v01 as FZ  # noqa: E402

FOLDER = ROOT / 'osf_addendum_llm_strength_v01'
ZIP = FOLDER / 'Llm_strength_addendum_v01.zip'
BUNDLE = 'dist/llm_strength_emulation_bundle_manifest_v01.json'
COPIES = ('run_llm_module_strength_v01', 'verify_llm_module_strength_session_v01', 'analyze_llm_module_strength_v01',
          'compare_llm_module_strength_predictions_v01', 'build_llm_module_strength_colab_v01', 'repack_llm_module_strength_mirror_v01')
MEMBERS = (FZ.DESIGN, FZ.RECORD, FZ.DERIVATION, 'protocol/LLM_STRENGTH_DESIGN_DRAFT_v01.md', 'scripts/derive_llm_strength_v01.py',
           'scripts/compare_llm_strength_with_formal_v01.py', 'scripts/freeze_llm_module_strength_v01.py', 'scripts/test_llm_strength_derivation_v01.py',
           'scripts/test_compare_llm_strength_with_formal_v01.py', BUNDLE, 'dist/START_HERE_LLM_STRENGTH_EMULATION_v01.txt') + tuple(
           f'scripts/{c}.py' for c in COPIES) + tuple(f'scripts/test_{c}.py' for c in COPIES) + ('scripts/test_analyze_llm_module_strength_sessions_v01.py',)
EARLIER = ('dyg8e', 'hkcs6', 'gfn5z', 'twqfg', '2pk5x', 'fgmcu', 'suy6g', 'bm6k2', 'btqaw', '2eqj4', '9e4ng', 'y42m7', '5dcxg', 'urhs2')
sha = lambda b: hashlib.sha256(b).hexdigest()


def require(ok, msg):
    if not ok:
        raise SystemExit('STOP: ' + msg)


def main():
    require(not ZIP.exists() and not (FOLDER / 'MANIFEST.json').exists(), 'The archive exists already')
    rec = FZ.verify_frozen(ROOT)
    require(len(set(MEMBERS)) == len(MEMBERS) == 24 and all((ROOT / p).is_file() for p in MEMBERS), 'A member is missing or listed twice')
    bundle = json.loads((ROOT / BUNDLE).read_text())
    require(bundle['design_sha256'] == rec['design']['sha256'] and bundle['design_frozen'] is True and bundle['mode'] == 'emu'
            and bundle['files'][FZ.RUNNER] == rec['runner_sha256'] and sha((ROOT / 'dist' / bundle['zip_name']).read_bytes()) == bundle['zip_sha256'],
            'The emulation bundle was not built from the frozen design and runner, or differs from its manifest')
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(MEMBERS):
            info = zipfile.ZipInfo(p, date_time=(2026, 11, 25, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, (ROOT / p).read_bytes())
    data = buf.getvalue()
    ZIP.write_bytes(data)
    texts = {n: sha((FOLDER / n).read_bytes()) for n in ('README.md', 'OSF_ADDENDUM_TEXT_en.md') if (FOLDER / n).exists()}
    manifest = dict(addendum='fifteenth addendum to osf.io/f8up7: the language-model module with ten times the learning rates (E4), before any emulation or training',
                    this_addendum=15, earlier_addenda=list(EARLIER), osf_folder='addendum_llm_strength_v01',
                    zip=dict(name=ZIP.name, sha256=sha(data), bytes=len(data), members=len(MEMBERS)),
                    design_sha256=rec['design']['sha256'], freeze_record_sha256=sha((ROOT / FZ.RECORD).read_bytes()), frozen_utc=rec['created_utc'],
                    derivation_sha256=rec['derivation']['sha256'],
                    bundle=dict(zip=bundle['zip_name'], sha256=bundle['zip_sha256'], manifest_sha256=sha((ROOT / BUNDLE).read_bytes()), notebooks=bundle['notebooks']),
                    texts_sha256=texts, files={p: sha((ROOT / p).read_bytes()) for p in sorted(MEMBERS)})
    (FOLDER / 'MANIFEST.json').write_text(json.dumps(manifest, indent=1) + '\n')
    print(json.dumps(dict(zip=str(ZIP.relative_to(ROOT)), sha256=manifest['zip']['sha256'], bytes=len(data), members=len(MEMBERS), texts=texts), indent=1))


if __name__ == '__main__':
    main()
