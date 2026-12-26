#!/usr/bin/env python3
"""Archive of the fourteenth OSF addendum (emulation under the conditions of the exposure-intensity study, E1).

Writes once osf_addendum_gradpred_intensity_v01/Gradpred_intensity_addendum_v01.zip (fixed member dates, sorted members)
and MANIFEST.json; README.md and the two form texts are written by hand beside them and their SHA-256 are recorded here.
Requires the freeze record of the study and that every file it pins is unchanged.
Usage: python3 scripts/build_osf_addendum_gradpred_intensity_v01.py
"""
from pathlib import Path
import hashlib, io, json, zipfile

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / 'osf_addendum_gradpred_intensity_v01'
ZIP = FOLDER / 'Gradpred_intensity_addendum_v01.zip'
FREEZE = 'protocol/gradpred_intensity_freeze_record_v01.json'
MEMBERS = ('protocol/gradpred_intensity_design_v01.json', FREEZE, 'protocol/gradpred_intensity_step0_reference_v01.json',
           'protocol/EMULATION_STRENGTH_DESIGN_DRAFT_v01.md', 'scripts/gradpred_intensity_inputs_v01.py', 'scripts/run_gradpred_intensity_v01.py',
           'scripts/analyze_gradpred_intensity_v01.py', 'scripts/build_gradpred_intensity_colab_v01.py', 'scripts/test_gradpred_intensity_v01.py',
           'scripts/extract_intensity_step0_v01.py', 'scripts/freeze_gradpred_intensity_v01.py', 'dist/gradpred_intensity_bundle_manifest_v01.json',
           'dist/START_HERE_GRADPRED_INTENSITY_v01.txt')
EARLIER = ('dyg8e', 'hkcs6', 'gfn5z', 'twqfg', '2pk5x', 'fgmcu', 'suy6g', 'bm6k2', 'btqaw', '2eqj4', '9e4ng', 'y42m7', '5dcxg')
sha = lambda b: hashlib.sha256(b).hexdigest()


def require(ok, msg):
    if not ok:
        raise SystemExit('STOP: ' + msg)


def main():
    require(not ZIP.exists() and not (FOLDER / 'MANIFEST.json').exists(), 'The archive exists already')
    fr = json.loads((ROOT / FREEZE).read_text())
    changed = [p for p, h in fr['files'].items() if sha((ROOT / p).read_bytes()) != h]
    require(not changed, 'Frozen files changed: ' + ', '.join(changed))
    bundle = json.loads((ROOT / 'dist/gradpred_intensity_bundle_manifest_v01.json').read_text())
    require(bundle['design_sha256'] == fr['design_sha256'] and bundle['freeze_record_sha256'] == sha((ROOT / FREEZE).read_bytes()),
            'The bundle was built from another design or freeze record')
    require(sha((ROOT / 'dist' / bundle['zip_name']).read_bytes()) == bundle['zip_sha256'], 'The bundle differs from its manifest')
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(MEMBERS):
            info = zipfile.ZipInfo(p, date_time=(2026, 11, 25, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, (ROOT / p).read_bytes())
    data = buf.getvalue()
    FOLDER.mkdir(exist_ok=True)
    ZIP.write_bytes(data)
    texts = {n: sha((FOLDER / n).read_bytes()) for n in ('README.md', 'OSF_ADDENDUM_TEXT_en.md') if (FOLDER / n).exists()}
    manifest = dict(addendum='fourteenth addendum to osf.io/f8up7: frozen-gradient emulation under the conditions of the exposure-intensity study (post hoc)',
                    this_addendum=14, earlier_addenda=list(EARLIER), osf_folder=FOLDER.name,
                    zip=dict(name=ZIP.name, sha256=sha(data), bytes=len(data), members=len(MEMBERS)),
                    design_sha256=fr['design_sha256'], freeze_record_sha256=sha((ROOT / FREEZE).read_bytes()), frozen_utc=fr['created_utc'],
                    bundle=dict(zip=bundle['zip_name'], sha256=bundle['zip_sha256'], manifest_sha256=sha((ROOT / 'dist/gradpred_intensity_bundle_manifest_v01.json').read_bytes()),
                                notebooks=bundle['notebooks']),
                    texts_sha256=texts, files={p: sha((ROOT / p).read_bytes()) for p in sorted(MEMBERS)})
    (FOLDER / 'MANIFEST.json').write_text(json.dumps(manifest, indent=1) + '\n')
    print(json.dumps(dict(zip=str(ZIP.relative_to(ROOT)), sha256=manifest['zip']['sha256'], bytes=len(data), members=len(MEMBERS), texts=texts), indent=1))


if __name__ == '__main__':
    main()
