#!/usr/bin/env python3
"""Archive of the OSF addendum of the training-mode diagnostic of the frozen-gradient emulation for Chronos-2 (E1b).

Writes once osf_addendum_gradpred_trainmode_v01/Gradpred_trainmode_addendum_v01.zip (fixed member dates, sorted members) and
MANIFEST.json. README.md and OSF_ADDENDUM_TEXT_en.md are written by hand beside them; this script checks that they carry the
number of the addendum, every earlier addendum and the SHA-256 of the design, the freeze record and the session bundle, and
records their SHA-256. Requires the freeze record of the diagnostic with every file it pins unchanged, the session bundle and
notebooks built from the frozen design, and no export or result of a session. Every member and both texts pass the internal
check of the words that do not belong in a registration (release/check_registered_words_v01.py, not published).
Usage: python3 scripts/build_osf_addendum_gradpred_trainmode_v01.py
"""
from pathlib import Path
import hashlib, importlib.util, io, json, zipfile

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / 'osf_addendum_gradpred_trainmode_v01'
ZIP = FOLDER / 'Gradpred_trainmode_addendum_v01.zip'
OSF_FOLDER = 'addendum_gradpred_trainmode_v01'
SELF = 'scripts/build_osf_addendum_gradpred_trainmode_v01.py'
FREEZE = 'protocol/gradpred_trainmode_freeze_record_v01.json'
BUNDLE = 'dist/gradpred_trainmode_bundle_manifest_v01.json'
MEMBERS = ('protocol/gradpred_trainmode_design_v01.json', FREEZE, 'protocol/GRADPRED_TRAINMODE_DESIGN_DRAFT_v01.md',
           'scripts/gradpred_core_v01b.py', 'scripts/run_gradpred_trainmode_v01.py', 'scripts/build_gradpred_trainmode_colab_v01.py',
           'scripts/analyze_gradpred_trainmode_v01.py', 'scripts/freeze_gradpred_trainmode_v01.py', 'scripts/test_gradpred_core_v01b.py',
           'scripts/test_run_gradpred_trainmode_v01.py', 'scripts/test_build_gradpred_trainmode_colab_v01.py', 'scripts/test_analyze_gradpred_trainmode_v01.py',
           'scripts/test_freeze_gradpred_trainmode_v01.py', BUNDLE, 'dist/START_HERE_GRADPRED_TRAINMODE_v01.txt', SELF)
TEXTS = ('README.md', 'OSF_ADDENDUM_TEXT_en.md')
EARLIER = ('dyg8e', 'hkcs6', 'gfn5z', 'twqfg', '2pk5x', 'fgmcu', 'suy6g', 'bm6k2', 'btqaw', '2eqj4', '9e4ng', 'y42m7', '5dcxg', 'urhs2', 'sqxjg', 'vsk3w')
ORDINAL = {17: 'Seventeenth', 18: 'Eighteenth', 19: 'Nineteenth'}
LATER = 'evidence/gradpred_trainmode_v01'
sha = lambda b: hashlib.sha256(b).hexdigest()


def require(ok, msg):
    if not ok:
        raise SystemExit('STOP: ' + msg)


def first_hit():
    path = ROOT / 'release/check_registered_words_v01.py'
    require(path.is_file(), 'The internal word check is missing: release/check_registered_words_v01.py')
    spec = importlib.util.spec_from_file_location('check_registered_words_v01', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.first_hit


def main():
    require(not ZIP.exists() and not (FOLDER / 'MANIFEST.json').exists(), 'The archive exists already')
    require(not (ROOT / LATER).exists(), 'Results of a session exist: ' + LATER)
    fr = json.loads((ROOT / FREEZE).read_text())
    changed = [p for p, h in fr['files'].items() if sha((ROOT / p).read_bytes()) != h]
    require(not changed, 'Frozen files changed: ' + ', '.join(changed))
    bundle = json.loads((ROOT / BUNDLE).read_text())
    require(bundle['design_sha256'] == fr['design_sha256'] and bundle['freeze_record_sha256'] == sha((ROOT / FREEZE).read_bytes()),
            'The bundle was built from another design or freeze record')
    require(sha((ROOT / 'dist' / bundle['zip_name']).read_bytes()) == bundle['zip_sha256'], 'The bundle differs from its manifest')
    require(all(sha((ROOT / 'notebooks' / n).read_bytes()) == h for n, h in bundle['notebooks'].items()), 'A notebook differs from the bundle manifest')
    this = len(EARLIER) + 1
    texts = {n: (FOLDER / n).read_text(encoding='utf-8') for n in TEXTS}
    needed = [ORDINAL[this] + ' addendum', fr['design_sha256'], sha((ROOT / FREEZE).read_bytes()), bundle['zip_sha256'], fr['created_utc'], OSF_FOLDER]
    needed += [f'https://osf.io/{x}' for x in EARLIER]
    for n, text in texts.items():
        missing = [x for x in needed if x not in text]
        require(not missing, f'{n} lacks: ' + ', '.join(missing))
    require(sha((ROOT / BUNDLE).read_bytes()) in texts['README.md'], 'README.md lacks the SHA-256 of the bundle manifest')
    hit = first_hit()
    for where, text in [(p, (ROOT / p).read_text(encoding='utf-8')) for p in MEMBERS] + list(texts.items()):
        found = hit(text)
        require(found is None, f'{where} contains {found!r}')
    date = tuple(int(x) for x in fr['created_utc'][:10].split('-')) + (0, 0, 0)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(MEMBERS):
            info = zipfile.ZipInfo(p, date_time=date)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, (ROOT / p).read_bytes())
    data = buf.getvalue()
    ZIP.write_bytes(data)
    manifest = dict(addendum=f'{ORDINAL[this].lower()} addendum to osf.io/f8up7: training-mode emulation of Chronos-2 under two conditions of the '
                             'exposure-intensity study (post hoc diagnostic of osf.io/urhs2)',
                    this_addendum=this, earlier_addenda=list(EARLIER), osf_folder=OSF_FOLDER,
                    zip=dict(name=ZIP.name, sha256=sha(data), bytes=len(data), members=len(MEMBERS)),
                    design_sha256=fr['design_sha256'], freeze_record_sha256=sha((ROOT / FREEZE).read_bytes()), frozen_utc=fr['created_utc'],
                    bundle=dict(zip=bundle['zip_name'], sha256=bundle['zip_sha256'], manifest_sha256=sha((ROOT / BUNDLE).read_bytes()), notebooks=bundle['notebooks']),
                    texts_sha256={n: sha((FOLDER / n).read_bytes()) for n in TEXTS}, files={p: sha((ROOT / p).read_bytes()) for p in sorted(MEMBERS)})
    (FOLDER / 'MANIFEST.json').write_text(json.dumps(manifest, indent=1) + '\n')
    print(json.dumps(dict(zip=str(ZIP.relative_to(ROOT)), sha256=manifest['zip']['sha256'], bytes=len(data), members=len(MEMBERS),
                          texts=manifest['texts_sha256']), indent=1))


if __name__ == '__main__':
    main()
