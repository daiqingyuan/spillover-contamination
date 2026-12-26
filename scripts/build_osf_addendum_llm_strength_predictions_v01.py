#!/usr/bin/env python3
"""Archive of the sixteenth OSF addendum: the predictions of E4 archived before any training session, amendment A of E4,
and the decision on the wind domain.

Writes once osf_addendum_llm_strength_predictions_v01/Llm_strength_predictions_addendum_v01.zip (fixed member dates, sorted
members) and MANIFEST.json; README.md and the form texts are written beside them before this script runs and their SHA-256 are
recorded here. Requires: E4 frozen and registered (https://osf.io/sqxjg) with every pinned file unchanged; amendment A recorded
with its pinned files unchanged; the prediction archive of E4 with every file it lists unchanged; the seven verification
records of the emulation sessions passed, each equal to its export index; the training bundle built after the archive, holding
the archive manifest and recording amendment A, its notebooks equal to its manifest; no training record or result.
Usage: python3 scripts/build_osf_addendum_llm_strength_predictions_v01.py
"""
from pathlib import Path
import hashlib, io, json, sys, zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import freeze_llm_module_strength_v01 as FZ  # noqa: E402
import build_llm_module_strength_colab_release_v01 as RL  # noqa: E402

FOLDER = ROOT / 'osf_addendum_llm_strength_predictions_v01'
ZIP = FOLDER / 'Llm_strength_predictions_addendum_v01.zip'
EV = 'evidence/llm_strength_v01'
FAMILIES = ('qwen3_17b', 'eurollm_17b', 'granite4_1b')
RUNS = ('qwen3_17b_emu_a', 'qwen3_17b_emu_b', 'qwen3_17b_emu_b_r1', 'eurollm_17b_emu_a', 'eurollm_17b_emu_b',
        'granite4_1b_emu_a', 'granite4_1b_emu_b')
ARCHIVE = f'{EV}/predictions/ARCHIVE_MANIFEST.json'
REFERENCES = f'{EV}/predictions/REFERENCES.json'
EMU_MANIFEST = 'dist/llm_strength_emulation_bundle_manifest_v01.json'
TRAIN_MANIFEST = 'dist/llm_strength_training_bundle_manifest_v01.json'
WIND = 'protocol/wind_domain_decision_v01.json'
MEMBERS = ((ARCHIVE, REFERENCES)
           + tuple(f'{EV}/analysis/emu/{f}/{n}' for f in FAMILIES for n in ('RESULT.json', 'RECORDS.csv'))
           + tuple(f'{EV}/sessions/{r}_verification.json' for r in RUNS)
           + tuple(f'{EV}/exports/{r}/export_index.json' for r in RUNS)
           + (f'{EV}/exports/qwen3_17b_emu_b_drive_mirror/MIRROR_RECEIPT.json',
              'dist/llm_strength_continuation_qwen3_17b_emu_b_r1_v01.json',
              'notebooks/125_colab_llm_strength_qwen3_17b_emu_b_r1_v01.ipynb',
              EMU_MANIFEST, TRAIN_MANIFEST, 'dist/START_HERE_LLM_STRENGTH_TRAINING_v01.txt',
              RL.AMENDMENT, 'scripts/record_llm_module_strength_amendment_a_v01.py',
              'scripts/build_llm_module_strength_colab_release_v01.py',
              'scripts/test_build_llm_module_strength_colab_release_v01.py',
              'protocol/llm_module_formal_worlds_pin_v01.json', WIND,
              'scripts/build_osf_addendum_llm_strength_predictions_v01.py'))
EARLIER = ('dyg8e', 'hkcs6', 'gfn5z', 'twqfg', '2pk5x', 'fgmcu', 'suy6g', 'bm6k2', 'btqaw', '2eqj4', '9e4ng', 'y42m7', '5dcxg',
           'urhs2', 'sqxjg')
sha = lambda b: hashlib.sha256(b).hexdigest()
fsha = lambda rel: sha((ROOT / rel).read_bytes())


def require(ok, msg):
    if not ok:
        raise SystemExit('STOP: ' + msg)


def main():
    require(not ZIP.exists() and not (FOLDER / 'MANIFEST.json').exists(), 'The archive exists already')
    rec = FZ.verify_frozen(ROOT)
    RL.check_amendment(ROOT)
    require(len(set(MEMBERS)) == len(MEMBERS) == 35 and all((ROOT / p).is_file() for p in MEMBERS), 'A member is missing or listed twice')
    design = rec['design']['sha256']
    am = json.loads((ROOT / ARCHIVE).read_text())
    require(am['design_sha256'] == design and am['no_training_result_exists'] is True and am['references_sha256'] == fsha(REFERENCES),
            'The archive manifest is not the archive of the frozen design')
    for rel, digest in am['files'].items():
        require(fsha(f'{EV}/{rel}') == digest, 'An archived file changed: ' + rel)
    for r in RUNS:
        v = json.loads((ROOT / EV / 'sessions' / f'{r}_verification.json').read_text())
        idx = json.loads((ROOT / EV / 'exports' / r / 'export_index.json').read_text())
        require(v['status'] == 'passed' and v['design_sha256'] == design and v['kind'] == 'emu', 'A verification record did not pass: ' + r)
        require(idx['archive_sha256'] == v['export']['archive_sha256'], 'An export index differs from its verification record: ' + r)
    train = json.loads((ROOT / TRAIN_MANIFEST).read_text())
    require(train['mode'] == 'train' and train['design_sha256'] == design and train['prediction_archive_manifest_sha256'] == fsha(ARCHIVE)
            and train['files'].get(ARCHIVE) == fsha(ARCHIVE) and fsha(f"dist/{train['zip_name']}") == train['zip_sha256']
            and train['release_amendment']['sha256'] == fsha(RL.AMENDMENT),
            'The training bundle does not hold the archive manifest or does not record amendment A')
    require({n: fsha(f'notebooks/{n}') for n in train['notebooks']} == train['notebooks'], 'A training notebook differs from the bundle manifest')
    require(not (ROOT / EV / 'analysis' / 'train').exists() and not list((ROOT / EV / 'sessions').glob('*_train_*'))
            and not (ROOT / EV / 'predictions' / 'COMPARISON.json').exists(), 'A training record or result exists')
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
    manifest = dict(addendum='sixteenth addendum to osf.io/f8up7: the predictions of E4 archived before any training session, amendment A of E4, and the wind domain',
                    this_addendum=16, earlier_addenda=list(EARLIER), osf_folder='addendum_llm_strength_predictions_v01',
                    zip=dict(name=ZIP.name, sha256=sha(data), bytes=len(data), members=len(MEMBERS)),
                    design_sha256=design, freeze_record_sha256=fsha(FZ.RECORD), archive_manifest_sha256=fsha(ARCHIVE), archived_utc=am['created_utc'],
                    predictions=am['predictions'],
                    training_bundle=dict(zip=train['zip_name'], sha256=train['zip_sha256'], manifest_sha256=fsha(TRAIN_MANIFEST), notebooks=train['notebooks']),
                    amendment_a_sha256=fsha(RL.AMENDMENT), wind_decision_sha256=fsha(WIND),
                    texts_sha256=texts, files={p: fsha(p) for p in sorted(MEMBERS)})
    (FOLDER / 'MANIFEST.json').write_text(json.dumps(manifest, indent=1) + '\n')
    print(json.dumps(dict(zip=str(ZIP.relative_to(ROOT)), sha256=manifest['zip']['sha256'], bytes=len(data), members=len(MEMBERS), texts=texts), indent=1))


if __name__ == '__main__':
    main()
