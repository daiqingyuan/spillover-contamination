"""Record of amendment A of E4 (protocol/llm_module_strength_amendment_a_v01.json): the notebooks of the training sessions, and
every continuation notebook built after this record, release the Colab runtime when the session ends. Written once, before the
training bundle is built. Checks that E4 is frozen and registered (scripts/record_llm_module_strength_registration_v01.py,
verify_registered), that no training bundle or training notebook exists, and that the tests of the amendment pass; pins the
wrapper, its test, the frozen builder and the file the release code comes from.
Usage (project root): python3 scripts/record_llm_module_strength_amendment_a_v01.py
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, os, subprocess, sys, tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import record_llm_module_strength_registration_v01 as RG  # noqa: E402

RECORD = 'protocol/llm_module_strength_amendment_a_v01.json'
WRAPPER = 'scripts/build_llm_module_strength_colab_release_v01.py'
TEST = 'scripts/test_build_llm_module_strength_colab_release_v01.py'
FILES = (WRAPPER, TEST, 'scripts/build_intensity_wiki_colab_v01.py', 'scripts/build_llm_module_strength_colab_v01.py',
         'scripts/test_build_llm_module_strength_colab_v01.py', 'scripts/record_llm_module_strength_amendment_a_v01.py',
         'protocol/llm_module_strength_freeze_record_v01.json', 'protocol/llm_module_strength_registration_record_v01.json')
LATER = ('dist/llm_strength_training_bundle_manifest_v01.json', 'dist/pretraining_exposure_llm_strength_training_v01.zip',
         'notebooks/130_colab_llm_strength_qwen3_17b_train_a_v01.ipynb')
require = RG.require


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    require(not (ROOT / RECORD).exists(), RECORD + ' exists')
    present = [p for p in LATER if (ROOT / p).exists()]
    require(not present, 'The amendment precedes the training bundle and notebooks: ' + ', '.join(present))
    reg = RG.verify_registered(ROOT)
    base = tempfile.mkdtemp(prefix='e4_amendment_a_')
    p = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', f'--basetemp={base}/t', TEST], cwd=ROOT,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ''
    require(p.returncode == 0 and ' passed' in tail and 'failed' not in tail and 'error' not in tail, 'The tests of the amendment failed:\n' + p.stdout[-3000:])
    utc = datetime.now(timezone.utc).isoformat()
    rec = dict(
        record_id='llm_module_strength_amendment_a_v01', created_utc=utc, date_perth='2026-11-25',
        amends=dict(design='protocol/llm_module_strength_design_v01.json', section='sessions.bundles', registration=reg['url'],
                    registration_record=reg['record'], registration_record_sha256=reg['sha256']),
        decision=('2026-11-25: the notebooks of the training sessions of E4, and every continuation notebook built after this record, release the '
                  'Colab runtime when the session ends: after the export is written, and after any cell that fails, once the records are mirrored to Drive'),
        change=('the notebooks are built by scripts/build_llm_module_strength_colab_release_v01.py, which calls the frozen builder of E4 unchanged and '
                'then, in every notebook, appends the release code of the notebooks of the exposure-intensity study (RELEASE of '
                'scripts/build_intensity_wiki_colab_v01.py) to the first code cell, inserts after the last code cell a heading and a code cell with '
                'FINAL of the same script, adds one paragraph to the introduction and renumbers the cell ids; the instructions get one more line'),
        unchanged=('the bundle (its zip is the zip of the frozen builder, byte for byte), the runner, the job lists, the jobs, every other cell of the '
                   'notebooks, the export, the verification, the analysis and the prediction comparison'),
        applies_to=('the training bundle and notebooks 130 to 135, and continuation notebooks built after this record; the emulation notebooks 124 to 129 '
                    'and the continuation notebook 125 (qwen3_17b_emu_b, part 1) were built and run before it, without the release'),
        registration_plan='registered on OSF with the prediction archive of E4, before any training session',
        tests=dict(command=f'python3 -m pytest -q -p no:cacheprovider --basetemp=<temporary folder> {TEST}', summary=tail),
        files={f: sha(ROOT / f) for f in FILES})
    with open(ROOT / RECORD, 'x', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False, indent=1) + '\n')
    print(json.dumps(dict(record=RECORD, sha256=sha(ROOT / RECORD), tests=tail, created_utc=utc), indent=1))


if __name__ == '__main__':
    main()
