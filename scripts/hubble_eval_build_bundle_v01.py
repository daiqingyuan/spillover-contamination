"""Build the bundle that the two Colab notebooks read, the two notebooks, and the freeze manifest (design v03, section 10).

The bundle is a zip file with fixed member order and time stamps, so that the same files give the same SHA-256. It holds
the files listed in BUNDLE_FILES under Pretraining_Exposure_Audit/ and SOURCE_CHECKSUMS.json (SHA-256 of every file).
The notebooks carry the SHA-256 of the bundle; the manifest lists the design, the reading copy, the lock file, every
bundle file, the bundle, the notebooks, this script and the preparation records.

    python3 -I scripts/hubble_eval_build_bundle_v01.py --project <project directory> --manifest <manifest path> \
        --evidence <preparation evidence directory>
"""
import argparse
import datetime
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hubble_eval_common_v01 as C  # noqa: E402

ZIP_NAME = 'pretraining_exposure_hubble_eval_v01.zip'
NOTEBOOKS = {'self_check': 'notebooks/101_colab_hubble_eval_self_check_v01.ipynb',
             'evaluate': 'notebooks/102_colab_hubble_eval_evaluate_v01.ipynb'}
REFERENCES = ('protocol/HUBBLE_STANDARD_CONTROL_EVAL_DESIGN_draft_v02_en.md',
              'protocol/HUBBLE_STANDARD_CONTROL_EVAL_DESIGN_draft_v02_zh.md',
              'protocol/HUBBLE_TABLE_REANALYSIS_DESIGN_v01_en.md',
              'evidence/hubble_table_reanalysis_v01/METADATA_CHECK.json')
SCRIPTS = ('hubble_eval_common_v01.py', 'hubble_eval_runner_v01.py', 'hubble_eval_analysis_v01.py',
           'hubble_eval_colab_v01.py', 'hubble_eval_build_mapping_v01.py', 'hubble_eval_prepare_tasks_v01.py',
           'hubble_eval_tiny_model_v01.py', 'hubble_eval_self_check_local_v01.py', 'fake_lm_eval_v01.py',
           'test_hubble_eval_runner_v01.py', 'test_hubble_eval_analysis_v01.py', 'test_hubble_eval_driver_v01.py')


def bundle_files(project):
    files = ['scripts/' + s for s in SCRIPTS]
    files += [C.DESIGN, C.LOCK_FILE, C.PUBLIC_TABLE, 'data/hubble_eval_v01/TASK_CONFIG_RECORD.json']
    for sub in (C.TASK_DIR, C.MAPPING_DIR):
        files += sorted(p.relative_to(project).as_posix() for p in (project / sub).rglob('*') if p.is_file())
    bad = [f for f in files if '__pycache__' in f or f.endswith('.pyc')]
    if bad:
        raise SystemExit('compiled files in the bundle: ' + ', '.join(bad))
    return sorted(set(files))


def build_zip(project, files):
    checks = {f: C.sha256_file(project / f) for f in files}
    members = [(f, (project / f).read_bytes()) for f in files]
    members.append(('SOURCE_CHECKSUMS.json', (json.dumps(checks, indent=1, sort_keys=True) + '\n').encode()))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        for name, data in sorted(members):
            info = zipfile.ZipInfo('Pretraining_Exposure_Audit/' + name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            info.create_system = 3
            z.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return buf.getvalue(), checks


VERIFY = '''import datetime, hashlib, io, json, os, sys, zipfile
from pathlib import Path, PurePosixPath
sys.dont_write_bytecode = True
S = None


def release_runtime(reason):
    """Mirror the records, let Drive write them, then release the runtime (ends the use of compute units)."""
    from google.colab import drive, runtime
    try:
        if S is not None:
            S.mirror()
    except Exception as exc:
        print('mirror before the release failed:', repr(exc), flush=True)
    try:
        drive.flush_and_unmount()
    except Exception as exc:
        print('Drive flush failed:', repr(exc), flush=True)
    print('releasing the runtime:', reason, flush=True)
    runtime.unassign()


def _release_after_failure(result):
    if result.error_in_exec is not None or result.error_before_exec is not None:
        release_runtime('a cell failed; the records up to the failure are on Drive')


get_ipython().events.register('post_run_cell', _release_after_failure)
from google.colab import drive
drive.mount('/content/drive')
DRIVE_PROJECT = Path('/content/drive/MyDrive/Pretraining_Exposure_Audit')
ZIP_NAME, ZIP_SHA = '%(zip_name)s', '%(zip_sha)s'
payload = (DRIVE_PROJECT / ZIP_NAME).read_bytes()
if hashlib.sha256(payload).hexdigest() != ZIP_SHA:
    raise RuntimeError('Bundle SHA-256 differs from the notebook pin; nothing was extracted')
BUNDLE = Path('/content') / ('hubble_eval_bundle_' + datetime.datetime.now(datetime.timezone.utc).strftime('%%Y%%m%%dT%%H%%M%%S_%%fZ'))
BUNDLE.mkdir(parents=True, exist_ok=False)
with zipfile.ZipFile(io.BytesIO(payload)) as z:
    names = z.namelist()
    if any(not n.startswith('Pretraining_Exposure_Audit/') or '..' in PurePosixPath(n).parts for n in names):
        raise RuntimeError('Unexpected path in bundle')
    z.extractall(BUNDLE)
PROJECT = BUNDLE / 'Pretraining_Exposure_Audit'
CHECKS = json.loads((PROJECT / 'SOURCE_CHECKSUMS.json').read_text())


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for block in iter(lambda: f.read(1 << 23), b''):
            h.update(block)
    return h.hexdigest()


for rel, digest in CHECKS.items():
    if sha_file(PROJECT / rel) != digest:
        raise RuntimeError('Bundle file differs: ' + rel)
extracted = sorted(str(p.relative_to(PROJECT)) for p in PROJECT.rglob('*') if p.is_file())
if extracted != sorted(list(CHECKS) + ['SOURCE_CHECKSUMS.json']):
    raise RuntimeError('Bundle file list differs')
for p in PROJECT.rglob('*'):
    if p.is_file():
        p.chmod(0o444)
sys.path.insert(0, str(PROJECT / 'scripts'))
import hubble_eval_colab_v01 as D
DRIVE_BASE = DRIVE_PROJECT / 'runs' / 'hubble_eval_v01'
print('bundle verified;', len(CHECKS), 'files')
'''

SELF_CHECK = '''S = D.Session(PROJECT, DRIVE_BASE, '/content', 'self_check', ZIP_SHA)
REPORT = D.self_check(S)
for c in REPORT['checks']:
    print(('PASS ' if c['passed'] else 'FAIL ') + c['check'])
if not REPORT['passed']:
    raise RuntimeError('Self-check did not pass; report: ' + str(S.session_dir / 'SELF_CHECK_REPORT.json'))
print('Self-check passed:', S.run_id)
'''

PARAMS = '''#@title 登记地址（登记之后填写，例如 https://osf.io/xxxxx）
REGISTRATION_URL = ''  #@param {type:"string"}
'''

EVALUATE = '''S = D.Session(PROJECT, DRIVE_BASE, '/content', 'evaluate', ZIP_SHA)
D.check_gates(S, REGISTRATION_URL.strip())
D.gpu_check(S)
D.build_environment(S)
D.gpu_runtime_check(S)
D.verify_task_config(S)
D.verify_datasets(S)
RESULT = D.evaluate(S, REGISTRATION_URL.strip())
for h in RESULT['hypotheses']:
    print(h['id'], h['status'])
print('environment check:', RESULT['environment_check']['status'])
print('Evaluation completed:', S.run_id)
'''

MD = {
    'self_check_head': '# 101 Hubble 1B/100B 评测：自检（不评测任何 Hubble 模型）\n\n'
                       '把 `%(zip_name)s` 放在 Drive 的 `Pretraining_Exposure_Audit/` 下。运行时类型选 GPU（**L4 或 A100**），'
                       '点“全部运行”，授权 Drive。\n\n'
                       '自检的内容：建环境并核对版本；核对任务配置和测试集；用虚拟模型跑完八个任务的全部题目，核对题目对应表；'
                       '运行全部模拟测试；下载四个模型，核对文件并在 meta 设备上加载结构（不做任何计算）；用随机初始化的两层小模型'
                       '对每个任务的前 8 题做格式检查。结束后自动断开，出错时也一样。',
    'evaluate_head': '# 102 Hubble 1B/100B 评测：正式评测（登记之后才运行）\n\n'
                     '先在第 0 步填写登记地址。需要同一源码包的自检已经通过。运行时类型选 GPU（**L4 或 A100**），'
                     '点“全部运行”，授权 Drive。\n\n'
                     '顺序：P 的八个任务，环境核对（记录下来之后才开始 S），S，C1，C2，冻结的分析。可以续跑：断开后再运行一次，'
                     '已完成的“模型–任务”会跳过。同一时间只开一个评测运行。结束后自动断开，出错时也一样。',
    'params': '## 0. 登记地址',
    'verify': '## 1. 挂载 Drive，核验源码包',
    'self_check': '## 2. 自检',
    'evaluate': '## 2. 评测',
    'release': '## 3. 释放运行时',
    'self_check_tail': '只有出现 **Self-check passed** 才算通过。报告在 Drive 上 `Pretraining_Exposure_Audit/runs/hubble_eval_v01` '
                       '下的 `sessions` 目录里，名为 `SELF_CHECK_REPORT.json`。',
    'evaluate_tail': '只有出现 **Evaluation completed** 才表示全部完成。结果在 Drive 上 `Pretraining_Exposure_Audit/runs/'
                     'hubble_eval_v01/evaluation/analysis/RESULT.json`，供本地核验的分卷在同一目录下的 `export` 里。',
}


def cell(kind, text):
    lines = text.splitlines(keepends=True)
    c = dict(cell_type=kind, metadata={}, source=lines)
    if kind == 'code':
        c.update(execution_count=None, outputs=[])
    return c


def notebook(which, zip_sha):
    v = dict(zip_name=ZIP_NAME, zip_sha=zip_sha)
    if which == 'self_check':
        cells = [cell('markdown', MD['self_check_head'] % v), cell('markdown', MD['verify']),
                 cell('code', VERIFY % v), cell('markdown', MD['self_check']), cell('code', SELF_CHECK),
                 cell('markdown', MD['release']), cell('code', "release_runtime('self-check finished')\n"),
                 cell('markdown', MD['self_check_tail'])]
    else:
        cells = [cell('markdown', MD['evaluate_head']), cell('markdown', MD['params']), cell('code', PARAMS),
                 cell('markdown', MD['verify']), cell('code', VERIFY % v), cell('markdown', MD['evaluate']),
                 cell('code', EVALUATE), cell('markdown', MD['release']),
                 cell('code', "release_runtime('evaluation finished')\n"), cell('markdown', MD['evaluate_tail'])]
    name = Path(NOTEBOOKS[which]).name
    nb = dict(nbformat=4, nbformat_minor=0, cells=cells,
              metadata=dict(accelerator='GPU', colab=dict(name=name, provenance=[], gpuType='L4'),
                            kernelspec=dict(display_name='Python 3', name='python3'),
                            language_info=dict(name='python')))
    return (json.dumps(nb, indent=1, ensure_ascii=False) + '\n').encode('utf-8')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--project', required=True)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--evidence', required=True, help='directory of the preparation records, relative to --project')
    a = ap.parse_args()
    project = Path(a.project).resolve()
    files = bundle_files(project)
    data, checks = build_zip(project, files)
    zip_sha = hashlib.sha256(data).hexdigest()
    (project / 'dist').mkdir(exist_ok=True)
    (project / 'dist' / ZIP_NAME).write_bytes(data)
    nb_hashes = {}
    for which, rel in NOTEBOOKS.items():
        payload = notebook(which, zip_sha)
        (project / rel).parent.mkdir(parents=True, exist_ok=True)
        (project / rel).write_bytes(payload)
        nb_hashes[rel] = hashlib.sha256(payload).hexdigest()
    evidence = project / a.evidence
    ev = {p.relative_to(project).as_posix(): C.sha256_file(p) for p in sorted(evidence.rglob('*')) if p.is_file()}
    manifest = dict(
        freeze='Hubble 1B/100B models and their standard control: evaluation design v03',
        written_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
        rule='Every file below is frozen by its SHA-256. The bundle is what the notebooks read; the notebooks carry '
             'its SHA-256. Of the evaluation notebook only the registration address is filled in at run time. '
             'Registration follows a passed self-check in Colab of this bundle; no model is evaluated before.',
        design=dict(path=C.DESIGN, sha256=C.sha256_file(project / C.DESIGN)),
        design_reading_copy=dict(path=C.DESIGN.replace('_en.md', '_zh.md'),
                                 sha256=C.sha256_file(project / C.DESIGN.replace('_en.md', '_zh.md')),
                                 note='Chinese reading copy; the English design is the registered text'),
        lock_file=dict(path=C.LOCK_FILE, sha256=C.sha256_file(project / C.LOCK_FILE)),
        bundle=dict(path='dist/' + ZIP_NAME, sha256=zip_sha, bytes=len(data), files=len(checks) + 1),
        bundle_files=checks,
        notebooks=nb_hashes,
        builder=dict(path='scripts/hubble_eval_build_bundle_v01.py',
                     sha256=C.sha256_file(project / 'scripts/hubble_eval_build_bundle_v01.py')),
        models={r: dict(repo=m['repo'], commit=m['commit'], weights_sha256=m['weights_sha256'],
                        weights_bytes=C.WEIGHTS_BYTES) for r, m in C.MODELS.items()},
        datasets=C.DATASETS, lm_eval_commit=C.LM_EVAL_COMMIT, hubble_commit=C.HUBBLE_COMMIT,
        references={r: C.sha256_file(project / r) for r in REFERENCES},
        preparation_records=ev)
    C.write_json_atomic(project / a.manifest, manifest)
    print(json.dumps(dict(bundle=manifest['bundle'], notebooks=nb_hashes, manifest=a.manifest), indent=1))


if __name__ == '__main__':
    main()
