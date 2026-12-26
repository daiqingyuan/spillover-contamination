"""Build the bundle that the two Colab notebooks read, the two notebooks, and the freeze manifest (design v04, section 10).

The bundle is a zip file with fixed member order and time stamps, so that the same files give the same SHA-256. It holds
the files listed in BUNDLE_FILES under Pretraining_Exposure_Audit/ and SOURCE_CHECKSUMS.json (SHA-256 of every file).
The notebooks carry the SHA-256 of the bundle. A bundle or notebook that exists is never replaced: the builder stops if
its new bytes differ, so the zip file that is uploaded and registered stays the file that was built. The manifest lists
the design, the reading copy, the lock file, every bundle file, the bundle, the notebooks, this script, the scripts that
produced the frozen data, the preparation records, the documents that the design refers to and the materials of v03 that
this version replaces.

    python3 -I scripts/hubble_eval_build_bundle_v02.py --project <project directory> --manifest <manifest path> \
        --evidence <preparation evidence directory> [--evidence <another one>]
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
import hubble_eval_common_v02 as C  # noqa: E402

ZIP_NAME = 'pretraining_exposure_hubble_eval_v02.zip'
NOTEBOOKS = {'self_check': 'notebooks/101_colab_hubble_eval_self_check_v02.ipynb',
             'evaluate': 'notebooks/102_colab_hubble_eval_evaluate_v02.ipynb'}
REFERENCES = ('protocol/HUBBLE_STANDARD_CONTROL_EVAL_DESIGN_v03_en.md',
              'protocol/HUBBLE_STANDARD_CONTROL_EVAL_DESIGN_v03_zh.md',
              'protocol/HUBBLE_STANDARD_CONTROL_EVAL_DESIGN_draft_v02_en.md',
              'protocol/HUBBLE_STANDARD_CONTROL_EVAL_DESIGN_draft_v02_zh.md',
              'protocol/HUBBLE_TABLE_REANALYSIS_DESIGN_v01_en.md',
              'evidence/hubble_table_reanalysis_v01/METADATA_CHECK.json')
SCRIPTS = ('hubble_eval_common_v02.py', 'hubble_eval_runner_v02.py', 'hubble_eval_analysis_v02.py',
           'hubble_eval_colab_v02.py', 'hubble_eval_tiny_model_v02.py', 'hubble_eval_self_check_local_v02.py',
           'fake_lm_eval_v02.py', 'test_hubble_eval_runner_v02.py', 'test_hubble_eval_analysis_v02.py',
           'test_hubble_eval_driver_v02.py')
# The scripts that produced data/hubble_eval_v01/ on 2026-12-17, with the modules they import; unchanged since.
DATA_GENERATION = ('scripts/hubble_eval_prepare_tasks_v01.py', 'scripts/hubble_eval_build_mapping_v01.py',
                   'scripts/hubble_eval_common_v01.py', 'scripts/hubble_eval_runner_v01.py')
# The materials of v03 that this version replaces (kept unchanged).
SUPERSEDED = ('protocol/HUBBLE_STANDARD_CONTROL_EVAL_FREEZE_MANIFEST_draft_v01.json',
              'dist/pretraining_exposure_hubble_eval_v01.zip',
              'notebooks/101_colab_hubble_eval_self_check_v01.ipynb',
              'notebooks/102_colab_hubble_eval_evaluate_v01.ipynb',
              'scripts/hubble_eval_analysis_v01.py', 'scripts/hubble_eval_colab_v01.py',
              'scripts/hubble_eval_tiny_model_v01.py', 'scripts/hubble_eval_self_check_local_v01.py',
              'scripts/hubble_eval_build_bundle_v01.py', 'scripts/fake_lm_eval_v01.py',
              'scripts/test_hubble_eval_runner_v01.py', 'scripts/test_hubble_eval_analysis_v01.py',
              'scripts/test_hubble_eval_driver_v01.py')
SUPERSEDED_DIRS = ('evidence/hubble_eval_v01_preparation/local_self_check',)


def bundle_files(project):
    files = ['scripts/' + s for s in SCRIPTS]
    files += [C.DESIGN, C.LOCK_FILE, C.PUBLIC_TABLE, C.TASK_CONFIG_RECORD]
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


def write_once(path, data):
    """Write data unless the file exists; an existing file with other bytes stops the build."""
    path = Path(path)
    if path.exists():
        if path.read_bytes() != data:
            raise SystemExit(f'{path} exists with other bytes; a built file is never replaced (use a new version)')
        return 'kept'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return 'written'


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
        print('mirror before the release failed:', type(exc).__name__, flush=True)
    try:
        drive.flush_and_unmount()
    except Exception as exc:
        print('Drive flush failed:', type(exc).__name__, flush=True)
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
import hubble_eval_colab_v02 as D
DRIVE_BASE = DRIVE_PROJECT / 'runs' / D.C.RUNS_NAME
print('bundle verified;', len(CHECKS), 'files')
HF_TOKEN_FROM_SECRETS = D.colab_secret_token()  # None without the optional secret; the value is never printed
'''

SELF_CHECK = '''S = D.Session(PROJECT, DRIVE_BASE, '/content', 'self_check', ZIP_SHA, hf_token=HF_TOKEN_FROM_SECRETS)
del HF_TOKEN_FROM_SECRETS
REPORT = D.self_check(S)
for c in REPORT['checks']:
    print(('PASS ' if c['passed'] else 'FAIL ') + c['check'])
if not REPORT['passed']:
    raise RuntimeError('Self-check did not pass; report: ' + str(S.session_dir / 'SELF_CHECK_REPORT.json'))
print('Self-check passed:', S.run_id)
'''

PARAMS = '''#@title 登记地址（登记之后填写，例如 %(example)s）
REGISTRATION_URL = ''  #@param {type:"string"}
'''

EVALUATE = '''S = D.Session(PROJECT, DRIVE_BASE, '/content', 'evaluate', ZIP_SHA, hf_token=HF_TOKEN_FROM_SECRETS)
del HF_TOKEN_FROM_SECRETS
D.check_gates(S, REGISTRATION_URL)
D.gpu_check(S)
D.build_environment(S)
D.enable_token(S)
D.gpu_runtime_check(S)
D.verify_task_config(S)
D.verify_datasets(S)
RESULT = D.evaluate(S, REGISTRATION_URL)
for h in RESULT['hypotheses']:
    print(h['id'], h['status'])
print('environment check:', RESULT['environment_check']['status'])
print('K4:', RESULT['k4_reading']['statement'])
print('Evaluation completed:', S.run_id)
'''

TOKEN_NOTE = ('可选：Hugging Face 只读 token。在 huggingface.co 的 Settings → Access Tokens 新建一个 **Read** 类型的 token，'
              '再在 Colab 左侧钥匙图标（Secrets）里添加名为 `HF_TOKEN` 的 secret，打开 Notebook access。不添加也可以，'
              '下载都是匿名的，遇到限流会自动重试。token 只经环境变量传给子进程，不写进任何记录；不是 Read 类型时 notebook '
              '会停下。')

MD = {
    'self_check_head': '# 101 Hubble 1B/100B 评测：自检（不评测任何 Hubble 模型）\n\n'
                       '把 `%(zip_name)s` 放在 Drive 的 `Pretraining_Exposure_Audit/` 下。运行时类型选 GPU（**L4 或 A100**），'
                       '点“全部运行”，授权 Drive。\n\n'
                       '自检的内容：建环境并核对版本；核对可选的 token；核对任务配置和测试集；用虚拟模型跑完八个任务的全部题目，'
                       '核对题目对应表；运行全部模拟测试；下载四个模型，核对文件并在 meta 设备上加载结构（不做任何计算）；用随机'
                       '初始化的两层小模型对每个任务的前 8 题做格式检查。结束后自动断开，出错时也一样。\n\n' + TOKEN_NOTE,
    'evaluate_head': '# 102 Hubble 1B/100B 评测：正式评测（登记之后才运行）\n\n'
                     '先在第 0 步填写登记地址（不能为空，也不能是示例地址）。需要同一源码包的自检已经通过：notebook 会读回自检'
                     '报告，核对它的 SHA-256、GPU 核对和每个必需步骤。运行时类型选 GPU（**L4 或 A100**），点“全部运行”，'
                     '授权 Drive。\n\n'
                     '顺序：P 的八个任务，环境核对（记录下来之后才开始 S），S，C1，C2，冻结的分析。可以续跑：断开后再运行一次，'
                     '已完成的“模型–任务”会跳过。同一时间只开一个评测运行。结束后自动断开，出错时也一样。\n\n' + TOKEN_NOTE,
    'params': '## 0. 登记地址',
    'verify': '## 1. 挂载 Drive，核验源码包',
    'self_check': '## 2. 自检',
    'evaluate': '## 2. 评测',
    'release': '## 3. 释放运行时',
    'self_check_tail': '只有出现 **Self-check passed** 才算通过。报告在 Drive 上 `Pretraining_Exposure_Audit/runs/%(runs)s` '
                       '下的 `sessions` 目录里，名为 `SELF_CHECK_REPORT.json`。',
    'evaluate_tail': '只有出现 **Evaluation completed** 才表示全部完成。结果在 Drive 上 `Pretraining_Exposure_Audit/runs/'
                     '%(runs)s/evaluation/analysis/RESULT.json`，供本地核验的分卷在 `runs/%(runs)s/export` 里。',
}


def cell(kind, text):
    lines = text.splitlines(keepends=True)
    c = dict(cell_type=kind, metadata={}, source=lines)
    if kind == 'code':
        c.update(execution_count=None, outputs=[])
    return c


def notebook(which, zip_sha):
    v = dict(zip_name=ZIP_NAME, zip_sha=zip_sha, runs=C.RUNS_NAME, example='https://osf.io/xxxxx')
    if which == 'self_check':
        cells = [cell('markdown', MD['self_check_head'] % v), cell('markdown', MD['verify']),
                 cell('code', VERIFY % v), cell('markdown', MD['self_check']), cell('code', SELF_CHECK),
                 cell('markdown', MD['release']), cell('code', "release_runtime('self-check finished')\n"),
                 cell('markdown', MD['self_check_tail'] % v)]
    else:
        cells = [cell('markdown', MD['evaluate_head']), cell('markdown', MD['params']), cell('code', PARAMS % v),
                 cell('markdown', MD['verify']), cell('code', VERIFY % v), cell('markdown', MD['evaluate']),
                 cell('code', EVALUATE), cell('markdown', MD['release']),
                 cell('code', "release_runtime('evaluation finished')\n"), cell('markdown', MD['evaluate_tail'] % v)]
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
    ap.add_argument('--evidence', required=True, action='append',
                    help='directory of preparation records, relative to --project (repeatable)')
    a = ap.parse_args()
    project = Path(a.project).resolve()
    files = bundle_files(project)
    data, checks = build_zip(project, files)
    zip_sha = hashlib.sha256(data).hexdigest()
    state = {'dist/' + ZIP_NAME: write_once(project / 'dist' / ZIP_NAME, data)}
    nb_hashes = {}
    for which, rel in NOTEBOOKS.items():
        payload = notebook(which, zip_sha)
        state[rel] = write_once(project / rel, payload)
        nb_hashes[rel] = hashlib.sha256(payload).hexdigest()
    ev = {}
    for d in a.evidence:
        ev.update({p.relative_to(project).as_posix(): C.sha256_file(p) for p in sorted((project / d).rglob('*'))
                   if p.is_file()})
    zh = C.DESIGN.replace('_en.md', '_zh.md')
    manifest = dict(
        freeze='Hubble 1B/100B models and their standard control: evaluation design v04',
        written_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
        rule='Every file below is frozen by its SHA-256. The bundle is what the notebooks read; the notebooks carry '
             'its SHA-256. The bundle is registered as the file itself, as built, and is never rebuilt. Of the '
             'evaluation notebook only the registration address is filled in at run time. Registration follows a '
             'passed self-check in Colab of this bundle; no model is evaluated before.',
        design=dict(path=C.DESIGN, sha256=C.sha256_file(project / C.DESIGN)),
        design_reading_copy=dict(path=zh, sha256=C.sha256_file(project / zh),
                                 note='Chinese reading copy; the English design is the registered text'),
        lock_file=dict(path=C.LOCK_FILE, sha256=C.sha256_file(project / C.LOCK_FILE)),
        bundle=dict(path='dist/' + ZIP_NAME, sha256=zip_sha, bytes=len(data), files=len(checks) + 1),
        bundle_files=checks,
        notebooks=nb_hashes,
        builder=dict(path='scripts/hubble_eval_build_bundle_v02.py',
                     sha256=C.sha256_file(project / 'scripts/hubble_eval_build_bundle_v02.py')),
        data_generation=dict(note='the scripts that produced data/hubble_eval_v01/ on 2026-12-17, with the modules '
                                  'they import; unchanged since',
                             files={f: C.sha256_file(project / f) for f in DATA_GENERATION}),
        models={r: dict(repo=m['repo'], commit=m['commit'], weights_sha256=m['weights_sha256'],
                        weights_bytes=C.WEIGHTS_BYTES) for r, m in C.MODELS.items()},
        datasets=C.DATASETS, lm_eval_commit=C.LM_EVAL_COMMIT, hubble_commit=C.HUBBLE_COMMIT,
        references={r: C.sha256_file(project / r) for r in REFERENCES},
        superseded=dict(note='materials of design v03, replaced by this version and kept unchanged',
                        files=dict({f: C.sha256_file(project / f) for f in SUPERSEDED}, **{
                            p.relative_to(project).as_posix(): C.sha256_file(p) for d in SUPERSEDED_DIRS
                            for p in sorted((project / d).rglob('*')) if p.is_file()})),
        preparation_records=ev)
    C.write_json_atomic(project / a.manifest, manifest)
    print(json.dumps(dict(bundle=manifest['bundle'], notebooks=nb_hashes, files=state, manifest=a.manifest), indent=1))


if __name__ == '__main__':
    main()
