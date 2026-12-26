"""Build the bundle that the three Colab notebooks of the comparison read, the three notebooks, and the freeze manifest
(design protocol/HUBBLE_COMPARISON_EVAL_DESIGN_v03_en.md, section 14).

The builder of the registered evaluation (scripts/hubble_eval_build_bundle_v02.py, design osf.io/c9y82), with the
files, models and notebooks of the comparison. The bundle is a zip file with fixed member order and time stamps, so that
the same files give the same SHA-256. It holds the files listed in BUNDLE_FILES under Pretraining_Exposure_Audit/ and
SOURCE_CHECKSUMS.json (SHA-256 of every file). The notebooks carry the SHA-256 of the bundle. A bundle or notebook that
exists is never replaced: the builder stops if its new bytes differ, so the zip file that is uploaded and registered
stays the file that was built. The manifest lists the design, the reading copy, the lock file, every bundle file, the
bundle, the notebooks, this script, the scripts that run outside the notebooks, the registered materials used
unchanged, the API records of the models, the preparation records, the materials of phase A and the other files that
the design cites (references).

    python3 -I scripts/hubble_comparison_build_bundle_v01.py --project <project directory> --manifest <manifest path> \
        --evidence <preparation evidence directory> [--evidence <another one>] [--out <directory>]

--out writes the bundle, the notebooks and the manifest under another directory (a dry run, for review); by default
they are written into the project.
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
import hubble_comparison_common_v01 as C  # noqa: E402

ZIP_NAME = 'pretraining_exposure_hubble_comparison_v01.zip'
NOTEBOOKS = {'self_check': 'notebooks/103_colab_hubble_comparison_self_check_v01.ipynb',
             'batch_1': 'notebooks/104_colab_hubble_comparison_batch1_v01.ipynb',
             'batch_2': 'notebooks/105_colab_hubble_comparison_batch2_v01.ipynb'}
GPU_TYPE = {'self_check': 'A100', 'batch_1': 'L4', 'batch_2': 'A100'}
# Scripts that the notebooks run, with the registered modules they import unchanged.
SCRIPTS = ('hubble_comparison_common_v01.py', 'hubble_comparison_runner_v01.py', 'hubble_comparison_analysis_v01.py',
           'hubble_comparison_colab_v01.py', 'hubble_comparison_tiny_model_v01.py',
           'hubble_comparison_self_check_local_v01.py', 'test_hubble_comparison_runner_v01.py',
           'test_hubble_comparison_analysis_v01.py', 'test_hubble_comparison_driver_v01.py',
           'hubble_eval_common_v02.py', 'hubble_eval_runner_v02.py', 'hubble_eval_analysis_v02.py',
           'fake_lm_eval_v02.py')
# Scripts of this version that run outside the notebooks (design sections 2.2 and 12), frozen with the bundle.
OUTSIDE = ('scripts/hubble_comparison_build_bundle_v01.py', 'scripts/hubble_comparison_fetch_refs_v02.py',
           'scripts/wiki_model_comparison_v01.py', 'scripts/test_wiki_model_comparison_v01.py')
# Registered materials that this design uses unchanged: the 1B/100B evaluation (osf.io/c9y82) and, for section 12, the
# frozen reading of the Wikipedia main grid with its modules, its freeze record and the records of its eight sessions.
REGISTERED = ('protocol/HUBBLE_STANDARD_CONTROL_EVAL_DESIGN_v04_en.md',
              'protocol/HUBBLE_STANDARD_CONTROL_EVAL_FREEZE_MANIFEST_v02.json',
              'dist/pretraining_exposure_hubble_eval_v02.zip',
              'protocol/tpami_main_wiki_freeze_record_v01.json', 'scripts/analyze_tpami_main_wiki_v01.py',
              'scripts/score_tpami_wiki_v01.py', 'scripts/run_tpami_main_wiki_v01.py', 'scripts/run_tpami_lr_pilot_v01b.py',
              'scripts/real_exposure_scoring_v01.py', 'scripts/tpami_policies_v01.py',
              'evidence/tpami_main_wiki_v01/CROSS_FAMILY_v01.json') + tuple(
    f'evidence/tpami_main_wiki_v01/sessions/{f}_{part}_verification.json'
    for f in ('chronos2', 'moirai2', 'timesfm25', 'tirex') for part in ('old', 'new'))
# Phase A, which the design refers to and the Wikipedia comparison imports (scripts/model_comparison_v03.py).
PHASE_A = ('paper/MODEL_COMPARISON_NOTE_v04.md', 'protocol/HUBBLE_COMPARISON_EVAL_DESIGN_draft_v04_zh.md',
           'scripts/model_comparison_v03.py', 'scripts/model_comparison_summaries_v03.py',
           'scripts/model_comparison_basis_v01.py', 'scripts/model_comparison_basis_v02.py',
           'evidence/model_comparison_v03/RESULT.json', 'evidence/model_comparison_v03/HUBBLE_MODELS.csv',
           'evidence/model_comparison_v03/HUBBLE_PAIRS.csv', 'evidence/model_comparison_v03/STATION_MODELS.csv',
           'evidence/model_comparison_v03/STATION_PAIRS.csv', 'evidence/model_comparison_v03_summaries/SUMMARIES.json',
           'evidence/model_comparison_basis_v01/BASIS.json', 'evidence/model_comparison_basis_v02/BASIS.json')
# Other files that the design cites for what was known before evaluation (section 2.3), frozen as references.
REFERENCES = ('scripts/hubble_table_reanalysis_v01.py', 'evidence/hubble_table_reanalysis_v01/RESULT.json',
              'paper/DECONTAMINATION_SHARE_NOTE_v06.md')

def bundle_files(project):
    files = ['scripts/' + s for s in SCRIPTS]
    files += [C.DESIGN, C.LOCK_FILE, C.PUBLIC_TABLE, C.TASK_CONFIG_RECORD, C.REGISTERED_SCORES, C.REGISTERED_RESULT]
    for sub in (C.TASK_DIR, C.MAPPING_DIR):
        files += sorted(p.relative_to(project).as_posix() for p in (project / sub).rglob('*') if p.is_file())
    bad = [f for f in files if '__pycache__' in f or f.endswith('.pyc') or Path(f).name == '.DS_Store']
    if bad:
        raise SystemExit('compiled or system files in the bundle: ' + ', '.join(bad))
    if C.sha256_file(project / C.MAPPING_DIR / 'MAPPING_MANIFEST.json') != C.MAPPING_MANIFEST_SHA256:
        raise SystemExit('the item mapping differs from the frozen one')
    for rel, pin in ((C.REGISTERED_SCORES, C.REGISTERED_SCORES_SHA256), (C.REGISTERED_RESULT, C.REGISTERED_RESULT_SHA256),
                     (C.PUBLIC_TABLE, C.PUBLIC_TABLE_SHA256)):
        if C.sha256_file(project / rel) != pin:
            raise SystemExit('a registered file differs from its pin: ' + rel)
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
BUNDLE = Path('/content') / ('hubble_comparison_bundle_' + datetime.datetime.now(datetime.timezone.utc).strftime('%%Y%%m%%dT%%H%%M%%S_%%fZ'))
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
import hubble_comparison_colab_v01 as D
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

EVALUATE = '''BATCH = %(batch)d
S = D.Session(PROJECT, DRIVE_BASE, '/content', 'evaluate', ZIP_SHA, hf_token=HF_TOKEN_FROM_SECRETS)
del HF_TOKEN_FROM_SECRETS
D.check_gates(S, REGISTRATION_URL)
D.gpu_check(S, D.C.MIN_GPU_MEMORY_MIB[BATCH])
D.build_environment(S)
D.enable_token(S)
D.gpu_runtime_check(S)
D.verify_task_config(S)
D.verify_datasets(S)
RESULT = D.evaluate(S, REGISTRATION_URL, BATCH)
if RESULT['report'] is None:
    print('Batch', BATCH, 'completed; the analysis runs once both batches are done:', S.run_id)
else:
    R = RESULT['report']
    print('code check:', R['code_check'])
    print('replication checks:', R['replication_checks'])
    print('C1:', R['c1']['meeting'], 'of', R['c1']['n'], 'holds' if R['c1']['holds'] else 'does not hold')
    for test_set, rules in R['rules'].items():
        for rule, v in rules.items():
            print(test_set, rule, v['classification'], 'declared', v['declared'], 'of', v['n'], 'opposite', v['opposite'])
    print('Evaluation and analysis completed:', S.run_id)
'''

TOKEN_NOTE = ('可选：Hugging Face 只读 token。在 huggingface.co 的 Settings → Access Tokens 新建一个 **Read** 类型的 token，'
              '再在 Colab 左侧钥匙图标（Secrets）里添加名为 `HF_TOKEN` 的 secret，打开 Notebook access。不添加也可以，'
              '下载都是匿名的，遇到限流会自动重试。token 只经环境变量传给子进程，不写进任何记录；不是 Read 类型时 notebook '
              '会停下。')

MD = {
    'self_check_head': '# 103 Hubble 模型比较评测：自检（不评测任何 Hubble 模型）\n\n'
                       '把 `%(zip_name)s` 放在 Drive 的 `Pretraining_Exposure_Audit/` 下。运行时类型选 GPU（**A100**，'
                       '至少 40 GB 显存：自检要做第二批的容量检查，登记前确认第二批放得下），点“全部运行”，授权 Drive。\n\n'
                       '自检的内容：建环境并核对版本；核对可选的 token；核对任务配置和测试集；用虚拟模型跑完八个任务的全部题目，'
                       '核对题目对应表；运行 runner、分析和驱动的模拟测试；依次下载 17 个模型，核对每个文件，在 meta 设备上加载'
                       '结构并核对层数和 head 维度（不用任何权重做计算），核对完即从本地删除；用四个随机初始化的两层小模型（四种架构的 head 维度）对每个任务的前 8 题做'
                       '格式检查；用一个 8B 校准模型在随机 token 上做一次容量检查，放不下时自检不通过。结束后自动断开，'
                       '出错时也一样。\n\n' + TOKEN_NOTE,
    'batch_1_head': '# 104 Hubble 模型比较评测：第一批（13 个 1B 模型，登记之后才运行）\n\n'
                    '先在第 0 步填写登记地址（不能为空，也不能是示例地址）。需要同一源码包的自检已经通过：notebook 会读回自检'
                    '报告，核对它的 SHA-256、GPU 核对和每个必需步骤。运行时类型选 GPU（**L4 或 A100**），点“全部运行”，'
                    '授权 Drive。\n\n'
                    '顺序：13 个模型依次跑完各自的八个任务，每个模型跑完后做环境核对（校准模型显示完整结果，留出模型只显示'
                    '通过与否）。两批都完成后，冻结的分析自动运行。可以续跑：断开后再运行一次，已完成的“模型–任务”会跳过。'
                    '同一时间只开一个评测运行。结束后自动断开，出错时也一样。\n\n' + TOKEN_NOTE,
    'batch_2_head': '# 105 Hubble 模型比较评测：第二批（4 个 8B 模型，登记之后才运行）\n\n'
                    '先在第 0 步填写登记地址（不能为空，也不能是示例地址）。需要同一源码包的自检已经通过。运行时类型选 GPU'
                    '（**A100**，至少 40 GB 显存），点“全部运行”，授权 Drive。\n\n'
                    '第一次调用模型之前，notebook 先做容量检查（8B 模型在随机 token 上前向一次，按固定框架的方式计算对数'
                    '概率）；放不下时停下，不调用任何模型。顺序：4 个模型依次跑完各自的八个任务，每个模型跑完后做环境核对。'
                    '两批都完成后，冻结的分析自动运行。可以续跑；同一时间只开一个评测运行。结束后自动断开，出错时也一样。\n\n'
                    + TOKEN_NOTE,
    'params': '## 0. 登记地址',
    'verify': '## 1. 挂载 Drive，核验源码包',
    'self_check': '## 2. 自检',
    'evaluate': '## 2. 评测',
    'release': '## 3. 释放运行时',
    'self_check_tail': '只有出现 **Self-check passed** 才算通过。报告在 Drive 上 `Pretraining_Exposure_Audit/runs/%(runs)s` '
                       '下的 `sessions` 目录里，名为 `SELF_CHECK_REPORT.json`。',
    'evaluate_tail': '出现 **Batch … completed** 表示这一批完成；两批都完成后出现 **Evaluation and analysis completed**。'
                     '结果在 Drive 上 `Pretraining_Exposure_Audit/runs/%(runs)s/evaluation/analysis/REPORT.json`，供本地核验'
                     '的分卷在 `runs/%(runs)s/export` 里。',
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
        batch = int(which.split('_')[1])
        cells = [cell('markdown', MD[f'{which}_head']), cell('markdown', MD['params']), cell('code', PARAMS % v),
                 cell('markdown', MD['verify']), cell('code', VERIFY % v), cell('markdown', MD['evaluate']),
                 cell('code', EVALUATE % dict(batch=batch)), cell('markdown', MD['release']),
                 cell('code', f"release_runtime('batch {batch} finished')\n"), cell('markdown', MD['evaluate_tail'] % v)]
    name = Path(NOTEBOOKS[which]).name
    nb = dict(nbformat=4, nbformat_minor=0, cells=cells,
              metadata=dict(accelerator='GPU', colab=dict(name=name, provenance=[], gpuType=GPU_TYPE[which]),
                            kernelspec=dict(display_name='Python 3', name='python3'),
                            language_info=dict(name='python')))
    return (json.dumps(nb, indent=1, ensure_ascii=False) + '\n').encode('utf-8')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--project', required=True)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--evidence', required=True, action='append',
                    help='directory of preparation records, relative to --project (repeatable)')
    ap.add_argument('--out', help='directory for the built files (default: the project)')
    a = ap.parse_args()
    project = Path(a.project).resolve()
    out = Path(a.out).resolve() if a.out else project
    files = bundle_files(project)
    data, checks = build_zip(project, files)
    zip_sha = hashlib.sha256(data).hexdigest()
    state = {'dist/' + ZIP_NAME: write_once(out / 'dist' / ZIP_NAME, data)}
    nb_hashes = {}
    for which, rel in NOTEBOOKS.items():
        payload = notebook(which, zip_sha)
        state[rel] = write_once(out / rel, payload)
        nb_hashes[rel] = hashlib.sha256(payload).hexdigest()
    ev = {}
    for d in a.evidence:
        ev.update({p.relative_to(project).as_posix(): C.sha256_file(p) for p in sorted((project / d).rglob('*'))
                   if p.is_file() and p.name != '.DS_Store'})
    zh = C.DESIGN.replace('_en.md', '_zh.md')
    manifest = dict(
        freeze='Hubble models compared after deletion: evaluation design ' + C.DESIGN.rsplit('_', 2)[1],
        written_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
        rule='Every file below is frozen by its SHA-256. The bundle is what the notebooks read; the notebooks carry '
             'its SHA-256. The bundle is registered as the file itself, as built, and is never rebuilt. Of the two '
             'evaluation notebooks only the registration address is filled in at run time. Registration follows a '
             'passed self-check in Colab of this bundle; no model of the design is evaluated before.',
        design=dict(path=C.DESIGN, sha256=C.sha256_file(project / C.DESIGN)),
        design_reading_copy=dict(path=zh, sha256=C.sha256_file(project / zh),
                                 note='Chinese reading copy; the English design is the registered text'),
        lock_file=dict(path=C.LOCK_FILE, sha256=C.sha256_file(project / C.LOCK_FILE)),
        bundle=dict(path='dist/' + ZIP_NAME, sha256=zip_sha, bytes=len(data), files=len(checks) + 1),
        bundle_files=checks,
        notebooks=nb_hashes,
        scripts_outside_the_notebooks={f: C.sha256_file(project / f) for f in OUTSIDE},
        registered_materials_used_unchanged={f: C.sha256_file(project / f) for f in REGISTERED},
        models={k: dict(repo=m['repo'], tag=m['tag'], commit=m['commit'], architecture=m['arch'], batch=m['batch'],
                        group=m['group'], configuration=m['config'], part=m['part'],
                        weights={f: dict(sha256=sha, bytes=b) for f, (sha, b) in m['weights'].items()},
                        other_files={f: dict(git_blob=g, bytes=b) for f, (g, b) in C.other_files(k).items()})
                for k, m in C.MODELS.items()},
        api_records={C.HF_REFS: C.sha256_file(project / C.HF_REFS)},
        datasets=C.DATASETS, lm_eval_commit=C.LM_EVAL_COMMIT, hubble_commit=C.HUBBLE_COMMIT,
        phase_a={r: C.sha256_file(project / r) for r in PHASE_A},
        references={r: C.sha256_file(project / r) for r in REFERENCES},
        preparation_records=ev)
    (out / a.manifest).parent.mkdir(parents=True, exist_ok=True)
    C.write_json_atomic(out / a.manifest, manifest)
    print(json.dumps(dict(bundle=manifest['bundle'], notebooks=nb_hashes, files=state, manifest=a.manifest), indent=1))


if __name__ == '__main__':
    main()
