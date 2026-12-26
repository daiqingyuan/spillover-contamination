# Public copy (2026-12-23); the original, SHA-256 ed5411d7b9c3066067e98adec2dbec981126e554459c2f157aa82a59012dfd1f, is not part of this release.
# Instructions to the person who runs a session are worded impersonally; only such text is changed.
"""Build the amendment-A bundle (one ZIP) and one Colab notebook per amended TiRex session; runs no model.

Applies the patches of the frozen builder (scripts/build_gradpred_wiki_colab_v01.patch_common) to the reviewed pilot
template and changes three things, each an exact one-time replacement or an added file: the ZIP name, the runner
(run_gradpred_wiki_v01a.py) and the bundle contents (the amendment, its freeze record, the amended core and runner are
added; every file of the frozen bundle stays). Requires the frozen amendment and its freeze record.
Usage (project root): python3 scripts/build_gradpred_wiki_colab_v01a.py
"""
from pathlib import Path
import hashlib, json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import build_gradpred_wiki_colab_v01 as B1
import run_gradpred_wiki_v01a as RA

B, R = B1.B, B1.R
sha = lambda b: hashlib.sha256(b).hexdigest()
ZIP_NAME = 'pretraining_exposure_gradpred_wiki_v01a.zip'
MANIFEST_NAME = 'gradpred_wiki_bundle_manifest_v01a.json'
INSTRUCTIONS_NAME = 'START_HERE_GRADPRED_WIKI_v01a.txt'
NOTEBOOKS = dict(tirex_a1='30_colab_gradpred_wiki_tirex_a1_v01a.ipynb', tirex_a2='31_colab_gradpred_wiki_tirex_a2_v01a.ipynb')
FREEZE_A = 'protocol/gradpred_wiki_amendment_a_freeze_record_v01.json'
ADDED = ['protocol/gradpred_wiki_design_v01_amendment_a.json', FREEZE_A, 'scripts/gradpred_core_v01a.py', 'scripts/run_gradpred_wiki_v01a.py']
# Seconds per world on the A100, from the three jobs of the superseded session: about 2.5 s per batch gradient and 2.3 s
# per one-series gradient; about 295 batch gradients, 130 one-series gradients, nine forecast passes of 12.5 s, loading.
WORLD_SECONDS = 295 * 2.5 + 130 * 2.3 + 9 * 12.5 + 45
SETUP_SECONDS = 600


def estimate(session):
    seconds = SETUP_SECONDS + WORLD_SECONDS * len(RA.SESSIONS[session][1])
    return round(seconds / 3600 * 2) / 2


def notebook_for(session, base_nb):
    name = NOTEBOOKS[session]
    index = name.split('_')[0]
    family, worlds = RA.SESSIONS[session]
    jobs = RA.job_list(session)
    nb = json.loads(base_nb)
    cells = nb['cells']
    first_code = next(i for i, c in enumerate(cells) if c['cell_type'] == 'code')
    cells[first_code]['source'] = (f"SESSION = {session!r}\n" + ''.join(cells[first_code]['source'])).splitlines(keepends=True)
    n_runs = sum(j['kind'] != 'gate' for j in jobs)
    intro = (f'# {index} 梯度预测器检验（G0）修订 A：TiRex，{worlds[0]}..{worlds[-1]}\n\n'
             '修订 A 只改一处：TiRex 每个政策的批次梯度直接从该政策实际的批次上取，不再由单条序列的梯度拼出。不训练任何模型。'
             f'共 {len(jobs)} 个作业（1 个工程门槛，{n_runs} 个世界仿真）。预计约 {estimate(session):g} 小时（估算，可能有出入）。'
             'GPU 选 **A100**，点"全部运行"，授权 Drive。第 2 步若提示不是 A100-SXM4-40GB：运行时 → 断开连接并删除运行时，重新连接后再运行全部。\n\n'
             '任何一步失败都会停在那里并保留记录；请不要重跑、改设置或删除记录，并保存报错。'
             '只有出现 **Gradient predictor session completed** 才算完成。')
    cells[0]['source'] = intro.splitlines(keepends=True)
    for old, new in (('## 5. 工程门槛：三个新模型 GPU 自检 + Chronos-2 两步门槛', f'## 5. 工程门槛：{family} GPU 自检 + Chronos-2 两步门槛'),
                     ('## 6. 运行全部 53 个作业（每完成一个就回存 Drive）', f'## 6. 运行全部 {n_runs} 个世界仿真（每完成一个就回存 Drive）')):
        hits = [c for c in cells if c['cell_type'] == 'markdown' and ''.join(c['source']) == old]
        if len(hits) != 1:
            raise RuntimeError('Expected exactly one heading: ' + old)
        hits[0]['source'] = [new]
    last = cells[-1]
    text = B1.replace_once(''.join(last['source']), 'runs/tpami_lr_pilot_v01_…/export/', f'runs/gradpred_wiki_{session}_…/export/')
    last['source'] = B1.replace_once(text, 'TPAMI LR pilot completed', 'Gradient predictor session completed').splitlines(keepends=True)
    for i, c in enumerate(cells):
        c['id'] = f'gradpred-{session}-{i:02d}'
    nb['metadata']['colab']['name'] = name
    return name, (json.dumps(nb, ensure_ascii=False, indent=1) + '\n').encode()


def main():
    am = RA.amendment()
    freeze = ROOT / FREEZE_A
    if RA.AMENDMENT_SHA is None or not am['status'].startswith('frozen') or not freeze.is_file():
        raise RuntimeError('Freeze the amendment and write its freeze record first')
    if json.loads(freeze.read_text())['amendment_sha256'] != RA.AMENDMENT_SHA:
        raise RuntimeError('Freeze record belongs to another amendment')
    B1.patch_common()
    B.ZIP_NAME = ZIP_NAME
    B.FILES = B.FILES + ADDED
    B.GATES = B1.replace_once(B.GATES, "RUNNER = PROJECT / 'scripts/run_gradpred_wiki_v01.py'\n", "RUNNER = PROJECT / 'scripts/run_gradpred_wiki_v01a.py'\n")
    B.NOTEBOOK_NAME = 'gradpred_wiki_a_template.ipynb'
    payload, nb_bytes, manifest, _ = B.build()
    notebooks = dict(notebook_for(s, nb_bytes) for s in RA.SESSIONS)
    manifest.update(template_builder=dict(module='scripts/build_tpami_lr_pilot_colab_v01.py', sha256=manifest.pop('builder_sha256')),
                    frozen_builder=dict(module='scripts/build_gradpred_wiki_colab_v01.py', sha256=sha((ROOT / 'scripts/build_gradpred_wiki_colab_v01.py').read_bytes())),
                    builder_sha256=sha(Path(__file__).read_bytes()), design_sha256=R.DESIGN_SHA, amendment_sha256=RA.AMENDMENT_SHA,
                    notebook=None, notebook_sha256=None, notebooks={n: sha(b) for n, b in notebooks.items()}, sessions=list(RA.SESSIONS),
                    estimated_hours={s: estimate(s) for s in RA.SESSIONS})
    instructions = ('梯度预测器检验 G0，修订 A（30、31 号，只有 TiRex）\n'
                    f'1. 把 {ZIP_NAME} 放到 Drive 的 MyDrive/Pretraining_Exposure_Audit/。\n'
                    f'2. 在 Colab 打开 {NOTEBOOKS["tirex_a1"]} 和 {NOTEBOOKS["tirex_a2"]}（各约 {estimate("tirex_a1"):g} 小时，估算），'
                    'GPU 选 A100，运行全部，授权 Drive。两个会话互不依赖，可以同时跑。\n'
                    '3. 第 2 步若提示不是 A100-SXM4-40GB：断开并删除运行时，重新连接后再运行全部。\n'
                    '4. 出现 "Gradient predictor session completed" 才算完成。失败时保留报错与目录，不要重跑或改设置。\n'
                    '5. 原来的 29 号不再使用；它在 Drive 上的记录保留。\n')
    dist = ROOT / 'dist'
    outputs = [(dist / ZIP_NAME, payload), (dist / MANIFEST_NAME, (json.dumps(manifest, indent=1) + '\n').encode()),
               (dist / INSTRUCTIONS_NAME, instructions.encode())]
    outputs += [(ROOT / 'notebooks' / n, b) for n, b in notebooks.items()]
    for path, data in outputs:
        if path.exists() and path.read_bytes() != data:
            raise RuntimeError('Refusing to overwrite a different existing file: ' + str(path))
        path.write_bytes(data)
    print(json.dumps(dict(zip=ZIP_NAME, zip_sha256=manifest['zip_sha256'], zip_bytes=manifest['zip_bytes'], files=len(manifest['files']),
                          notebooks=manifest['notebooks'], estimated_hours=manifest['estimated_hours']), indent=1))


if __name__ == '__main__':
    main()
