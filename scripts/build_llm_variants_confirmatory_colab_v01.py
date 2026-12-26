"""Build the bundles and the Colab notebooks of the confirmatory experiment of the language-model variants study (E9;
protocol/llm_variants_confirmatory_design_v01.json); runs no model. Draft; frozen with that design.

Two stages, each with its own bundle, manifest and instructions:
  emulation   the three sessions of the calculation without training on the worlds of cell a, <family>_variants_emulation
              (notebooks 166-168). Built after the freeze of the design. The bundle holds the frozen design, the runner of
              the calculation, the runners and modules that it calls, and the eight worlds of cell a without their text
              files.
  training    the twelve training sessions (notebooks 169-180; per family: confirm_a1, confirm_a2, confirm_b, symbolic).
              Built only when the prediction record of cell a exists and the registration record states that this design
              and that prediction record were registered, with the prediction record written before the registration.
              The bundle holds the frozen design, the runner, the runners and modules that it calls, the three token-piece
              tables, the sixteen worlds of the experiment and the four GSM-Symbolic worlds without their text files, and
              for the record the prediction record and the registration record.
The GSM-Symbolic worlds hold token ids and metadata of texts under CC BY-NC-ND 4.0: the training bundle is for the sessions
only and is not distributed with the code or the data archives of the study.
The cells are those of the notebooks of the calculation without training and of the pilot (the reviewed bootstrap, the
pinned torch wheel and packages, the download of the pinned model revision, a setup cell that lets a session be started
again as a new run, the gate cell, the job cell, the export in parts that packs nothing unless all jobs ended), with the
runner of the stage in the gate cell. The runtime is released when the session ends (with_release of
scripts/build_llm_variants_precheck_colab_release_v01.py, unchanged).
Usage (project root): python3 scripts/build_llm_variants_confirmatory_colab_v01.py emulation | training
"""
from datetime import datetime
from pathlib import Path
import json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import build_llm_module_pilot_colab_v01 as P
import build_llm_variants_precheck_colab_v01 as L
import build_llm_variants_precheck_colab_release_v01 as LR
import build_llm_variants_pilot_colab_v01 as PB
import run_llm_variants_confirmatory_v01 as K
import run_llm_variants_emulation_v01 as G
import verify_llm_variants_confirmatory_session_v01 as CV
import verify_llm_variants_emulation_session_v01 as EV

B, R, X = P.B, P.R, K.X
PREFIX = P.PREFIX
DESIGN = CV.DESIGN
STAGES = ('emulation', 'training')
NOTEBOOK_START = dict(emulation=166, training=169)             # 166-168: one session per family; 169-180: four sessions per family
NAMES = dict(emulation=dict(zip='pretraining_exposure_llm_variants_emulation_v01.zip', manifest='llm_variants_emulation_bundle_manifest_v01.json',
                            instructions='START_HERE_LLM_VARIANTS_EMULATION_v01.txt'),
             training=dict(zip='pretraining_exposure_llm_variants_confirmatory_v01.zip', manifest='llm_variants_confirmatory_bundle_manifest_v01.json',
                           instructions='START_HERE_LLM_VARIANTS_CONFIRMATORY_v01.txt'))
SCRIPTS = dict(emulation=(EV.RUNNER, EV.CONFIRMATORY_RUNNER, CV.VARIANTS_PILOT_RUNNER, EV.PRECHECK_RUNNER, EV.PILOT_RUNNER, EV.EMULATION, CV.ANSWERS),
               training=(CV.RUNNER, CV.VARIANTS_PILOT_RUNNER, CV.PILOT_RUNNER, CV.ANSWERS))
REGISTRATION = 'protocol/llm_variants_confirmatory_registration_record_v01.json'
BASE_BUILDERS = ('scripts/build_llm_module_pilot_colab_v01.py', 'scripts/build_tpami_lr_pilot_colab_v01.py', 'scripts/build_llm_variants_precheck_colab_v01.py',
                 'scripts/build_llm_variants_precheck_colab_release_v01.py', 'scripts/build_intensity_wiki_colab_v01.py', 'scripts/build_llm_variants_pilot_colab_v01.py')
PART_NAMES = dict(confirm_a1='A 格（片段带解题过程）的前 4 个世界', confirm_a2='A 格（片段带解题过程）的后 4 个世界', confirm_b='B 格（片段只有答案）的 8 个世界',
                  symbolic='GSM-Symbolic 上的描述性重复（A、B 两格各 2 个世界，只跑强档学习率）')
require, replace_once = L.require, L.replace_once

require(CV.MANIFEST == ROOT / 'dist' / NAMES['training']['manifest'] and EV.MANIFEST == ROOT / 'dist' / NAMES['emulation']['manifest'], 'A verifier expects another bundle manifest')
SETUP, EXPORT = L.SETUP, L.EXPORT
MODULE_RUNNER = "RUNNER = PROJECT / 'scripts/run_llm_module_pilot_v01.py'"
GATES = dict(emulation=replace_once(P.GATES, MODULE_RUNNER, f"RUNNER = PROJECT / '{EV.RUNNER}'"), training=replace_once(P.GATES, MODULE_RUNNER, f"RUNNER = PROJECT / '{CV.RUNNER}'"))
JOBS_STAGE = dict(emulation=L.JOBS_STAGE, training=PB.JOBS_STAGE)


def read_design(require_frozen):
    raw = (ROOT / DESIGN).read_bytes()
    d = json.loads(raw)
    if require_frozen:
        require(K.DESIGN_SHA is not None and B.sha(raw) == K.DESIGN_SHA and d['status'].startswith('frozen'), 'The design is not frozen; nothing is built')
    b = d['base']
    for rel, key in ((CV.PILOT_RUNNER, 'pilot_runner'), (CV.ANSWERS, 'answers'), (CV.VARIANTS_PILOT_RUNNER, 'variants_pilot_runner'), (EV.PRECHECK_RUNNER, 'precheck_runner'), (EV.EMULATION, 'emulation')):
        require(B.sha((ROOT / rel).read_bytes()) == b[key + '_sha256'], 'A frozen file differs from the pins of the design: ' + rel)
    return raw, d


def read_registration(d_raw, d, root=ROOT):
    """(registration record, prediction record) as bytes: the training bundle is built only for a registered design with its
    prediction record, written before the registration. `root` is another folder in the tests only."""
    reg_raw, pred_raw = (Path(root) / REGISTRATION).read_bytes(), (Path(root) / d['emulation']['prediction_record']['path']).read_bytes()
    reg, pred = json.loads(reg_raw), json.loads(pred_raw)
    when = datetime.fromisoformat
    require(reg['design_sha256'] == B.sha(d_raw) == pred['design_sha256'] and reg['prediction_record']['sha256'] == B.sha(pred_raw) and pred['test_mode'] is False
            and pred['design_frozen'] is True and when(pred['created_utc']) < when(reg['registered_utc']),
            'The registration record does not carry this design and this prediction record, or the prediction record is not older than the registration')
    return reg_raw, pred_raw


def read_worlds(spec, mode, keys, d, require_frozen, worlds=None):
    """The manifest of one worlds folder, checked against the design; `worlds` (tests only) is read instead of the project folder."""
    src = Path(worlds) if worlds is not None else ROOT / spec['folder']
    man = json.loads((src / 'manifest.json').read_text())
    if require_frozen:
        require(B.sha((src / 'manifest.json').read_bytes()) == spec['manifest_sha256'] and man['mode'] == mode and man['status'] == 'built' and man['materials_frozen'] is True,
                'The worlds are not the pinned worlds of the design')
    require(man['master_seed'] == d['worlds']['master_seed'] and set(man['families']) == set(d['families']) and all(w in man['world_keys'] for w in keys), 'The worlds belong to another design')
    return src, man


def sessions(stage, d):
    return G.sessions(d) if stage == 'emulation' else K.sessions(d)


def jobs_of(stage, session, d):
    return G.job_list(session, d) if stage == 'emulation' else K.job_list(session, d)


def family_of(stage, session):
    return session[:-len(G.SUFFIX)] if stage == 'emulation' else K.parts(session)[0]


def run_prefix(stage, session):
    return EV.run_prefix(session) if stage == 'emulation' else CV.run_prefix(session)


def texts(stage, number, session, d, jobs, registration=None):
    """Chinese introduction, cell headings and closing line of the notebook of a session."""
    model, todo = P.FAMILY_NAMES[family_of(stage, session)], len(jobs) - 1
    keep = ('GPU 选 **A100（SXM4 40GB 或 80GB）**，点“全部运行”，授权 Drive。运行期间请保持这个页面开着。不保存模型权重，Drive 只需很少的空间。')
    again = '任何一步失败或中途断开，都停在那里并保留记录。中断的会话从头重新运行这个 Notebook，作为一次新的运行；每次运行的记录都留在 Drive 上，不删除。'
    if stage == 'emulation':
        work = sum(1 for j in jobs if j['kind'] == 'emu' and 'same_as' not in j)
        intro = (f'# {number} 语言模型的基准题变体（E9）：确认性实验的预测计算（不训练），{model}\n\n'
                 '这个 Notebook 是确认性实验开始训练之前的预测计算（共三个会话，每个模型一个），在 A 格的 8 个新世界上做。它不训练任何模型：每个作业在发布的权重上取梯度，'
                 '把 96 步训练配方在梯度上重放，得到一个“预测的模型”，再在 64 个评价单位上算损失；同一个位移乘 10 之后再算一次（对应强档学习率）。'
                 '三个会话核验通过后，写出 A 格的预测记录，和设计一起在 OSF 补登；补登之后才开始训练。\n\n'
                 f'它先做工程自检，然后依次运行：发布权重在 8 个世界上的评价；8 个世界 × {len(K.POLICIES)} 种策略，共 {work} 个仿真作业；'
                 f'把第一个仿真作业重跑一遍（必须逐位相同）；一个直接用 10 倍学习率做的仿真（用来和“位移乘 10”比较）。自检之外共 {todo} 个作业。\n\n'
                 f'{keep}三个会话可以同时开，也可以依次跑。\n\n{again}')
        done = f'LLM variants emulation session {session} completed'
    else:
        part = K.parts(session)[1]
        worlds, rates = len(K.worlds_of(d, part)), (1 if part == 'symbolic' else len(K.RATES))
        work = sum(1 for j in jobs if j['kind'] == 'train' and 'same_as' not in j)
        extra = ('\n\nGSM-Symbolic 的题目不随代码或数据公开，题目里带有“不要进入训练语料”的标记；在这些世界上训练出来的模型只用于这次测量，不保存、不发布。' if part == 'symbolic' else '')
        intro = (f'# {number} 语言模型的基准题变体（E9）：确认性实验，{model}，{PART_NAMES[part]}\n\n'
                 f'这个 Notebook 是确认性实验的一个训练会话（共 12 个：三个模型，每个模型四个会话）。设计和 A 格的预测记录已在 OSF 补登（{registration}），补登之后才运行。\n\n'
                 f'它先做工程自检，然后依次运行：发布权重在 {worlds} 个世界上的评测；{worlds} 个世界 × {rates} 档学习率 × {len(K.POLICIES)} 种策略，共 {work} 次训练；'
                 f'把第一个训练作业重跑一遍（必须逐位相同）。自检之外共 {todo} 个作业。每个模型评测三样：词元损失、给定参考前文时每个词元是否答对、贪心生成的答案。{extra}\n\n'
                 f'{keep}十二个会话可以同时开，也可以依次跑。\n\n{again}')
        done = f'LLM variants confirmatory session {session} completed'
    headings = ['挂载 Drive，核验源码包', '核验 A100 与驱动', '建立隔离环境', '下载并核验模型的固定版本', '工程自检',
                f'运行全部 {todo} 个作业（每完成一个就回存 Drive）', '打包结果（每份 ≤ 3.5 MB）供本地核验']
    closing = f'只有出现 **{done}** 才表示这个会话完成。结果在 Drive 的 `runs/{run_prefix(stage, session)}…/export/` 里，供本地核验。'
    return intro, headings, closing, done + ':'


def cells(stage, d, session, zip_name, zip_sha, done):
    """The seven code cells of a notebook."""
    tokens = {'__ZIP_NAME__': repr(zip_name), '__ZIP_SHA__': repr(zip_sha), '__ALLOWED_GPUS__': repr(R.ALLOWED_GPUS),
              '__UV_BOOTSTRAP_CODE__': repr(B.reviewed.UV_BOOTSTRAP_CODE), '__CREATE_TRAINING_ENV_CODE__': repr(B.reviewed.CREATE_TRAINING_ENV_CODE),
              '__TORCH_PIN__': repr(B.TORCH_PIN), '__TORCH_SHA__': repr(B.TORCH_SHA), '__PACKAGES__': repr(P.PACKAGES),
              '__RUN_PREFIX__': repr(run_prefix(stage, session)), '__MODELS__': repr(P.models_of(d, [family_of(stage, session)])), '__EXTRA_ENV__': repr({}), '__CONTINUE__': 'False',
              '__SESSIONS__': repr([session]), '__EXPORT_NAME__': f'llm_{session}_results', '__DONE__': repr(done)}
    return [B.subst(s, tokens) for s in (SETUP, B.GPU, P.INSTALL, P.DOWNLOAD, GATES[stage], JOBS_STAGE[stage], EXPORT)]


def build(stage, require_frozen=True, worlds=None, symbolic=None, files=None):
    """The bundle, the notebooks, the manifest and the instructions of a stage. The last three arguments are for the tests only
    (everything is built in memory; `files` maps a bundle path to the file read for it); main() uses none."""
    require(stage in STAGES, 'Unknown stage')
    d_raw, d = read_design(require_frozen)
    files = dict(files or {})
    source = lambda rel: Path(files[rel]) if rel in files else ROOT / rel
    paths = {p: source(p) for p in (DESIGN,) + SCRIPTS[stage]}
    folders = [(d['worlds'], 'confirmatory', G.worlds(d) if stage == 'emulation' else [w for c in d['cells'] for w in d['worlds']['cells'][c]], worlds, 'worlds')]
    registration = pred_name = None
    if stage == 'training':
        folders.append((d['symbolic'], 'symbolic', [w for c in d['cells'] for w in d['symbolic']['cells'][c]], symbolic, 'symbolic'))
        pieces = d['generation']['pieces']
        for family, spec in pieces['files'].items():
            rel = f"{pieces['folder']}/{spec['file']}"
            paths[rel] = source(rel)
            require(paths[rel].is_file() and (rel in files or B.sha(paths[rel].read_bytes()) == spec['sha256']), 'A token-piece table is missing or differs from the design: ' + family)
        pred_name = d['emulation']['prediction_record']['path']
        if require_frozen:
            reg_raw, _ = read_registration(d_raw, d)
            registration = json.loads(reg_raw)['registration_url']
        if require_frozen or REGISTRATION in files:
            paths[REGISTRATION], paths[pred_name] = source(REGISTRATION), source(pred_name)
    worlds_sha, keys_of = {}, {}
    for spec, mode, keys, given, name in folders:
        src, man = read_worlds(spec, mode, keys, d, require_frozen, given)
        wdir = spec['folder']
        paths[f'{wdir}/manifest.json'] = src / 'manifest.json'
        for w in keys:
            for part in P.WORLD_FILES:
                paths[f'{wdir}/{w}/{part}'] = src / w / part
                require(paths[f'{wdir}/{w}/{part}'].is_file() and B.sha(paths[f'{wdir}/{w}/{part}'].read_bytes()) == man['files'][f'{w}/{part}'], f'World file missing or different from the worlds manifest: {w}/{part}')
        worlds_sha[name], keys_of[name] = B.sha((src / 'manifest.json').read_bytes()), keys
    missing = [p for p, q in paths.items() if not q.is_file()]
    require(not missing, 'Missing bundle files: ' + ', '.join(missing))
    blobs = {p: q.read_bytes() for p, q in paths.items()}
    checks = {p: B.sha(b) for p, b in blobs.items()}
    contents = {PREFIX + p: b for p, b in blobs.items()}
    contents[PREFIX + 'SOURCE_CHECKSUMS.json'] = (json.dumps(checks, sort_keys=True, indent=2) + '\n').encode()
    payload = B.zip_bytes(contents)
    zip_sha, notebooks, job_counts = B.sha(payload), {}, {}
    for k, session in enumerate(sessions(stage, d)):
        jobs = jobs_of(stage, session, d)
        number = NOTEBOOK_START[stage] + k
        tail = family_of(stage, session) if stage == 'emulation' else '_'.join(K.parts(session))
        file_name = f"{number}_colab_llm_variants_{'emulation' if stage == 'emulation' else 'confirm'}_{tail.replace('confirm_', '')}_v01.ipynb"
        intro, headings, closing, done = texts(stage, number, session, d, jobs, registration)
        notebooks[file_name] = LR.with_release(P.notebook(file_name, intro, headings, cells(stage, d, session, NAMES[stage]['zip'], zip_sha, done), closing))
        job_counts[session] = len(jobs)
    manifest = dict(mode=stage, zip_name=NAMES[stage]['zip'], zip_sha256=zip_sha, zip_bytes=len(payload), files=checks, notebooks={n: B.sha(b) for n, b in notebooks.items()},
                    sessions=job_counts, builder_sha256=B.sha(Path(__file__).read_bytes()), design_sha256=B.sha(d_raw), design_frozen=K.DESIGN_SHA is not None,
                    worlds_manifest_sha256=worlds_sha['worlds'] if stage == 'emulation' else worlds_sha, worlds=keys_of['worlds'] if stage == 'emulation' else keys_of,
                    packages=P.PACKAGES, torch=B.TORCH_PIN, base_builders={m: B.sha((ROOT / m).read_bytes()) for m in BASE_BUILDERS})
    listing = '\n'.join(f'   {n}' for n in notebooks)
    if stage == 'emulation':
        instructions = ('语言模型的基准题变体（E9）：确认性实验的预测计算（三个会话，不训练）\n'
                        f"1. 把 {NAMES[stage]['zip']} 放到 Drive 的 MyDrive/Pretraining_Exposure_Audit/。\n"
                        f'2. 打开下面三个 Notebook（可以同时开，也可以依次跑），GPU 选 A100（40GB 或 80GB），运行全部，授权 Drive：\n{listing}\n'
                        '3. 运行期间保持页面开着；出现 "LLM variants emulation session … completed" 才算完成。\n'
                        '4. 失败或中断时保留报错与目录。中断的会话从头重新运行同一个 Notebook；每次运行的记录都留着。\n'
                        '5. 三个会话都完成后，取回 Drive 上 runs/…/export/ 里的文件做本地核验，然后写预测记录、做 OSF 补登。补登之前不运行训练会话。\n' + LR.INSTRUCTION)
    else:
        manifest.update(prediction_record_sha256=checks.get(pred_name), registration_record_sha256=checks.get(REGISTRATION), registration_url=registration,
                        distribution='the bundle holds token ids and metadata of GSM-Symbolic texts (CC BY-NC-ND 4.0); it serves the sessions only and is not distributed with the code or the data archives')
        instructions = ('语言模型的基准题变体（E9）：确认性实验的训练（十二个会话）\n'
                        f"1. 把 {NAMES[stage]['zip']} 放到 Drive 的 MyDrive/Pretraining_Exposure_Audit/。这个包含有 GSM-Symbolic 的数据，只用于这些会话，不公开、不转发。\n"
                        f'2. 打开下面十二个 Notebook（可以同时开，也可以依次跑），GPU 选 A100（40GB 或 80GB），运行全部，授权 Drive：\n{listing}\n'
                        '3. 运行期间保持页面开着；出现 "LLM variants confirmatory session … completed" 才算完成。\n'
                        '4. 失败或中断时保留报错与目录。中断的会话从头重新运行同一个 Notebook；每次运行的记录都留着。\n'
                        '5. 十二个会话都完成后，取回 Drive 上 runs/…/export/ 里的文件做本地核验。\n' + LR.INSTRUCTION)
    return payload, notebooks, manifest, instructions


def main(argv=None):
    stage = (argv or sys.argv[1:] or [''])[0]
    require(stage in STAGES, 'Usage: emulation | training')
    payload, notebooks, manifest, instructions = build(stage)
    dist = ROOT / 'dist'
    L.write([(dist / NAMES[stage]['zip'], payload), (dist / NAMES[stage]['manifest'], (json.dumps(manifest, indent=1) + '\n').encode()), (dist / NAMES[stage]['instructions'], instructions.encode())]
            + [(ROOT / 'notebooks' / n, b) for n, b in notebooks.items()])
    print(json.dumps(dict(mode=manifest['mode'], zip=NAMES[stage]['zip'], zip_sha256=manifest['zip_sha256'], zip_bytes=manifest['zip_bytes'], files=len(manifest['files']),
                          sessions=manifest['sessions'], notebooks=list(notebooks)), indent=1))


if __name__ == '__main__':
    main()
