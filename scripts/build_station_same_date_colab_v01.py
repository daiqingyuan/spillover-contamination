"""Build the bundle of the same-date control in every station world (E2; one ZIP for both station domains) and one Colab
notebook per session; runs no model.

Starts from the builder of the domain sessions (scripts/build_tpami_domain_colab_v01.py, patch_domain: the reviewed pilot builder
with the replacements of the main grid and of the domain runs) and changes only what this study needs, again as exact one-time
replacements: the runner is run_station_same_date_v01.py; run, gate and export names start with station_same_date_. The bundle
holds the files of the domain bundle that the execution needs (FILES of that builder), the design of this study, its runner, the
same-date inputs of both domains exactly as their manifests list them, and, of the formal worlds of each domain, the manifest and
the files of world_01 that the loaders and the reproduction job read (metadata, evaluation arrays, C_sd). The notebook releases
the runtime after the export or after a failed cell, as the notebooks of the domain sessions do. No estimate of the running time
is written into the notebooks.
The formal build needs the frozen design and the inputs fixed at the freeze (DESIGN_SHA and INPUTS_SHA of the runner). A draft
build (build(root, draft=True), used by the tests) reads the same relative paths under another root, in the test mode of the
runner, and writes nothing.
Usage: python3 scripts/build_station_same_date_colab_v01.py
"""
from pathlib import Path
import hashlib, importlib, json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import build_tpami_domain_colab_v01 as BD
import run_station_same_date_v01 as R

B, MB, RD = BD.B, BD.MB, R.RD
ZIP_NAME = 'pretraining_exposure_station_same_date_v01.zip'
MANIFEST_NAME = 'station_same_date_bundle_manifest_v01.json'
INSTRUCTIONS = 'START_HERE_STATION_SAME_DATE_v01.txt'
FIRST = 143
FORMAL_OF_WORLD = ('world_metadata.json', 'evaluation.npz', 'C_sd/train.npz', 'C_sd/schedule.json')   # of the world of the reproduction
OWN = ['protocol/station_same_date_design_v01.json', 'scripts/run_station_same_date_v01.py']
replace_once, code, md, require = MB.replace_once, BD.code, BD.md, R.require
sha = lambda b: hashlib.sha256(b).hexdigest()


def input_files(d, root=ROOT):
    """{path: SHA-256} of what the sessions read besides code: per domain the manifest of the same-date inputs and every file it
    lists (the folder must hold exactly these files, unchanged), the manifest of the formal worlds and the files of world_01."""
    out = {}
    for dom in R.DOMAINS:
        spec = d['domains'][dom]
        idir = root / spec['inputs']
        man = json.loads((idir / 'manifest.json').read_text())
        listed = man['files']
        present = {p.relative_to(idir).as_posix() for p in idir.rglob('*') if p.is_file()} - {'manifest.json'}
        bad = sorted(set(listed) ^ present) + sorted(f for f in set(listed) & present if sha((idir / f).read_bytes()) != listed[f])
        bad += sorted(f for f in listed if f.split('/')[0] not in man['world_keys'])
        require(not bad, f"Folder {spec['inputs']} differs from its manifest: " + ', '.join(bad[:5]))
        out[f"{spec['inputs']}/manifest.json"] = sha((idir / 'manifest.json').read_bytes())
        out.update({f"{spec['inputs']}/{f}": listed[f] for f in sorted(listed)})
        wrel = spec['formal_worlds']['path']
        formal = json.loads((root / wrel / 'manifest.json').read_text())
        out[f'{wrel}/manifest.json'] = spec['formal_worlds']['manifest_sha256']
        out.update({f'{wrel}/{R.REPRO_WORLD}/{f}': formal['files'][f'{R.REPRO_WORLD}/{f}'] for f in FORMAL_OF_WORLD})
    return out


def patch(files):
    importlib.reload(B)
    BD.patch_domain([], files)
    B.ZIP_NAME = ZIP_NAME
    B.SETUP = replace_once(B.SETUP, "RUN_PREFIX = 'tpami_domain_' + SESSION + '_'\n", "RUN_PREFIX = 'station_same_date_' + SESSION + '_'\n")
    B.GATES = replace_once(B.GATES, "RUNNER = PROJECT / 'scripts/run_tpami_domain_v01.py'\n", "RUNNER = PROJECT / 'scripts/run_station_same_date_v01.py'\n")
    B.GATES = replace_once(B.GATES, "gate_dir = PROJECT / 'evidence/controlled_startup' / ('tpami_domain_chronos2_gate_' + RUN_ID)\n",
                           "gate_dir = PROJECT / 'evidence/controlled_startup' / ('station_same_date_chronos2_gate_' + RUN_ID)\n")
    B.EXPORT = replace_once(B.EXPORT, "archive = EXPORT / ('tpami_domain_' + SESSION + '_results.tar.xz')\n",
                            "archive = EXPORT / ('station_same_date_' + SESSION + '_results.tar.xz')\n")
    B.EXPORT = replace_once(B.EXPORT, "    part = EXPORT / f'tpami_domain_{SESSION}_results.tar.xz.part{len(parts):02d}'\n",
                            "    part = EXPORT / f'station_same_date_{SESSION}_results.tar.xz.part{len(parts):02d}'\n")
    B.EXPORT = replace_once(B.EXPORT, "print('TPAMI domain session completed:', SESSION, RUN_ID)\n", "print('Same-date session completed:', SESSION, RUN_ID)\n")
    for name in ('SETUP', 'GPU', 'INSTALL', 'DOWNLOAD', 'GATES', 'JOBS_STAGE', 'EXPORT'):
        require('tpami_domain' not in getattr(B, name), 'A name of the domain sessions is left in stage ' + name)


def notebook_for(session, index, base_nb, jobs):
    family, domain = R.sessions()[session]
    worlds = sorted({j['world'] for j in jobs if j['kind'] == 'train' and 'reproduces' not in j})
    nb = json.loads(base_nb)
    cells = nb['cells']
    first_code = next(i for i, c in enumerate(cells) if c['cell_type'] == 'code')
    cells[first_code] = code(f"SESSION = {session!r}\n" + BD.RELEASE + ''.join(cells[first_code]['source']))
    intro = (f'# {index} 站点域同日期对照：{BD.DOMAIN_NAMES[domain]}，{family}\n\n'
             f'本会话训练并评价 {family} 在 {len(worlds)} 个新世界（{worlds[0]}–{worlds[-1]}）上的 C_sd、Z_sd、Q_sd，并把 world_01 的 C_sd 重跑一次（复现作业），'
             f'共 {len(jobs)} 个作业（含底座评价与一次重复）。'
             'GPU 选 **A100**（40GB 或 80GB），点“全部运行”，授权 Drive。第 2 步若提示是别的型号，运行时会自动断开，重新连接后再点“全部运行”。\n\n'
             '某个作业显示 nonfinite 属于正常记录，会话会继续。其他任何失败都会停在那里：记录回存到 Drive 并读回核对后，运行时自动断开；'
             '回存没有成功时，运行时保持连接并显示提示。失败或中断后不重跑、不改种子、不删除记录。'
             '出现 **Same-date session completed** 才算完成；完成并导出后运行时自动断开。')
    cells[0]['source'] = intro.splitlines(keepends=True)
    n_runs = sum(j['kind'] != 'gate' for j in jobs)
    gate_heading = '## 5. 工程门槛：Chronos-2 两步门槛' if family == 'chronos2' else f'## 5. 工程门槛：{family} GPU 自检 + Chronos-2 两步门槛'
    for old, new in (('## 5. 工程门槛：三个新模型 GPU 自检 + Chronos-2 两步门槛', gate_heading),
                     ('## 6. 运行全部 53 个作业（每完成一个就回存 Drive）', f'## 6. 运行全部 {n_runs} 个作业（每完成一个就回存 Drive）')):
        hits = [c for c in cells if c['cell_type'] == 'markdown' and ''.join(c['source']) == old]
        require(len(hits) == 1, 'Expected exactly one heading: ' + old)
        hits[0]['source'] = [new]
    last = cells.pop()
    text = replace_once(''.join(last['source']), 'runs/tpami_lr_pilot_v01_…/export/', f'runs/station_same_date_{session}_…/export/').replace(
        'TPAMI LR pilot completed', 'Same-date session completed')
    cells += [md('## 8. 释放运行时（导出完成后自动断开，不再消耗计算单元）'), code(BD.FINAL), md(text)]
    for i, c in enumerate(cells):
        c['id'] = f'station-same-date-{session}-{i:02d}'
    name = f'{index}_colab_station_same_date_{session}_v01.ipynb'
    nb['metadata']['colab']['name'] = name
    return name, (json.dumps(nb, ensure_ascii=False, indent=1) + '\n').encode()


def build(root=ROOT, draft=False):
    """(outputs, manifest): the files to write, as (path under the project, bytes), and the bundle manifest."""
    d = R.design()
    if draft:
        require(R.P.TEST_MODE and root != ROOT, 'A draft build runs in the test mode of the runner and reads another root')
    else:
        require(root == ROOT and R.DESIGN_SHA is not None and all(R.INPUTS_SHA.values()) and d['status'].startswith('frozen'),
                'Freeze the design and fix the same-date inputs first')
    data = input_files(d, root)
    order = [f'{f}_{dom}_sd' for dom in R.DOMAINS for f in BD.FAMILY_ORDER]
    require(sorted(order) == sorted(R.sessions()), 'Sessions differ from the runner')
    jobs = {s: R.job_list(s, d, (root / d['domains'][R.sessions()[s][1]]['inputs']) if draft else None) for s in order}
    patch(BD.FILES + OWN + list(data))
    B.NOTEBOOK_NAME = 'station_same_date_template.ipynb'
    saved = B.ROOT
    B.ROOT = root
    try:
        payload, nb_bytes, manifest, _ = B.build()
    finally:
        B.ROOT = saved
    require(all(manifest['files'][p] == h for p, h in data.items()), 'An input changed during the build')
    notebooks = dict(notebook_for(s, FIRST + k, nb_bytes, jobs[s]) for k, s in enumerate(order))
    file_sha = lambda p: sha((ROOT / p).read_bytes())
    manifest.update(template_builder=dict(module='scripts/build_tpami_lr_pilot_colab_v01.py', sha256=manifest.pop('builder_sha256')),
                    main_grid_builder_sha256=file_sha('scripts/build_tpami_main_wiki_colab_v01.py'),
                    domain_builder_sha256=file_sha('scripts/build_tpami_domain_colab_v01.py'), builder_sha256=sha(Path(__file__).read_bytes()),
                    design_sha256=sha(R.DESIGN.read_bytes()), design_frozen=R.DESIGN_SHA is not None, draft=bool(draft),
                    inputs_manifest_sha256={dom: data[f"{d['domains'][dom]['inputs']}/manifest.json"] for dom in R.DOMAINS},
                    notebook=None, notebook_sha256=None, notebooks={n: sha(b) for n, b in notebooks.items()},
                    sessions={s: len(jobs[s]) for s in order}, allowed_gpus=list(R.ALLOWED_GPUS))
    lines = ['站点域同日期对照：训练（8 个会话）',
             '0. 设计冻结、OSF 补登生效之后开始。',
             f'1. 把 {ZIP_NAME} 放到 Drive 的 MyDrive/Pretraining_Exposure_Audit/。',
             '2. 打开下面的 Notebook（可以同时开），GPU 选 A100（40GB 或 80GB），运行全部，授权 Drive：']
    lines += [f'   {n}' for n in notebooks]
    lines += ['3. 跑完并导出后运行时自动断开；出错时记录回存到 Drive 后也自动断开。',
              '4. 失败或中断后不重跑、不改设置。每个会话的结果在 Drive 的 runs/station_same_date_<会话>_…/export/。', '']
    outputs = [(Path('dist') / ZIP_NAME, payload), (Path('dist') / MANIFEST_NAME, (json.dumps(manifest, indent=1) + '\n').encode()),
               (Path('dist') / INSTRUCTIONS, '\n'.join(lines).encode())]
    outputs += [(Path('notebooks') / n, b) for n, b in notebooks.items()]
    return outputs, manifest


def main(argv=None):
    outputs, manifest = build()
    for rel, data in outputs:
        if (ROOT / rel).exists() and (ROOT / rel).read_bytes() != data:
            raise RuntimeError('Refusing to overwrite a different existing file: ' + str(rel))
    for rel, data in outputs:
        (ROOT / rel).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / rel).write_bytes(data)
    print(json.dumps(dict(zip=ZIP_NAME, zip_sha256=manifest['zip_sha256'], zip_bytes=manifest['zip_bytes'], files=len(manifest['files']),
                          sessions=manifest['sessions'], notebooks=sorted(manifest['notebooks'])), indent=1))


if __name__ == '__main__':
    main()
