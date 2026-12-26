"""Build one Colab notebook that runs several formal sessions of the station blind test in one runtime, one after the other.

Runs no model. The frozen notebook of each session (the bundle manifest of its domain lists it with its SHA-256) is carried
inside the new notebook as it is. At the start the new notebook compares the SHA-256 of the embedded notebooks with those of
the manifest and then executes the code cells of each session in order and unchanged, every session in a namespace of its
own. One code cell of a frozen notebook is not executed: the last one, which releases the runtime. The runtime is released
once, by the function of the frozen notebooks, when the last session has ended or when anything fails. So each session keeps
its run folder, its environment, its engineering gate, its job list with worlds, seeds and learning rate, its export and its
own verification; the sessions share the runtime with its GPU and the Drive mount, and nothing else.

What the new notebook adds to the frozen code:
  - a session with a gate log or SCIENCE_STARTED in one of its run folders on Drive has started before: it is skipped and
    never run again; the frozen set-up cell refuses a session with SCIENCE_STARTED as well. SCIENCE_STARTED is looked up
    again directly before the jobs that follow the gate, in case another runtime has started them in the meantime;
  - a failure stops the notebook as it stops a single session: the records are mirrored to Drive and read back, the runtime
    is released, and the sessions after the failed one are not started;
  - Drive is mounted once. drive.mount asks the page for the permission each time before it looks whether Drive is mounted,
    so the call in the set-up cell of the later sessions returns at once when Drive is there;
  - run again in a runtime that stayed connected (Drive was gone, or a mirror or the flush of Drive had failed), the notebook
    starts no session: it mounts Drive if it is gone, mirrors the records again and releases the runtime.

Usage (project root):
  python3 -I -B scripts/build_blind_families_combined_notebook_v01.py --domain ghcn --sessions flowstate_ghcn_b,t0gamma_ghcn_a,t0gamma_ghcn_b
Writes notebooks/<first>-<last>_colab_blind_families_combined_v02.ipynb (the numbers of the frozen notebooks, which must be
consecutive); an existing file with other content is not overwritten.
"""
from pathlib import Path
import argparse, ast, base64, hashlib, json, re, sys, zlib

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
COMPLETED = 'Blind families session completed'
LAST_CELL = "release_runtime('session completed and exported')"
RELEASE_END = 'def _release_after_failure(result):'
JOBS_START = "(LOCAL / 'SCIENCE_STARTED').write_text("      # the first statement of the cell that runs the jobs
NAME = re.compile(r'(\d{3})_colab_blind_families_(\w+)_v02\.ipynb')
sha = lambda b: hashlib.sha256(b).hexdigest()


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def code_cells(data):
    return [''.join(c['source']) for c in json.loads(data)['cells'] if c['cell_type'] == 'code']


def frozen(manifest, session):
    """The frozen notebook of a session: (number, name, SHA-256, bytes, title line, number of jobs)."""
    names = [n for n in manifest['notebooks'] if NAME.fullmatch(n) and NAME.fullmatch(n).group(2) == session]
    require(session in manifest['sessions'] and len(names) == 1, 'The bundle manifest lists no single notebook for the session ' + session)
    data = (ROOT / 'notebooks' / names[0]).read_bytes()
    require(sha(data) == manifest['notebooks'][names[0]], 'The notebook differs from the bundle manifest: ' + names[0])
    cells = code_cells(data)
    require(len(cells) == 8 and cells[0].startswith(f'SESSION = {session!r}\n') and cells[0].count(RELEASE_END) == 1
            and [JOBS_START in c for c in cells] == [k == 5 for k in range(8)] and cells[5].startswith(JOBS_START)
            and cells[-1].strip() == LAST_CELL and COMPLETED in cells[-2]
            and f"ZIP_NAME, ZIP_SHA = {manifest['zip_name']!r}, {manifest['zip_sha256']!r}\n" in cells[0],
            'The notebook has another structure than expected: ' + names[0])
    intro = ''.join(json.loads(data)['cells'][0]['source'])
    title, jobs = re.match(r'# \d{3} [^：]*：(.+)\n', intro), re.search(r'共 (\d+) 个作业', intro)
    require(title and jobs, 'The introduction of the notebook is not the expected one: ' + names[0])
    return int(names[0][:3]), names[0], sha(data), data, title.group(1), int(jobs.group(1))


DRIVER = r'''if globals().get('SPACES'):      # this cell has run before in this runtime: no session is started again
    drive.mount('/content/drive')      # returns at once when Drive is there
    raise RuntimeError('这个运行时里已经跑过一次：不再启动会话，只把记录再回存一次，然后释放运行时')
import base64, functools, hashlib, json, os, zlib
from pathlib import Path
RUNS = Path('/content/drive/MyDrive/Pretraining_Exposure_Audit/runs')
CELLS, SPACES, DONE, SKIPPED = {}, {}, {}, {}
ALL_ENDED, SOME_ENDED = '{} 个会话全部完成，结果都在 Drive 上', '跑完了 {} 个会话，共 {} 个'
for session, (name, digest, packed) in FROZEN.items():
    data = zlib.decompress(base64.b64decode(packed))
    if hashlib.sha256(data).hexdigest() != digest: raise RuntimeError('The embedded notebook differs from the frozen one: ' + name)
    cells = [''.join(c['source']) for c in json.loads(data)['cells'] if c['cell_type'] == 'code']
    if len(cells) != 8 or not cells[0].startswith(f'SESSION = {session!r}\n') or cells[-1].strip() != __LAST_CELL__:
        raise RuntimeError('The embedded notebook has another structure than expected: ' + name)
    CELLS[session] = cells[:-1]      # the last cell releases the runtime: here once, after the last session
def runs_with(session, *marks):
    """The run folders of the session on Drive that hold one of these files."""
    return sorted({p.relative_to(RUNS).parts[0] for m in marks for p in RUNS.glob(f'blind_families_{session}_*/{m}')}) if RUNS.exists() else []
# The release is the function of the frozen notebooks. It mirrors the records of a session that has not ended; those of an ended
# session are on Drive. It keeps the runtime connected when Drive is gone and when a mirror or the flush of Drive fails.
RELEASE = {'__name__': '__main__'}
_head = next(iter(CELLS.values()))[0]
exec(compile(_head[:_head.index(__RELEASE_END__)], 'release function of the frozen notebooks', 'exec'), RELEASE)
def release_all():
    recorded = {s: g for s, g in SPACES.items() if 'DRIVE_RUN' in g and 'mirror' in g}
    if recorded: RELEASE.update(DRIVE_RUN=RUNS, mirror=lambda: [RUNS.stat()] + [g['mirror']() for s, g in recorded.items() if s not in DONE])
    return RELEASE['release_runtime'](ALL_ENDED.format(len(CELLS)) if len(DONE) == len(CELLS) else SOME_ENDED.format(len(DONE), len(CELLS)))
def report():
    print('\n各会话的状态：', flush=True)
    for s in CELLS:
        g = SPACES.get(s, {})
        if s in DONE: text = '跑完并导出：' + DONE[s]
        elif s in SKIPPED: text = SKIPPED[s]
        elif s not in SPACES: text = '没有启动'
        elif 'LOCAL' in g and (g['LOCAL'] / 'SCIENCE_STARTED').is_file(): text = '作业已经开始，中途停下：记录保留，不重跑'
        elif 'EVIDENCE' in g and any(g['EVIDENCE'].glob('logs/gate_*.log')): text = '停在工程门：记录保留，不重跑'
        else: text = '停在准备阶段，作业没有开始'
        print(f'  {FROZEN[s][0][:3]} {s}：{text}', flush=True)
def _release_after_failure(result):
    if result.error_in_exec is not None or result.error_before_exec is not None:
        try: report()
        finally: release_all()
def set_hook():
    """Release after a failure, for all sessions; the set-up cell of a session puts its own release in this place."""
    events = get_ipython().events
    for cb in [c for c in events.callbacks['post_run_cell'] if getattr(c, '__name__', '') == '_release_after_failure']:
        events.unregister('post_run_cell', cb)
    events.register('post_run_cell', _release_after_failure)
set_hook()
from google.colab import drive
drive.mount('/content/drive')
_mount = drive.mount
@functools.wraps(_mount)      # keeps the attributes that drive.flush_and_unmount reads
def mount_once(mountpoint, *args, **kwargs):
    if not os.path.isdir(os.path.join(mountpoint, 'MyDrive')): return _mount(mountpoint, *args, **kwargs)
    print('Drive is mounted at', mountpoint, flush=True)
drive.mount = mount_once
for session, cells in CELLS.items():
    earlier = runs_with(session, 'SCIENCE_STARTED', 'evidence/logs/gate_*.log')      # the first job of a session is its engineering gate
    if earlier:
        exported = [r for r in earlier if (RUNS / r / 'export/export_index.json').is_file()]
        if exported: DONE[session] = exported[-1] + '（以前跑完的，这次跳过）'
        else: SKIPPED[session] = '作业以前开始过，没有导出：不重跑，跳过（' + '、'.join(earlier) + '）'
        print(f'\n######## {FROZEN[session][0][:3]} {session}：作业以前开始过，跳过', flush=True)
        continue
    print(f'\n######## {FROZEN[session][0][:3]} {session}：开始', flush=True)
    g = SPACES[session] = {'__name__': '__main__', 'get_ipython': get_ipython}
    for k, source in enumerate(cells, 1):
        if source.startswith(__JOBS_START__) and runs_with(session, 'SCIENCE_STARTED'):
            SKIPPED[session] = '另一个运行时已经开始了它的作业，这里不再跑'
            raise RuntimeError('Another runtime has started the jobs of this session: ' + session)
        try: exec(compile(source, f'{FROZEN[session][0]}, code cell {k}', 'exec'), g)
        finally: set_hook()
    g['mirror']()
    DONE[session] = g['RUN_ID']
report()
release_all()
'''


def md(source):
    return dict(cell_type='markdown', metadata={}, source=source.splitlines(keepends=True))


def code(source, **metadata):
    ast.parse(source)
    return dict(cell_type='code', metadata=metadata, source=source.splitlines(keepends=True), execution_count=None, outputs=[])


def packed(data):
    text = base64.b64encode(zlib.compress(data, 9)).decode()
    return '\n'.join(text[k:k + 120] for k in range(0, len(text), 120))


def build(domain, sessions):
    manifest = json.loads((ROOT / f'dist/blind_families_{domain}_bundle_manifest_v02.json').read_text())
    items = [(s, *frozen(manifest, s)) for s in sessions]
    numbers = [i[1] for i in items]
    require(len(items) > 1 and numbers == list(range(numbers[0], numbers[0] + len(items))), 'The notebooks must be consecutive, in order')
    name = f'{numbers[0]}-{numbers[-1]}_colab_blind_families_combined_v02.ipynb'
    n = len(items)
    intro = (f'# {numbers[0]}-{numbers[-1]} 合并版：{n} 个盲测正式会话，一次连接依次跑完\n\n'
             '在同一个运行时里按顺序跑完下面的会话，只占一次连接：\n\n'
             + ''.join(f'{k}. {num}：{title}，{jobs} 个作业\n' for k, (_, num, _, _, _, title, jobs) in enumerate(items, 1))
             + '\n**用法**：GPU 选 **A100**，点“全部运行”，授权 Drive。跑的时候页面保持打开。全部会话跑完、结果写到 Drive 并确认之后，运行时自动断开。\n\n'
             f'**最后出现“{n} 个会话全部完成，结果都在 Drive 上”，才算都跑完。** 中间每跑完一个会话出现一次 {COMPLETED}。某个作业显示 nonfinite 属于正常记录，会继续跑。\n\n'
             f'每个会话执行的就是 {"、".join(str(x) for x in numbers)} 号 Notebook 原来的代码，没有改动，启动时核对哈希；环境、工程门、作业、导出都各自分开。'
             '只有“释放运行时”改成全部会话结束后做一次，Drive 只挂载一次。\n\n'
             '停下或断开时：\n\n'
             '- 显卡不是 A100 时会马上停下并自动断开。只有这种情况可以直接重新连接，选好 A100 再点“全部运行”。\n'
             '- 其他任何失败都会停在那里：记录回存到 Drive 并逐个读回核对后，运行时自动断开，后面的会话不启动。不重跑、不改种子、不改设置、不删除记录，保留报错信息；'
             '先不要再点“全部运行”，核对完原因再决定。\n'
             '- 页面断开时，作业一般还在原来的运行时里继续。不要重新连接后再运行；从“代码执行程序”→“管理会话”打开原来那一行查看，不要点垃圾桶。\n'
             '- 提示“运行时保持连接”时，不要断开或删除运行时，在原来的页面再点一次“全部运行”：不会重新跑会话，只重新挂载 Drive、把记录再存一次，然后自动断开。还是不行就保留输出，核对完再处理。\n'
             '- 以后再开这个 Notebook 时，工程门已经跑过的会话会自动跳过，停在那之前（显卡检查、安装、下载）的会话会重新开始。'
             '依据是 Drive 上 `Pretraining_Exposure_Audit/runs/` 里的文件夹：那里的文件夹不要移动或改名，也不要把包放到另一个 Drive 上跑。\n'
             f'- 用了这个合并版，就不要再开单独的 {"、".join(str(x) for x in numbers)} 号 Notebook。\n')
    table = ('#@title 各会话的冻结代码（不用展开，下一格启动时会核对哈希）\nFROZEN = {   # session: (frozen notebook, its SHA-256, the file: zlib, base64)\n'
             + ''.join(f"{s!r}: ({nb!r}, {digest!r}, '''\n{packed(data)}\n'''),\n" for s, _, nb, digest, data, _, _ in items) + '}\n')
    driver = DRIVER.replace('__LAST_CELL__', repr(LAST_CELL)).replace('__RELEASE_END__', repr(RELEASE_END)).replace('__JOBS_START__', repr(JOBS_START))
    cells = [md(intro), code(table, cellView='form'), code(driver),
             md(f'结果在 Drive 的 `runs/blind_families_<会话>_…/export/`，每个会话一个文件夹，文件留在 Drive 上。')]
    for i, c in enumerate(cells):
        c['id'] = f'blind-families-combined-{numbers[0]}-{numbers[-1]}-{i:02d}'
    nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(accelerator='GPU', colab=dict(gpuType='A100', name=name, provenance=[]),
                                                          kernelspec=dict(display_name='Python 3', name='python3'), language_info=dict(name='python')), cells=cells)
    out = (json.dumps(nb, ensure_ascii=False, indent=1) + '\n').encode()
    # what was written, read back: the embedded notebooks are the frozen files, byte for byte
    space = {}
    exec(compile(code_cells(out)[0], 'embedded notebooks', 'exec'), space)
    require(list(space['FROZEN']) == list(sessions), 'The embedded sessions are not the requested ones')
    for s, _, nb_name, digest, data, _, _ in items:
        got = space['FROZEN'][s]
        require(got[:2] == (nb_name, digest) and zlib.decompress(base64.b64decode(got[2])) == data, 'An embedded notebook differs: ' + nb_name)
    return name, out, items


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--domain', required=True)
    ap.add_argument('--sessions', required=True, help='comma-separated, in the order of their notebooks')
    a = ap.parse_args(argv)
    name, out, items = build(a.domain, a.sessions.split(','))
    path = ROOT / 'notebooks' / name
    require(not path.exists() or path.read_bytes() == out, 'Refusing to overwrite a different existing file: ' + str(path))
    path.write_bytes(out)
    print(json.dumps(dict(notebook=name, sha256=sha(out), bytes=len(out), builder_sha256=sha(Path(__file__).read_bytes()),
                          sessions=[dict(session=s, notebook=nb, sha256=digest, jobs=jobs) for s, _, nb, digest, _, _, jobs in items],
                          jobs=sum(i[-1] for i in items)), indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
