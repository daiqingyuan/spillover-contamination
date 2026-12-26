"""Build the OSF package that registers the sealed stage-1 file of the station blind test, before stage 2 of the analysis.

Stage 1 of scripts/blind_families_analysis_v02.py writes the declarations of set S1 and its equal-number lists
(STAGE1_DECLARATIONS.json) without opening a forecast of a control model, and seals the file (STAGE1_SEAL.json: SHA-256
and time). This script puts both files into an archive for a further addendum to osf.io/f8up7. After the registration is
read back as approved, the record protocol/blind_families_stage1_registration_record_v02.json is written by hand:
    record_id       blind_families_stage1_registration_record_v02
    registration_url  the address of the registration
    registered_utc  the registration time that the registry reports, as an ISO time ending in +00:00
    stage1_sha256   the SHA-256 of STAGE1_DECLARATIONS.json (the value in the seal)
    design_sha256   the SHA-256 of the frozen design
Stage 2 refuses to run without that record.

Checks first: the design is the frozen one of the freeze record and this script equals its entry there; the design was
registered (protocol/blind_families_registration_record_v02.json); the sealed file equals its seal and names that design;
stage 2 has not run; no record of this registration exists. Every member of the archive and every text written here
passes the internal word check of the project (release/check_registered_words_v02.py, not published). Written to
osf_addendum_blind_families_stage1_v02/: the archive, README.md, the text for the OSF form, the steps of the submission
(not uploaded) and MANIFEST.json.

Usage: python3 -I -B scripts/build_osf_addendum_blind_families_stage1_v02.py [--number N] [--between ID,ID]
       python3 -I -B scripts/build_osf_addendum_blind_families_stage1_v02.py --test STAGE1_FOLDER --out NEW_FOLDER
The form text names this addendum the twenty-sixth, after the registration of the design as the twenty-fifth. When other
addenda of the project were registered after the design, --number gives the number of this one (27 to 30) and --between
their identifiers, in order.
With --test the package is built from the stage-1 files of another folder (a replay or a test of the analysis) into a
scratch folder, to try the script; the texts then say that it is a test, and the checks on the registration of the
design and on the freeze record are left out.
"""
from pathlib import Path
import argparse, hashlib, importlib.util, io, json, sys, zipfile

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
DESIGN = 'protocol/blind_families_design_v02.json'
FREEZE_RECORD = 'protocol/blind_families_freeze_record_v02.json'
DESIGN_REGISTRATION = 'protocol/blind_families_registration_record_v02.json'
RECORD = 'protocol/blind_families_stage1_registration_record_v02.json'
ANALYSIS = 'evidence/blind_families_v02/analysis'
FOLDER = 'osf_addendum_blind_families_stage1_v02'
ZIP_NAME = 'Blind_families_stage1_addendum_v02.zip'
OSF_FOLDER = 'addendum_blind_families_stage1_v02'
SELF = 'scripts/build_osf_addendum_blind_families_stage1_v02.py'
EARLIER = ('dyg8e', 'hkcs6', 'gfn5z', 'twqfg', '2pk5x', 'fgmcu', 'suy6g', 'bm6k2', 'btqaw', '2eqj4', '9e4ng', 'y42m7', '5dcxg', 'urhs2', 'sqxjg', 'vsk3w',
           'ej7da', 'x5wv8', 'bmzn6', 'x5uw2', 'p9rxs', 'c457r', 'c9y82', 'y5pwk')
TITLE = ('Addendum to registration osf.io/f8up7: sealed declarations of stage 1 of the blind test of range margins on new forecasting model families, '
         'registered before the forecasts of the control models are opened')
ORDINALS = {25: 'twenty-fifth', 26: 'twenty-sixth', 27: 'twenty-seventh', 28: 'twenty-eighth', 29: 'twenty-ninth', 30: 'thirtieth'}
ORDINALS_ZH = {25: '二十五', 26: '二十六', 27: '二十七', 28: '二十八', 29: '二十九', 30: '三十'}
sha = lambda b: hashlib.sha256(b).hexdigest()


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def word_check():
    path = ROOT / 'release/check_registered_words_v02.py'
    require(path.is_file(), 'The internal word check is missing: release/check_registered_words_v02.py')
    spec = importlib.util.spec_from_file_location('check_registered_words_v02', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.first_hit


def clean(first_hit, text, where):
    hit = first_hit(text)
    require(hit is None, f'Word check: {hit!r} in {where}')
    require('\u2014' not in text, 'A long dash in ' + where)
    return text


def load(folder, test):
    """The sealed stage-1 file with its seal, checked; and the registration of the design (None in a test)."""
    body_bytes, seal_bytes = (folder / 'STAGE1_DECLARATIONS.json').read_bytes(), (folder / 'STAGE1_SEAL.json').read_bytes()
    body, seal = json.loads(body_bytes), json.loads(seal_bytes)
    require(seal['file'] == 'STAGE1_DECLARATIONS.json' and seal['sha256'] == sha(body_bytes) and seal['control_predictions_opened'] is False,
            'The stage-1 file differs from its seal')
    require(body['stage'] == 'stage1' and not any('_C/predictions.npz' in p for p in body['files']), 'The stage-1 file is not that of stage 1')
    require(not (folder / 'STAGE2_RESULT.json').exists() or test, 'Stage 2 has run already: the sealed file is registered before it')
    if test:
        return body, seal, body_bytes, seal_bytes, None
    design_sha = sha((ROOT / DESIGN).read_bytes())
    frozen = json.loads((ROOT / FREEZE_RECORD).read_text())
    require(frozen['design']['sha256'] == design_sha == body['design_sha256'] and frozen['files'].get(SELF) == sha(Path(__file__).read_bytes()),
            'The design, the sealed file or this script are not those of the freeze record')
    require(body.get('mode') == 'formal' and not (ROOT / RECORD).exists(), 'Not the formal stage 1, or its registration is recorded already')
    reg = json.loads((ROOT / DESIGN_REGISTRATION).read_text())
    require(reg.get('design_sha256') == design_sha, 'The record of the registration of the design names another design (design_sha256)')
    require(isinstance(reg.get('registration_url'), str) and reg['registration_url'], 'The record of the registration of the design has no registration_url')
    return body, seal, body_bytes, seal_bytes, reg


def numbers(body, seal):
    rows = [r for r in body['rows'] if r['judged']]
    sessions = body.get('sessions') or {}
    return dict(comparisons=len(body['rows']), judged=len(rows), plain=sum(r['plain_declares'] for r in rows), margin=sum(r['margin_declares'] for r in rows),
                lists={k: v['number'] for k, v in body['equal_number'].items()}, families=list(body['families']),
                verified=len(sessions.get('verified', [])), left_out=len(sessions.get('left_out', {})), files=len(body['files']), sealed_utc=seal['sealed_utc'])


def summary(body, seal, test):
    n = numbers(body, seal)
    head = 'TEST OF THE PACKAGING SCRIPT on the records of the calibration families; not a registration text. ' if test else ''
    return [
        (head + 'The blind test of range margins on new forecasting model families is registered as an earlier addendum of this project. Its analysis runs in two '
         'stages. Stage 1 reads the world files, the job records and the forecasts of the models trained under the exposure policies; it opens no forecast of a control '
         'model. For every pair of new families, every design and each of the two station domains it computes the gap after deletion in each world, its mean, its 95% t '
         'interval over worlds, the tolerance, and the declarations of the plain interval and of the range margin (set S1), and it forms the equal-number lists: where '
         'the margins declare D comparisons, the D comparisons with the largest tolerances. This addendum registers that file as it was sealed, before stage 2 opens the '
         'forecasts of the control models and scores the declarations.'),
        (f'The sealed file. STAGE1_DECLARATIONS.json, SHA-256 {seal["sha256"]}, sealed on {n["sealed_utc"]} UTC, written under the design with SHA-256 '
         f'{body["design_sha256"]} by the analysis script with SHA-256 {body["script_sha256"]}. Families: {", ".join(n["families"])}. It holds {n["comparisons"]} comparisons of set S1, '
         f'{n["judged"]} of them judged (pairs with at least 8 common worlds in the domain). The plain interval declares {n["plain"]} and the range margin {n["margin"]}. '
         f'The equal-number lists hold {n["lists"]["pooled"]} comparisons for the two domains together, {n["lists"]["ghcn"]} for GHCN and {n["lists"]["usgs"]} for USGS. '
         f'Sessions that passed the verification: {n["verified"]}; sessions left out by a dated record: {n["left_out"]}. The file lists the {n["files"]} files that stage 1 read, '
         'each with its SHA-256; none is a forecast of a control model. The forecasts of the control models were exported by the same sessions and exist on disk; stage '
         '1 does not read them, and stage 2 has not been run. Stage 2 requires this registration: it refuses to run without the record of it, and it requires the '
         'sealed file unchanged. The archive holds the sealed file, its seal and the script that built the archive.'),
    ]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--test', type=Path, help='a folder with the stage-1 files of a replay or a test')
    ap.add_argument('--out', type=Path, help='with --test: a new folder for the package')
    ap.add_argument('--number', type=int, default=26, choices=sorted(n for n in ORDINALS if n > 25), help='the number of this addendum')
    ap.add_argument('--between', default='', help='identifiers of addenda registered after the design and before this one, comma-separated, in order')
    a = ap.parse_args(argv)
    require((a.test is None) == (a.out is None), '--out goes with --test')
    between = [x.strip() for x in a.between.split(',') if x.strip()]
    require(a.number == 26 + len(between) and all(x.isalnum() and len(x) == 5 for x in between), '--number is 26 plus the number of identifiers in --between')
    test = a.test is not None
    folder = a.out if test else ROOT / FOLDER
    require(not folder.exists(), 'The package folder exists already: ' + folder.name)
    first_hit = word_check()
    body, seal, body_bytes, seal_bytes, reg = load(a.test if test else ROOT / ANALYSIS, test)
    members = {'STAGE1_DECLARATIONS.json': body_bytes, 'STAGE1_SEAL.json': seal_bytes, SELF: Path(__file__).read_bytes()}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name, data in members.items():
            clean(first_hit, data.decode('utf-8'), name)
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type, info.external_attr = zipfile.ZIP_DEFLATED, 0o644 << 16
            z.writestr(info, data)
    payload = buf.getvalue()
    paragraphs = [clean(first_hit, p, 'the summary') for p in summary(body, seal, test)]
    design_addendum = reg['registration_url'] if reg else '(the registration of the design)'
    urls = ['https://osf.io/' + x for x in EARLIER]
    later = ''.join(f', as the {ORDINALS[26 + i]}, https://osf.io/{x}' for i, x in enumerate(between))
    readme = '\n'.join([
        '# Addendum to registration osf.io/f8up7: sealed stage-1 declarations of the station blind test', '',
        ('TEST OF THE PACKAGING SCRIPT; not a registration.' if test else f'The design of the blind test is registered at {design_addendum}.'), '',
        '| File | SHA-256 |', '|---|---|'] + [f'| `{name}` | `{sha(data)}` |' for name, data in members.items()] + [
        '', 'STAGE1_DECLARATIONS.json was written by stage 1 of the analysis, which opens no forecast of a control model. STAGE1_SEAL.json holds its SHA-256 and the time of the seal.',
        'Stage 2 of the analysis requires the sealed file unchanged and the record of this registration.', ''])
    form = '\n'.join(['# Text for the OSF form (copy and paste)', '', '## Registration title', TITLE, '', '## Registration description',
                      (f'{ORDINALS[a.number].capitalize()} addendum to registration https://osf.io/f8up7 of this project. Earlier addenda, in this order: {", ".join(urls)} and, as the twenty-fifth, '
                       f'{design_addendum}, which registers the design of the blind test{later}. This addendum registers the sealed declarations of stage 1 of its analysis, before the '
                       f'forecasts of the control models are opened. See README.md in the folder {OSF_FOLDER}.'), '',
                      '## Open-Ended Registration: Summary', '\n\n'.join(paragraphs), '', '## Metadata',
                      '- Subjects: Physical Sciences and Mathematics > Computer Sciences > Artificial Intelligence and Robotics; Physical Sciences and Mathematics > Statistics and Probability',
                      '- License: CC-By Attribution 4.0 International',
                      '- Tags: time series foundation models; pretraining exposure; data contamination; spillover; model comparison; preregistration',
                      ('- Data access statement: Authors have observed the data, but have not performed the proposed analyses (the forecasts of the exposed models have been '
                       'read by stage 1; no forecast of a control model has been opened and no declaration has been scored)'),
                      '- Registration type: Open-Ended Registration; embargo until 2028-11-30, as the earlier addenda', ''])
    texts = {'README.md': clean(first_hit, readme, 'README.md'), 'OSF_ADDENDUM_TEXT_en.md': clean(first_hit, form, 'the form text')}
    steps = '\n'.join([
        f'# 第{ORDINALS_ZH[a.number]}次 OSF 补登操作步骤：盲测第一阶段封存文件（内部说明，不上传）', '',
        '这次补登的是分析第一阶段封存的宣布文件。第一阶段没有打开任何对照模型的预测。**这次补登生效并从 OSF 读回核对、写好登记记录之前，不运行第二阶段。**', '',
        f'要上传的是本文件夹里的两个文件：`{ZIP_NAME}`（SHA-256 {sha(payload)[:12]}…）和 `README.md`（完整值见 `MANIFEST.json`）。表格里要填的英文都在 `OSF_ADDENDUM_TEXT_en.md`。', '',
        f'0. 提交前在项目 https://osf.io/b8yr7 的 Registrations 里数一下：原登记 f8up7 之后应有{ORDINALS_ZH[a.number - 1]}次补登，这次是第{ORDINALS_ZH[a.number]}次。数目不对就先不提交：先把本文件夹改名，再用 --number 和 --between 重新生成。',
        f'1. Files → OSF Storage，新建文件夹 `{OSF_FOLDER}`，进到里面上传 zip 和 README.md。以前上传的文件和文件夹都不要动。',
        '2. 上传后点开两个文件，核对 OSF 显示的 SHA-256 与 `MANIFEST.json` 里的一致。',
        '3. Registrations → Add a Registration，勾选“提交的是研究计划”的声明，类型选 Open-Ended Registration，Create draft。',
        f'4. 标题、描述、License、Subjects、Tags 按英文文件填；Summary 粘贴英文文件里 Summary 下面的全部文字（共 {len(paragraphs)} 段）；数据获取声明和前几次相同。',
        '5. 到 Review 页，点 Register，选 Enter registration into embargo，结束日期 2028-11-30。提交后点确认邮件里的批准链接。',
        f'6. 生效后从 OSF 读回核对，再写登记记录（{RECORD}），字段为 record_id、registration_url、registered_utc（登记平台给出的时间，以 +00:00 结尾）、stage1_sha256、design_sha256；登记记录写好之后才运行第二阶段。', ''])
    manifest = dict(addendum=('test of the packaging script' if test else f'{ORDINALS[a.number]} addendum to osf.io/f8up7: sealed stage-1 declarations of the station blind test'),
                    this_addendum=a.number, addenda_between=between,
                    osf_folder=OSF_FOLDER, zip=dict(name=ZIP_NAME, sha256=sha(payload), bytes=len(payload), members=len(members)),
                    stage1_sha256=seal['sha256'], sealed_utc=seal['sealed_utc'], design_sha256=body['design_sha256'], numbers=numbers(body, seal),
                    texts_sha256={n: sha(t.encode()) for n, t in texts.items()}, files={name: sha(data) for name, data in members.items()})
    folder.mkdir(parents=True)
    (folder / ZIP_NAME).write_bytes(payload)
    for name, text in texts.items():
        (folder / name).write_text(text, encoding='utf-8', newline='\n')
    (folder / 'OSF_ADDENDUM_STEPS_zh.md').write_text(steps, encoding='utf-8', newline='\n')
    (folder / 'MANIFEST.json').write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps(dict(folder=folder.name, zip=manifest['zip'], stage1_sha256=seal['sha256'], numbers=manifest['numbers']), indent=1))


if __name__ == '__main__':
    main()
