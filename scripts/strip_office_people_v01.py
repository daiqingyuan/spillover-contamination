#!/usr/bin/env python3
"""Copies of Office files (.xlsx, .docx) for publication without the names Office writes into them: dc:creator and
cp:lastModifiedBy of docProps/core.xml, Company and Manager of docProps/app.xml are emptied. Every other part of the file is
copied unchanged (same names, order and compression); the content of every worksheet cell (xlsx) or paragraph (docx) is
read back from the copy and compared with the original. The originals are never changed: their SHA-256 are recorded
elsewhere in the project. A manifest lists every file with the SHA-256 of the original and of the copy and the fields
emptied (not their values).

Usage (project root): python3 scripts/strip_office_people_v01.py OUTDIR FILE [FILE ...]
OUTDIR must not exist; each copy keeps the file's path relative to the project root under OUTDIR; OUTDIR/MANIFEST.json."""
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE = ('dc:creator', 'cp:lastModifiedBy')
APP = ('Company', 'Manager')


class StripError(Exception):
    pass


def require(ok, msg):
    if not ok:
        raise StripError(msg)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _empty(xml, tags):
    found = []
    for tag in tags:
        pattern = re.compile(f'<{tag}((?:\\s[^>]*)?)>([^<]*)</{tag}>')
        m = pattern.search(xml)
        if m and m.group(2).strip():
            found.append(tag)
            xml = pattern.sub(lambda m: f'<{tag}{m.group(1)}></{tag}>', xml)
    return xml, found


def _content(path):
    """What the reader sees: every cell value (xlsx) or every paragraph and table cell text (docx)."""
    path = Path(path)
    if path.suffix == '.xlsx':
        import openpyxl
        wb = openpyxl.load_workbook(path, read_only=False)
        return {ws.title: [[c.value for c in row] for row in ws.iter_rows()] for ws in wb.worksheets}
    import docx
    d = docx.Document(str(path))
    return dict(paragraphs=[p.text for p in d.paragraphs],
                tables=[[[c.text for c in row.cells] for row in t.rows] for t in d.tables])


def strip(src, dst):
    """Writes the copy of src to dst; returns the fields emptied."""
    src, dst = Path(src), Path(dst)
    require(src.suffix in ('.xlsx', '.docx'), f'{src.name}: only .xlsx and .docx')
    emptied = []
    dst.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, 'x') as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename in ('docProps/core.xml', 'docProps/app.xml'):
                xml, found = _empty(data.decode('utf-8'), CORE if info.filename.endswith('core.xml') else APP)
                emptied += found
                data = xml.encode('utf-8')
            zout.writestr(info, data, compress_type=info.compress_type)
    require(_content(src) == _content(dst), f'{src.name}: the content of the copy differs from the original')
    with zipfile.ZipFile(dst) as z:
        rest = z.read('docProps/core.xml').decode('utf-8') if 'docProps/core.xml' in z.namelist() else ''
        rest += z.read('docProps/app.xml').decode('utf-8') if 'docProps/app.xml' in z.namelist() else ''
    for tag in CORE + APP:
        m = re.search(f'<{tag}(?:\\s[^>]*)?>([^<]*)</{tag}>', rest)
        require(not (m and m.group(1).strip()), f'{dst.name}: {tag} is not empty')
    return emptied


def run(outdir, files, root=ROOT):
    root, outdir = Path(root), Path(outdir)
    require(not outdir.exists(), f'{outdir} exists')
    outdir.mkdir(parents=True)
    rows = []
    for f in files:
        f = Path(f)
        rel = f.resolve().relative_to(root.resolve())
        dst = outdir / rel
        emptied = strip(f, dst)
        rows.append(dict(path=str(rel), sha256=sha(f), copy_sha256=sha(dst), emptied=emptied))
    (outdir / 'MANIFEST.json').write_text(json.dumps(dict(files=rows), ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    return rows


if __name__ == '__main__':
    a = sys.argv[1:]
    if len(a) >= 2:
        for r in run(a[0], a[1:]):
            print(r['path'], ', '.join(r['emptied']) or 'nothing to empty')
    else:
        print(__doc__)
