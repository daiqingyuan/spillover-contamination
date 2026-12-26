"""Write the E4 copies of the scripts and tests of the formal run of the language-model module from the derivation record
(protocol/llm_strength_derivation_v01.json): for every entry, the header line with the source path, then the source text after
the listed replacements, applied in order; before each replacement the old text must occur exactly `count` times. The source
must have the SHA-256 that the formal freeze record gives it. An existing derived file is left as it is when it equals the
result (for the runner: also when it carries the hash of the frozen E4 design in place of the placeholder line) and is never
overwritten otherwise.
Usage (project root): python3 scripts/derive_llm_strength_v01.py [--check]
"""
from pathlib import Path
import hashlib, json, sys

ROOT = Path(__file__).resolve().parents[1]
SPEC = 'protocol/llm_strength_derivation_v01.json'
RUNNER = 'scripts/run_llm_module_strength_v01.py'
PLACEHOLDER = "DESIGN_SHA = None      # written when the E4 design is frozen\n"
FREEZE_RECORD = 'protocol/llm_module_strength_freeze_record_v01.json'


def require(ok, msg):
    if not ok:
        raise SystemExit('STOP: ' + msg)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frozen_line(design_sha):
    return f"DESIGN_SHA = '{design_sha}'      # frozen E4 design ({FREEZE_RECORD})\n"


def derive(entry, header, root=ROOT):
    """The text of the derived file of one entry of the derivation record."""
    root = Path(root)
    fr = json.loads((root / 'protocol/llm_module_formal_freeze_record_v01.json').read_text())
    pinned = {fr['scripts'][k]: fr[k + '_sha256'] for k in fr['scripts'] if k + '_sha256' in fr}
    pinned.update(fr['files'])
    require(pinned.get(entry['source']) == entry['source_sha256'] == sha(root / entry['source']), 'The source is not the frozen formal file: ' + entry['source'])
    text = (root / entry['source']).read_text(encoding='utf-8')
    for r in entry['replacements']:
        require(text.count(r['old']) == r['count'], f"{entry['source']}: {r['old']!r} does not occur {r['count']} times")
        text = text.replace(r['old'], r['new'])
    return header.format(source=entry['source']) + text


def accepted(entry, text, current, root=ROOT):
    """The derived file on disk is the derived text, or (runner) the derived text with the hash of the frozen E4 design."""
    if current == text:
        return True
    if entry['derived'] != RUNNER or not (Path(root) / FREEZE_RECORD).is_file():
        return False
    rec = json.loads((Path(root) / FREEZE_RECORD).read_text())
    return text.count(PLACEHOLDER) == 1 and current == text.replace(PLACEHOLDER, frozen_line(rec['design']['sha256']))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    spec = json.loads((ROOT / SPEC).read_text(encoding='utf-8'))
    out = {}
    for entry in spec['files']:
        text = derive(entry, spec['header'])
        path = ROOT / entry['derived']
        if path.exists():
            require(accepted(entry, text, path.read_text(encoding='utf-8')), 'An existing derived file differs from the derivation: ' + entry['derived'])
            out[entry['derived']] = 'unchanged'
        else:
            require('--check' not in argv, 'A derived file is missing: ' + entry['derived'])
            path.write_text(text, encoding='utf-8', newline='\n')
            out[entry['derived']] = 'written'
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
