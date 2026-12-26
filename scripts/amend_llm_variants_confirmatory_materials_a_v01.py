"""Amendment A of the materials of the confirmatory experiment of the language-model variants study (E9): the rule `usable`
of the GSM-Symbolic worlds gains one condition, and those worlds are built a second time.

  record   writes protocol/llm_variants_confirmatory_materials_amendment_a_v01.json, once. Before anything is written: the
           frozen materials and every file of their freeze record are unchanged; the first build and its pin are
           unchanged; the design of the experiment is not frozen; no session of the experiment exists; the second build and
           its pin do not exist. The record states what the check of the token-piece tables found on the built worlds, the
           condition that is added, and the number of usable templates under the two rules (counted with the pinned
           tokenizers and the pinned tables).
  verify   every file that the record pins is unchanged, and the second build, once it exists, is the one of its pin.
The frozen materials file, its freeze record, the first builder, the first build and its pin are not changed.
Usage (project root): HF_HOME=... python3 scripts/amend_llm_variants_confirmatory_materials_a_v01.py record | verify
"""
from datetime import datetime, timezone
from pathlib import Path
import json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import numpy as np

import freeze_llm_variants_confirmatory_materials_v01 as FM
import prepare_llm_variants_symbolic_worlds_v02 as S2

S1, A, B1, C1, TB = S2.S1, S2.A, S2.B1, S2.C1, S2.TB
RECORD = S2.AMENDMENT
MATERIALS, MATERIALS_RECORD = 'protocol/llm_variants_confirmatory_materials_v01.json', 'protocol/llm_variants_confirmatory_materials_freeze_record_v01.json'
WORLDS_PIN = 'protocol/llm_variants_confirmatory_worlds_pin_v01.json'
BUILDER = 'scripts/prepare_llm_variants_symbolic_worlds_v02.py'
NOT_YET = ('protocol/llm_variants_confirmatory_freeze_record_v01.json', 'evidence/llm_variants_v01/confirmatory/sessions', 'evidence/llm_variants_v01/confirmatory/run_copies')
sha = S2.file_sha


def require(ok, msg):
    if not ok:
        raise SystemExit('STOP: ' + msg)


def not_given_back(folder, keys, pieces):
    """{family: {world: [kind and index of every fragment that the table of the family does not give back]}}."""
    out = {}
    for f, table in pieces.items():
        out[f] = {}
        for key in keys:
            texts = json.loads((folder / key / 'texts.json').read_text())
            with np.load(folder / key / 'arrays.npz', allow_pickle=False) as z:
                arrays = {k: z[k] for k in z.files}
            bad = []
            for kind, name in TB.KINDS.items():
                flat, off = arrays[f'{f}__{kind}_ids'], arrays[f'{f}__{kind}_offsets']
                bad += [f'{kind} {i}' for i, text in enumerate(texts[name]) if A.text_of(table, flat[off[i]:off[i + 1]]) not in (text, ' ' + text)]
            out[f][key] = bad
    return out


def record(root=ROOT):
    root = Path(root)
    require(not (root / RECORD).exists(), 'The amendment record exists')
    require(FM.verify_frozen(root)['unchanged'], 'A file of the frozen materials changed')
    require(not any((root / p).exists() for p in NOT_YET + (S2.FOLDER, S2.PIN)), 'The amendment precedes the freeze of the design, every session and the second build')
    m, pin1, wpin = (json.loads((root / p).read_text()) for p in (MATERIALS, S1.PIN, WORLDS_PIN))
    s, first = m['symbolic'], root / S1.FOLDER
    require((s['folder'], s['pin']) == (S1.FOLDER, S1.PIN) and pin1['worlds_manifest_sha256'] == sha(first / 'manifest.json') and pin1['materials_sha256'] == sha(root / MATERIALS),
            'The first build is not the pinned one')
    man1 = json.loads((first / 'manifest.json').read_text())
    require(all(sha(first / rel) == h for rel, h in man1['files'].items()), 'A file of the first build differs from its manifest')
    from transformers import AutoTokenizer
    base = B1.design()
    tokenizers = {f: AutoTokenizer.from_pretrained(v['repo'], revision=v['revision'], local_files_only=True) for f, v in base['families'].items()}
    pieces, tables_sha = S2.tables()
    templates, source_sha = S1.load()
    good, left, before = S2.usable(templates, tokenizers, S2.gives_back(pieces, tokenizers))
    require(source_sha == s['source']['sha256'] and before == s['usable_templates'] and len(good) >= C1.PAIRS * len(S2.INDICES), 'Unexpected counts of usable templates')
    bad = not_given_back(first, man1['world_keys'], pieces)
    experiment = root / m['worlds']['folder']
    exp_keys = json.loads((experiment / 'manifest.json').read_text())['world_keys']
    require(wpin['worlds_manifest_sha256'] == sha(experiment / 'manifest.json') and not any(v for per in not_given_back(experiment, exp_keys, pieces).values() for v in per.values()),
            'The tables do not give every fragment of the worlds of the experiment back')
    characters = sorted({ch for t in left[S2.REASON] for x in templates[t][:2] for ch in B1.fragment(x['question'], x['solution'])[0] if ord(ch) > 127})
    rec = dict(
        record_id='llm_variants_confirmatory_materials_amendment_a_v01', created_utc=datetime.now(timezone.utc).isoformat(),
        amends=dict(materials=dict(path=MATERIALS, sha256=sha(root / MATERIALS)), materials_freeze_record=dict(path=MATERIALS_RECORD, sha256=sha(root / MATERIALS_RECORD))),
        found=('the check of the token-piece tables on the built worlds (check_worlds of scripts/build_llm_variants_token_pieces_v01.py): the tables give every fragment of the sixteen '
               'worlds of the experiment back exactly; in the four GSM-Symbolic worlds of the first build they do not give some unit fragments back, because a character of the text '
               'is split into several tokens whose pieces are not text'),
        fragments_not_given_back_in_the_first_build={f: {k: len(v) for k, v in per.items()} for f, per in bad.items()},
        kinds_of_those_fragments=sorted({x.split()[0] for per in bad.values() for v in per.values() for x in v}),
        characters_outside_ascii_in_the_templates_left_out=[f'U+{ord(ch):04X}' for ch in characters],
        consequence='the answers module reads the token classes of a target and the generated answers from the pieces; a target with such a character cannot be read',
        change=('the rule `usable` of the GSM-Symbolic worlds gains one condition: the token-piece table of every family gives the fragment of cell a of instances 0 and 1 of the template '
                'back exactly (the pieces of its token ids, joined, are the fragment, or the fragment after one space). Nothing else changes: the source file, the other conditions, the '
                'world indices, the stream of the permutation, the key offset, the background and the reserve'),
        usable_templates=dict(first_rule=before, second_rule=len(good), left_out_by_the_condition=len(left[S2.REASON]), original_ids_left_out=left[S2.REASON],
                              needed_for_the_two_worlds=C1.PAIRS * len(S2.INDICES)),
        token_pieces=dict(folder=json.loads((root / S2.PILOT_DESIGN).read_text())['generation']['pieces']['folder'], manifest_sha256=tables_sha, pinned_by=S2.PILOT_DESIGN),
        builder=dict(path=BUILDER, sha256=sha(root / BUILDER)),
        worlds=dict(folder=S2.FOLDER, pin=S2.PIN, indices=list(S2.INDICES), keys=man1['world_keys']),
        first_build=dict(builder=dict(path=s['builder'], sha256=sha(root / s['builder'])), folder=S1.FOLDER, manifest_sha256=pin1['worlds_manifest_sha256'], pin=dict(path=S1.PIN, sha256=sha(root / S1.PIN)),
                         status='kept unchanged; no model was run on it and no session reads it'),
        unchanged=dict(worlds_of_the_experiment=dict(pin=dict(path=WORLDS_PIN, sha256=sha(root / WORLDS_PIN)), manifest_sha256=wpin['worlds_manifest_sha256']),
                       note='the templates, the sixteen worlds of the experiment and every file of the freeze record of the materials'),
        state_when_written=dict(models_run_on_a_world_of_the_materials='none', design_of_the_experiment='draft, not frozen', sessions='none', registration='none'),
        script_sha256=sha(Path(__file__)))
    with open(root / RECORD, 'x', encoding='utf-8') as f:
        f.write(json.dumps(rec, indent=1, ensure_ascii=False) + '\n')
    return rec


def verify(root=ROOT):
    root = Path(root)
    rec = json.loads((root / RECORD).read_text())
    pinned = {rec['amends'][k]['path']: rec['amends'][k]['sha256'] for k in rec['amends']}
    pinned.update({rec['builder']['path']: rec['builder']['sha256'], rec['first_build']['builder']['path']: rec['first_build']['builder']['sha256'],
                   rec['first_build']['pin']['path']: rec['first_build']['pin']['sha256'], rec['unchanged']['worlds_of_the_experiment']['pin']['path']: rec['unchanged']['worlds_of_the_experiment']['pin']['sha256'],
                   rec['first_build']['folder'] + '/manifest.json': rec['first_build']['manifest_sha256']})
    changed = [p for p, h in pinned.items() if not (root / p).is_file() or sha(root / p) != h]
    second = None
    if (root / S2.PIN).is_file():
        pin = json.loads((root / S2.PIN).read_text())
        folder = root / pin['worlds_folder']
        man = json.loads((folder / 'manifest.json').read_text())
        ok = (pin['amendment_sha256'] == sha(root / RECORD) and pin['builder_sha256'] == rec['builder']['sha256'] and pin['worlds_manifest_sha256'] == sha(folder / 'manifest.json')
              and all(sha(folder / rel) == h for rel, h in man['files'].items()) and man['templates']['usable'] == rec['usable_templates']['second_rule'])
        second = dict(pin=S2.PIN, worlds_manifest_sha256=pin['worlds_manifest_sha256'], as_pinned=bool(ok))
        if not ok:
            changed.append(S2.PIN)
    return dict(files=len(pinned), changed=changed, unchanged=not changed, second_build=second)


def main(argv=None):
    cmd = (argv or sys.argv[1:] or [''])[0]
    require(cmd in ('record', 'verify'), 'Usage: record | verify')
    if cmd == 'record':
        r = record()
        print(json.dumps({k: r[k] for k in ('record_id', 'created_utc', 'fragments_not_given_back_in_the_first_build', 'kinds_of_those_fragments',
                                            'characters_outside_ascii_in_the_templates_left_out', 'usable_templates', 'builder')}, indent=1))
    else:
        print(json.dumps(verify(), indent=1))


if __name__ == '__main__':
    main()
