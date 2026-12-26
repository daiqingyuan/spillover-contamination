"""Inputs of the formal run of the language-model module: acquisition, similarity, worlds. Draft; frozen with the formal designs.

Nothing is acquired, embedded or built by code of this file. The three frozen pilot scripts run unchanged
(scripts/acquire_llm_module_pilot_v01.py, scripts/compute_llm_module_similarity_v01.py, scripts/prepare_llm_module_worlds_v01.py);
for the time of a call this file replaces in them the design they read, their input and output folders and, in the world
builder, the limits of the number of worlds (16 and 8 in the place of 8 and 4) and the world keys (world_01.. in the place
of pilot_01..), and puts everything back afterwards. The acquisition manifest, which the pilot worlds design pinned inside
the design, is pinned here in a record written once after the acquisition, because the formal designs are frozen before it.

  acquire <arguments of the acquisition script>   --state DIR [--seconds N] | --state DIR --finalize   [--test --raw DIR --out DIR]
  pin-acquisition                                  protocol/llm_module_formal_acquisition_pin_v01.json, written once
  similarity [--fetch] [--test --acquisition DIR --out FILE]
  worlds [--fetch] [--test --acquisition DIR --similarity FILE --out DIR]
  pin-worlds                                       protocol/llm_module_formal_worlds_pin_v01.json, written once
Outside --test the formal designs must be frozen (the SHA-256 below) and the frozen pilot scripts must be the files pinned
in the designs. No page of the formal window is requested before the formal designs are frozen and registered.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import argparse, hashlib, json, sys

ROOT = Path(__file__).resolve().parents[1]
ACQ_DESIGN = ROOT / 'protocol/llm_module_formal_acquisition_design_v01.json'
WORLDS_DESIGN = ROOT / 'protocol/llm_module_formal_worlds_design_v01.json'
ACQ_DESIGN_SHA = '0f93deb19186d224ef9b679199175a09c0407583e6de697e97a639af5315fb7f'         # frozen formal acquisition design (protocol/llm_module_formal_freeze_record_v01.json)
WORLDS_DESIGN_SHA = '253d16de0b7c44f45b35631897137d3c0065b2321bd2f57786bdc60afcf7f5a4'      # frozen formal worlds design (protocol/llm_module_formal_freeze_record_v01.json)
FORMAL = ROOT / 'data/llm_module_v01/formal'
ACQ_PIN = ROOT / 'protocol/llm_module_formal_acquisition_pin_v01.json'
WORLDS_PIN = ROOT / 'protocol/llm_module_formal_worlds_pin_v01.json'
MAX_WORLDS, MIN_WORLDS = 16, 8


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def patched(module, **values):
    saved = {k: getattr(module, k) for k in values}
    try:
        for k, v in values.items():
            setattr(module, k, v)
        yield module
    finally:
        for k, v in saved.items():
            setattr(module, k, v)


def read_design(path, pinned, test):
    raw = Path(path).read_bytes()
    require(pinned is None or hashlib.sha256(raw).hexdigest() == pinned, f'{Path(path).name} differs from the frozen design')
    require(pinned is not None or test, f'{Path(path).name} is not frozen (a run with --test is not evidence)')
    d = json.loads(raw)
    base = d['base']
    for key in [k for k in base if k + '_sha256' in base]:
        require(file_sha(ROOT / base[key]) == base[key + '_sha256'], f'{base[key]} is not the file pinned in {Path(path).name}')
    return d


def worlds_design(test):
    """The formal worlds design; outside the test mode with the acquisition manifest of the pin record, where the frozen
    scripts expect it."""
    d = read_design(WORLDS_DESIGN, WORLDS_DESIGN_SHA, test)
    if not test:
        require(d['acquisition']['design_sha256'] == ACQ_DESIGN_SHA, 'The worlds design names another acquisition design')
        pin = json.loads(ACQ_PIN.read_text())
        require(pin['acquisition_design_sha256'] == ACQ_DESIGN_SHA and pin['worlds_design_sha256'] == WORLDS_DESIGN_SHA, 'The acquisition pin belongs to other designs')
        d['acquisition'] = dict(d['acquisition'], manifest_sha256=pin['manifest_sha256'])
    return d


def acquire(argv):
    import acquire_llm_module_pilot_v01 as A
    test = '--test' in argv
    d = read_design(ACQ_DESIGN, ACQ_DESIGN_SHA, test)
    require(d['stop']['pairs'] == 64 * MAX_WORLDS and d['stop']['background_per_language'] == 96 * MAX_WORLDS, 'The stop rule of the design is not the one of 16 worlds')
    with patched(A, DESIGN=ACQ_DESIGN, DESIGN_SHA=ACQ_DESIGN_SHA, OUT=FORMAL / 'acquisition', RAW=FORMAL / 'raw'):
        A.main(argv)


def pin_acquisition():
    require(not ACQ_PIN.exists(), 'The acquisition pin exists')
    require(ACQ_DESIGN_SHA is not None and WORLDS_DESIGN_SHA is not None, 'The formal designs are not frozen')
    folder = FORMAL / 'acquisition'
    man, report = (json.loads((folder / n).read_text()) for n in ('manifest.json', 'report.json'))
    require(man['design_sha256'] == ACQ_DESIGN_SHA == file_sha(ACQ_DESIGN) and report['design_frozen'] is True and report['test'] is False
            and report['design_sha256'] == ACQ_DESIGN_SHA, 'The acquisition was not made with the frozen formal acquisition design')
    for name, entry in man['files'].items():
        require(file_sha(folder / name) == entry['sha256'], f'{name} differs from the acquisition manifest')
    pairs, background = json.loads((folder / 'pairs.json').read_text()), json.loads((folder / 'background.json').read_text())
    pin = dict(record_id='llm_module_formal_acquisition_pin_v01', created_utc=now(), acquisition_design_sha256=ACQ_DESIGN_SHA, worlds_design_sha256=WORLDS_DESIGN_SHA,
               manifest_sha256=file_sha(folder / 'manifest.json'), report_sha256=file_sha(folder / 'report.json'), accepted_pairs=len(pairs),
               background_pages={k: len(v) for k, v in background.items()}, worlds=min(MAX_WORLDS, len(pairs) // 64), script_sha256=file_sha(__file__))
    ACQ_PIN.write_text(json.dumps(pin, indent=1) + '\n')
    return pin


def similarity(argv):
    import compute_llm_module_similarity_v01 as S
    test = '--test' in argv
    d = worlds_design(test) if '--fetch' not in argv else read_design(WORLDS_DESIGN, WORLDS_DESIGN_SHA, True)
    with patched(S, DESIGN=WORLDS_DESIGN, DESIGN_SHA=WORLDS_DESIGN_SHA, ACQUISITION=FORMAL / 'acquisition', OUT=FORMAL / 'similarity_v01.json', design=lambda: d):
        S.main(argv)


def build_worlds(acquisition, similarity_file, out, tokenizers, environment, test=False):
    """build() of the frozen world builder under the formal design; then the manifest gets the formal world keys and mode."""
    import prepare_llm_module_worlds_v01 as W
    d = worlds_design(test)
    original = W.build_world

    def build_world(master, w, *rest):
        meta, texts, arrays = original(master, w, *rest)
        require(meta['world_key'] == f'pilot_{w + 1:02d}', 'Unexpected world key of the frozen builder')
        meta['world_key'] = f'world_{w + 1:02d}'
        return meta, texts, arrays

    out = Path(out)
    with patched(W, DESIGN=WORLDS_DESIGN, DESIGN_SHA=WORLDS_DESIGN_SHA, MAX_WORLDS=MAX_WORLDS, MIN_WORLDS=MIN_WORLDS, design=lambda: d, build_world=build_world):
        man = W.build(acquisition, similarity_file, out, tokenizers, environment, test=test)
    keys = [f'world_{w + 1:02d}' for w in range(man['worlds'])]
    require(man['world_keys'] == [f'pilot_{w + 1:02d}' for w in range(man['worlds'])] and man['mode'] == ('test' if test else 'pilot')
            and sorted({k.split('/')[0] for k in man['files']}) == keys, 'Unexpected manifest of the frozen builder')
    man.update(world_keys=keys, mode='test' if test else 'formal', acquisition_design_sha256=file_sha(ACQ_DESIGN),
               built_by=dict(script='scripts/llm_module_formal_inputs_v01.py', sha256=file_sha(__file__), note='the frozen world builder with the formal design, limits and world keys'))
    (out / 'manifest.json').write_text(json.dumps(man, indent=1, ensure_ascii=False) + '\n')
    return man


def worlds(argv):
    import prepare_llm_module_worlds_v01 as W
    ap = argparse.ArgumentParser()
    ap.add_argument('--acquisition', default=str(FORMAL / 'acquisition'))
    ap.add_argument('--similarity', default=str(FORMAL / 'similarity_v01.json'))
    ap.add_argument('--out', default=str(FORMAL / 'worlds'))
    ap.add_argument('--fetch', action='store_true')
    ap.add_argument('--test', action='store_true')
    a = ap.parse_args(argv)
    d = read_design(WORLDS_DESIGN, WORLDS_DESIGN_SHA, a.test or a.fetch)
    if a.fetch:
        W.fetch(d)
        print('fetched')
        return
    out = Path(a.out).resolve()
    require(not a.test or (ROOT / 'data') not in (out, *out.parents), 'A test run does not write into the project data')
    from transformers import AutoTokenizer
    tokenizers = {f: AutoTokenizer.from_pretrained(v['repo'], revision=v['revision'], local_files_only=True) for f, v in d['families'].items()}
    man = build_worlds(a.acquisition, a.similarity, out, tokenizers, W.environment_of(d), test=a.test)
    print(json.dumps(dict(worlds=man['worlds'], mode=man['mode'], strata_cut=man['similarity']['strata_cut'], quantiles=man['similarity']['target_coverage_quantiles'])))


def pin_worlds():
    require(not WORLDS_PIN.exists(), 'The worlds pin exists')
    acq = json.loads(ACQ_PIN.read_text())
    folder = FORMAL / 'worlds'
    man = json.loads((folder / 'manifest.json').read_text())
    require(man['mode'] == 'formal' and man['status'] == 'built' and man['design_frozen'] is True and man['design_sha256'] == WORLDS_DESIGN_SHA == file_sha(WORLDS_DESIGN)
            and man['acquisition']['manifest_sha256'] == acq['manifest_sha256'] and man['similarity']['file_sha256'] == file_sha(FORMAL / 'similarity_v01.json')
            and MIN_WORLDS <= man['worlds'] <= MAX_WORLDS, 'The worlds are not the formal worlds of the frozen designs and of the pinned acquisition')
    for rel, digest in man['files'].items():
        require(file_sha(folder / rel) == digest, 'A world file differs from the worlds manifest: ' + rel)
    pin = dict(record_id='llm_module_formal_worlds_pin_v01', created_utc=now(), worlds_design_sha256=WORLDS_DESIGN_SHA, acquisition_pin_sha256=file_sha(ACQ_PIN),
               acquisition_manifest_sha256=acq['manifest_sha256'], similarity_sha256=man['similarity']['file_sha256'], worlds_manifest_sha256=file_sha(folder / 'manifest.json'),
               worlds=man['worlds'], world_keys=man['world_keys'], strata_cut=man['similarity']['strata_cut'], script_sha256=file_sha(__file__))
    WORLDS_PIN.write_text(json.dumps(pin, indent=1) + '\n')
    return pin


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    commands = {'acquire': acquire, 'similarity': similarity, 'worlds': worlds}
    require(argv and argv[0] in list(commands) + ['pin-acquisition', 'pin-worlds'], 'Usage: llm_module_formal_inputs_v01.py acquire|pin-acquisition|similarity|worlds|pin-worlds ...')
    if argv[0] in commands:
        commands[argv[0]](argv[1:])
    else:
        require(len(argv) == 1, 'The pin commands take no argument')
        print(json.dumps((pin_acquisition if argv[0] == 'pin-acquisition' else pin_worlds)(), indent=1))


if __name__ == '__main__':
    main()
