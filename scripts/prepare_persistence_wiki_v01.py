"""Training inputs of the persistence study (protocol/persistence_wiki_design_v01.json).

Reads only the pinned world files of the Wikipedia main grid (Block 1: data/controlled/real_exposure_v01, batch 2:
data/controlled/wiki_batch2_v01), through the reader of the exposure-strength study (scripts/prepare_intensity_wiki_v01.py,
read_sources), for the policies C, Z and Z_complement. Requests nothing, reads no raw page views and no model output, runs no
model. Writes once (never overwrites):
  <out>/world_XX/B/<policy>/train.npz, schedule.json   input set B: the files of the main grid, copied byte for byte
  <out>/world_XX/P/background/train.npz, schedule.json input set P: the 1,024 background fragments of the 16 worlds, 384 steps
  <out>/world_XX/inputs.json                             what was built for the world, with the checks
  <out>/manifest.json                                    SHA-256 of every file

Usage: python3 scripts/prepare_persistence_wiki_v01.py [--out data/controlled/persistence_wiki_v01]
       python3 scripts/prepare_persistence_wiki_v01.py --rehearsal   (rehearsal inputs on a learning-rate-pilot world; not evidence)
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, json, sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import prepare_intensity_wiki_v01 as G0   # frozen reader of the main-grid world files and the byte-level window check

DESIGN = ROOT / 'protocol/persistence_wiki_design_v01.json'
DESIGN_SHA = '63b1d7a127ee7a3dc228a0076f233b0067d305509dc9cbc84b1c5f226d973885'   # frozen design (protocol/persistence_wiki_freeze_record_v01.json)
OUT = ROOT / 'data/controlled/persistence_wiki_v01'
REHEARSAL_OUT = ROOT / 'data/controlled/persistence_wiki_rehearsal_v01'
PILOT = G0.PILOT
POLICIES, WORLDS = G0.POLICIES, G0.WORLDS
FIRST_SLOT, BATCH, LENGTH = G0.FIRST_SLOT, G0.BATCH, G0.LENGTH
N_BACKGROUND, STEPS_B, STEPS_P, ROUNDS = 1024, 96, 384, 3
P_KEY = 41
require, sha, file_sha, rng, exact_hits = G0.require, G0.sha, G0.file_sha, G0.rng, G0.exact_hits


def read_design(path=DESIGN):
    raw = Path(path).read_bytes()
    d = json.loads(raw)
    require(DESIGN_SHA is None or sha(raw) == DESIGN_SHA, 'The design differs from the frozen design')
    require(d['master_seed'] == int(sha(d['master_seed_string'].encode())[:8], 16), 'Master seed does not follow its rule')
    require(np.__version__ == d['numpy_version'], f"NumPy {np.__version__} is not the version of the design ({d['numpy_version']})")
    ph = d['phases']
    require(ph['exposure']['input_set'] == 'B' and ph['exposure']['steps'] == STEPS_B and ph['background']['input_set'] == 'P'
            and ph['background']['steps'] == STEPS_P and ph['background']['evaluated_after_steps'] == [128, 256, 384],
            'Phases of the design differ from the builder')
    require(tuple(d['families']) == ('chronos2', 'timesfm25'), 'Families of the design differ from the builder')
    return d, sha(raw)


def schedule_p(master, w):
    """Three rounds; round r is rng([master, 41, w, r]).permutation(1024) cut into 128 batches of 8."""
    batches = []
    for r in range(ROUNDS):
        order = rng(master, P_KEY, w, r).permutation(N_BACKGROUND).tolist()
        for st in range(0, N_BACKGROUND, BATCH):
            batches.append(dict(round=r, fragment_ids=[int(i) for i in order[st:st + BATCH]]))
    return batches


def background_fragments(src):
    return np.concatenate([src[w]['frag']['C'][:64] for w in WORLDS])


def all_targets(src):
    return np.concatenate([src[w]['targets'][k] for w in WORLDS for k in ('pre_target', 'post_near_target', 'post_far_target')])


def check_p(where, frag, batches, targets):
    """Leak and schedule checks of input set P (design, leak_checks)."""
    require(frag.dtype == np.float32 and frag.shape == (N_BACKGROUND, LENGTH) and np.isfinite(frag).all(), where + ': fragments malformed')
    require(len({row.tobytes() for row in frag}) == N_BACKGROUND, where + ': background fragments are not distinct')
    require(len(batches) == STEPS_P and all(len(b['fragment_ids']) == BATCH and len(set(b['fragment_ids'])) == BATCH
                                            and all(0 <= i < N_BACKGROUND for i in b['fragment_ids']) for b in batches), where + ': schedule malformed')
    count = np.bincount(np.concatenate([b['fragment_ids'] for b in batches]), minlength=N_BACKGROUND)
    require((count == ROUNDS).all(), where + ': a background fragment is not presented three times')
    hits = exact_hits(frag, targets)
    require(hits == [], where + f': {len(hits)} evaluation windows in the background fragments')
    return dict(fragments=N_BACKGROUND, steps=len(batches), presentations_total=int(count.sum()), target_windows_checked=int(len(targets)))


def write_p(pdir, frag, batches, world_number, sources):
    pdir.mkdir(parents=True)
    np.savez(pdir / 'train.npz', fragments=frag)
    schedule = dict(policy='background', world=world_number, input_set='P', fragments=len(frag), steps=len(batches),
                    batches=[dict(optimizer_step=i, **b) for i, b in enumerate(batches)], rounds=ROUNDS, batch_size=BATCH,
                    fragment_kinds=['background'] * len(frag), source_worlds=list(sources))
    (pdir / 'schedule.json').write_text(json.dumps(schedule) + '\n')


def build_rehearsal(out, d, design_sha, src):
    """Rehearsal inputs, not evidence (design, rehearsal): pilot_01, control policy, input set B of pilot_01 and P with world key 16."""
    meta = json.loads((PILOT / 'world_metadata.json').read_text())
    for fn in ('train.npz', 'schedule.json'):
        require(file_sha(PILOT / 'C' / fn) == meta['policies']['C']['files'][fn]['sha256'], 'pilot_01/C/' + fn + ' differs from its pin')
    require(not out.exists(), 'Never overwrite inputs: ' + str(out))
    bdir = out / 'pilot_01' / 'B' / 'C'
    bdir.mkdir(parents=True)
    for fn in ('train.npz', 'schedule.json'):
        (bdir / fn).write_bytes((PILOT / 'C' / fn).read_bytes())
    frag, batches = background_fragments(src), schedule_p(d['master_seed'], 16)
    with np.load(PILOT / 'evaluation.npz', allow_pickle=False) as z:
        pilot_targets = np.concatenate([z[k] for k in ('pre_target', 'post_near_target', 'post_far_target')])
    rec = check_p('pilot_01/P', frag, batches, np.concatenate([all_targets(src), pilot_targets]))
    write_p(out / 'pilot_01' / 'P' / 'background', frag, batches, 0, WORLDS)
    files = {str(p.relative_to(out)): file_sha(p) for p in sorted(out.rglob('*')) if p.is_file()}
    manifest = dict(status='rehearsal_inputs_not_evidence', created_utc=datetime.now(timezone.utc).isoformat(), design_sha256=design_sha,
                    builder_sha256=file_sha(__file__), worlds={'pilot_01': dict(training_seed=int(meta['training_seed']), evaluation_sha256=meta['evaluation_sha256'])},
                    background_checks=rec, files=files)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')
    print(json.dumps(dict(status=manifest['status'], out=str(out), files=len(files)), indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out')
    ap.add_argument('--rehearsal', action='store_true', help='build the rehearsal inputs (not evidence) instead of the inputs of the study')
    a = ap.parse_args(argv)
    out = Path(a.out) if a.out else (REHEARSAL_OUT if a.rehearsal else OUT)
    d, design_sha = read_design()
    master = d['master_seed']
    src = G0.read_sources(d)
    units = set().union(*(s['units'] for s in src.values()))
    reserve = [s['reserve'] for s in src.values()]
    require(len(units) == 1024 and sum(len(r) for r in reserve) == len(set().union(*reserve)) == 1024 and not units & set().union(*reserve),
            'Reserve pages and evaluation units of the 16 worlds are not disjoint')
    if a.rehearsal:
        return build_rehearsal(out, d, design_sha, src)
    frag_p, targets = background_fragments(src), all_targets(src)
    require(not out.exists(), 'Never overwrite inputs: ' + str(out))
    out.mkdir(parents=True)
    records = {}
    for world in WORLDS:
        s = src[world]
        sets = {'B': {}}
        for pol in POLICIES:
            pdir = out / world / 'B' / pol
            pdir.mkdir(parents=True)
            for fn in ('train.npz', 'schedule.json'):
                (pdir / fn).write_bytes(s['files'][(pol, fn)][0].read_bytes())
                require(file_sha(pdir / fn) == s['files'][(pol, fn)][1], f'{world}/B/{pol}/{fn}: copy differs')
            rec = G0.check(world, 'B', pol, s['frag'][pol], s['batches'], G0.KINDS, s)
            rec['files'] = {fn: file_sha(pdir / fn) for fn in ('train.npz', 'schedule.json')}
            sets['B'][pol] = rec
        batches = schedule_p(master, s['index'])
        rec = check_p(f'{world}/P', frag_p, batches, targets)
        write_p(out / world / 'P' / 'background', frag_p, batches, s['index'] + 1, WORLDS)
        rec['files'] = {fn: file_sha(out / world / 'P' / 'background' / fn) for fn in ('train.npz', 'schedule.json')}
        sets['P'] = {'background': rec}
        info = dict(world=world, index=s['index'], source=s['source'], training_seed=s['training_seed'], evaluation_sha256=s['evaluation_sha256'],
                    background_source_worlds=list(WORLDS), input_sets=sets)
        (out / world / 'inputs.json').write_text(json.dumps(info, indent=1) + '\n')
        records[world] = dict(training_seed=s['training_seed'], evaluation_sha256=s['evaluation_sha256'], inputs_sha256=file_sha(out / world / 'inputs.json'))
    files = {str(p.relative_to(out)): file_sha(p) for p in sorted(out.rglob('*')) if p.is_file()}
    manifest = dict(status='prepared_persistence_inputs_no_model_results', created_utc=datetime.now(timezone.utc).isoformat(), design_sha256=design_sha,
                    design_frozen=DESIGN_SHA is not None, builder_sha256=file_sha(__file__), reader_sha256=file_sha(G0.__file__),
                    source_manifests={k: v['sha256'] for k, v in d['base']['input_manifests'].items()}, master_seed=master, numpy=np.__version__,
                    worlds=records, steps=dict(B=STEPS_B, P=STEPS_P), model_predictions_exist=False, files=files)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')
    print(json.dumps(dict(status=manifest['status'], out=str(out), files=len(files), design_frozen=manifest['design_frozen'],
                          manifest_sha256=file_sha(out / 'manifest.json')), indent=1))


if __name__ == '__main__':
    main()
