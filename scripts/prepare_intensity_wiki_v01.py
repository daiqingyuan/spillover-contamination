"""Training inputs of the exposure-intensity and dilution study (protocol/intensity_wiki_design_v01.json).

Reads only the pinned world files of the Wikipedia main grid (Block 1: data/controlled/real_exposure_v01, batch 2:
data/controlled/wiki_batch2_v01) for the policies C, Z and Z_complement. Requests nothing, reads no raw page views and no
model output, runs no model. Writes once (never overwrites):
  <out>/world_XX/<input set>/<policy>/train.npz, schedule.json   input sets B, A1, A9, D, D1 (design, input_sets)
  <out>/world_XX/inputs.json                                      what was built for the world, with the checks
  <out>/manifest.json                                             SHA-256 of every file

Usage: python3 scripts/prepare_intensity_wiki_v01.py [--out data/controlled/intensity_wiki_v01]
       python3 scripts/prepare_intensity_wiki_v01.py --rehearsal   (rehearsal inputs on a learning-rate-pilot world; not evidence)
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / 'protocol/intensity_wiki_design_v01.json'
DESIGN_SHA = '254d0563b1e9162e20338e25b237d830b0d722f6c0705220bafd0399658f94df'  # frozen design (protocol/intensity_wiki_freeze_record_v01.json)
OUT = ROOT / 'data/controlled/intensity_wiki_v01'
REHEARSAL_OUT = ROOT / 'data/controlled/intensity_wiki_rehearsal_v01'
PILOT = ROOT / 'data/controlled/tpami_lr_pilot_v01/pilot_01'   # world of the learning-rate pilot: reserve pages only
POLICIES = ('C', 'Z', 'Z_complement')
WORLDS = tuple(f'world_{i:02d}' for i in range(1, 17))
SETS = {'B': POLICIES, 'A1': ('Z', 'Z_complement'), 'A9': POLICIES, 'D': POLICIES, 'D1': ('Z', 'Z_complement')}
TRUE_PRESENTATIONS = {'B': 3, 'A1': 1, 'A9': 9, 'D': 3, 'D1': 1}
STEPS = {'B': 96, 'A1': 96, 'A9': 144, 'D': 384, 'D1': 384}
N_BASE, N_SLOTS, FIRST_SLOT, BATCH, LENGTH = 256, 64, 192, 8, 144
N_SOURCES = 12
KINDS = ['background'] * 64 + ['early_history'] * 64 + ['internal_pre_context'] * 64 + ['probe_slot'] * 64


def require(ok, msg):
    if not ok:
        raise SystemExit('STOP: ' + msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    return sha(Path(path).read_bytes())


def rng(*key):
    return np.random.default_rng(np.random.SeedSequence(list(key)))


def read_design(path=DESIGN):
    raw = Path(path).read_bytes()
    d = json.loads(raw)
    require(DESIGN_SHA is None or sha(raw) == DESIGN_SHA, 'The design differs from the frozen design')
    require(d['master_seed'] == int(sha(d['master_seed_string'].encode())[:8], 16), 'Master seed does not follow its rule')
    require(np.__version__ == d['numpy_version'], f"NumPy {np.__version__} is not the version of the design ({d['numpy_version']})")
    require(set(d['conditions']) == {'B', 'A1', 'A9', 'D', 'D1', 'LP', 'LM'}, 'Conditions of the design differ from the builder')
    for name, c in d['conditions'].items():
        s = c['input_set']
        require(c['steps'] == STEPS[s] and c['true_window_presentations'] == TRUE_PRESENTATIONS[s], f'Condition {name} differs from the builder')
    return d, sha(raw)


def exact_hits(fragments, targets):
    """All (fragment, start, unit) where a 16-day window of a fragment equals a target row byte for byte (as the Block-1 builder)."""
    index = {}
    for i, y in enumerate(targets):
        index.setdefault(np.asarray(y, dtype=np.float32).tobytes(), []).append(i)
    hits = []
    for f, seg in enumerate(fragments):
        for start in range(seg.shape[0] - 15):
            for i in index.get(seg[start:start + 16].tobytes(), []):
                hits.append((f, start, i))
    return hits


def read_sources(d, roots=None):
    """The pinned files of the main grid for the 16 worlds: fragments and batches of C, Z, Z_complement, masks, targets, titles."""
    pins = d['base']['input_manifests']
    roots = roots or {'block1': ROOT / Path(pins['block1']['path']).parent, 'batch2': ROOT / Path(pins['batch2']['path']).parent}
    manifests = {}
    for name, root in roots.items():
        raw = (root / 'manifest.json').read_bytes()
        require(sha(raw) == pins[name]['sha256'], f'The manifest of {name} differs from its pin')
        manifests[name] = json.loads(raw)
    src = {}
    for index, world in enumerate(WORLDS):
        name = 'block1' if index < 8 else 'batch2'
        wd, listed = roots[name] / world, manifests[name]['files']
        meta = json.loads((wd / 'world_metadata.json').read_text())
        require(meta['world_key'] == world and len(meta['units']) == 64 and len(meta['reserve_pages']) == 64, f'{world}: metadata malformed')
        require(file_sha(wd / 'evaluation.npz') == meta['evaluation_sha256'] and file_sha(wd / 'assignments.npz') == meta['assignments_sha256'],
                f'{world}: evaluation or assignments differ from the metadata')
        frag, files, batches = {}, {}, None
        for pol in POLICIES:
            for fn in ('train.npz', 'schedule.json'):
                digest = file_sha(wd / pol / fn)
                require(digest == meta['policies'][pol]['files'][fn]['sha256'] == listed[f'{world}/{pol}/{fn}'], f'{world}/{pol}/{fn} differs from its pins')
                files[(pol, fn)] = (wd / pol / fn, digest)
            with np.load(wd / pol / 'train.npz', allow_pickle=False) as z:
                frag[pol] = z['fragments']
            sched = json.loads((wd / pol / 'schedule.json').read_text())
            b = [dict(round=int(x['round']), fragment_ids=[int(i) for i in x['fragment_ids']]) for x in sched['batches']]
            require(frag[pol].shape == (N_BASE, LENGTH) and frag[pol].dtype == np.float32 and np.isfinite(frag[pol]).all(), f'{world}/{pol}: fragments malformed')
            require(sched['fragment_kinds'] == KINDS and len(b) == 96 and [x['round'] for x in b] == [r for r in range(3) for _ in range(32)],
                    f'{world}/{pol}: schedule malformed')
            require(batches is None or b == batches, f'{world}: the policies do not share one schedule')
            batches = b
        with np.load(wd / 'assignments.npz', allow_pickle=False) as z:
            masks = {pol: z[pol].astype(bool) for pol in POLICIES}
        with np.load(wd / 'evaluation.npz', allow_pickle=False) as z:
            targets = {k: z[k] for k in ('pre_target', 'post_near_target', 'post_far_target')}
        require(not masks['C'].any() and masks['Z'].sum() == 32 and (masks['Z'] ^ masks['Z_complement']).all(), f'{world}: assignments malformed')
        for pol in ('Z', 'Z_complement'):
            require((frag[pol][:FIRST_SLOT] == frag['C'][:FIRST_SLOT]).all() and (frag[pol][FIRST_SLOT:][~masks[pol]] == frag['C'][FIRST_SLOT:][~masks[pol]]).all(),
                    f'{world}/{pol}: fragments outside the exposed probe slots differ from C')
        src[world] = dict(index=index, source=name, frag=frag, files=files, batches=batches, masks=masks, targets=targets,
                          training_seed=int(meta['training_seed']), evaluation_sha256=meta['evaluation_sha256'],
                          units={(u['language'], u['title']) for u in meta['units']}, reserve={(p['language'], p['title']) for p in meta['reserve_pages']})
    return src


def schedule_a9(master, w):
    batches = []
    for r in range(3):
        others = rng(master, 31, w, r).permutation(FIRST_SLOT).tolist()
        for j in range(3):
            ids = others[64 * j:64 * j + 64] + list(range(FIRST_SLOT, N_BASE))
            order = [ids[int(k)] for k in rng(master, 32, w, r, j).permutation(128)]
            for st in range(0, 128, BATCH):
                batches.append(dict(round=r, sub_round=j, fragment_ids=order[st:st + BATCH]))
    return batches


def schedule_d(master, w):
    batches = []
    for r in range(3):
        order = rng(master, 33, w, r).permutation(N_BASE + 64 * N_SOURCES).tolist()
        for st in range(0, len(order), BATCH):
            batches.append(dict(round=r, fragment_ids=[int(i) for i in order[st:st + BATCH]]))
    return batches


def once(batches, exposed, placebo_first):
    """The schedule with the true window of every exposed unit kept in round 1 only; in rounds 0 and 2 its probe slot holds the placebo."""
    swap = {FIRST_SLOT + int(i): placebo_first + int(i) for i in exposed}
    return [dict(b, fragment_ids=[swap.get(i, i) if b['round'] != 1 else i for i in b['fragment_ids']]) for b in batches]


def build_world(world, src, master):
    """{(input set, policy): (fragments, batches, kinds)} for one world."""
    s = src[world]
    w = s['index']
    placebo = s['frag']['C'][FIRST_SLOT:]
    sources = [WORLDS[(w + k) % 16] for k in range(1, N_SOURCES + 1)]
    extra = np.concatenate([src[x]['frag']['C'][:64] for x in sources])
    a9, dil = schedule_a9(master, w), schedule_d(master, w)
    out = {}
    for pol in POLICIES:
        base, exposed = s['frag'][pol], np.flatnonzero(s['masks'][pol])
        out[('A9', pol)] = (base, a9, KINDS)
        out[('D', pol)] = (np.concatenate([base, extra]), dil, KINDS + ['extra_background'] * len(extra))
        if pol != 'C':
            out[('A1', pol)] = (np.concatenate([base, placebo]), once(s['batches'], exposed, N_BASE), KINDS + ['probe_slot_placebo'] * N_SLOTS)
            out[('D1', pol)] = (np.concatenate([base, extra, placebo]), once(dil, exposed, N_BASE + len(extra)),
                                KINDS + ['extra_background'] * len(extra) + ['probe_slot_placebo'] * N_SLOTS)
    return out, sources


def check(world, name, pol, frag, batches, kinds, s):
    """Leak and schedule checks of one input set and policy (design, leak_checks); returns the presentation counts."""
    where = f'{world}/{name}/{pol}'
    n, exposed = len(frag), np.flatnonzero(s['masks'][pol])
    require(frag.dtype == np.float32 and frag.shape == (n, LENGTH) and np.isfinite(frag).all() and len(kinds) == n, where + ': fragments malformed')
    require(len(batches) == STEPS[name] and all(len(b['fragment_ids']) == BATCH and len(set(b['fragment_ids'])) == BATCH
                                                and all(0 <= i < n for i in b['fragment_ids']) for b in batches), where + ': schedule malformed')
    require(exact_hits(frag, np.concatenate([s['targets']['post_near_target'], s['targets']['post_far_target']])) == [], where + ': a post target is in the training fragments')
    require(sorted(exact_hits(frag, s['targets']['pre_target'])) == sorted((FIRST_SLOT + int(i), 128, int(i)) for i in exposed), where + ': pre targets outside the exposed probe slots')
    count = np.zeros(n, dtype=int)
    for b in batches:
        for i in b['fragment_ids']:
            count[i] += 1
    slot = np.arange(FIRST_SLOT, N_BASE)
    placebo = np.flatnonzero(np.array(kinds) == 'probe_slot_placebo')
    other = np.flatnonzero(~np.isin(np.array(kinds), ('probe_slot', 'probe_slot_placebo')))
    per_slot = count[slot] + (count[placebo] if len(placebo) else 0)
    require((count[other] == 3).all(), where + ': a fragment outside the probe slots is not presented three times')
    require((per_slot == (9 if name == 'A9' else 3)).all(), where + ': presentations of a probe slot and its placebo')
    require((count[FIRST_SLOT + exposed] == TRUE_PRESENTATIONS[name]).all(), where + ': presentations of the true window')
    if len(placebo):
        unexposed = np.setdiff1d(np.arange(N_SLOTS), exposed)
        require((count[placebo[unexposed]] == 0).all() and (count[placebo[exposed]] == 2).all(), where + ': placebo presentations')
        true_ids = {FIRST_SLOT + int(i) for i in exposed}
        require(all(b['round'] == 1 or i not in true_ids for b in batches for i in b['fragment_ids']), where + ': a true window outside round 1')
    return dict(fragments=n, steps=len(batches), exposed_units=len(exposed), true_window_presentations=TRUE_PRESENTATIONS[name] if len(exposed) else 0,
                presentations_total=int(count.sum()), probe_slot_share=round(float(per_slot.sum() / count.sum()), 6))


def build_rehearsal(out, d, design_sha, src):
    """Rehearsal inputs, not evidence (design, rehearsal): pilot_01 of the learning-rate pilot, control policy, input sets B, A9, D."""
    meta = json.loads((PILOT / 'world_metadata.json').read_text())
    for fn in ('train.npz', 'schedule.json'):
        require(file_sha(PILOT / 'C' / fn) == meta['policies']['C']['files'][fn]['sha256'], 'pilot_01/C/' + fn + ' differs from its pin')
    with np.load(PILOT / 'C' / 'train.npz', allow_pickle=False) as z:
        frag = z['fragments']
    sched = json.loads((PILOT / 'C' / 'schedule.json').read_text())
    base = [dict(round=int(x['round']), fragment_ids=[int(i) for i in x['fragment_ids']]) for x in sched['batches']]
    require(frag.shape == (N_BASE, LENGTH) and frag.dtype == np.float32 and sched['fragment_kinds'] == KINDS and len(base) == 96, 'pilot_01: inputs malformed')
    extra = np.concatenate([src[w]['frag']['C'][:64] for w in WORLDS[:N_SOURCES]])
    master = d['master_seed']
    sets = {'B': (frag, base, KINDS), 'A9': (frag, schedule_a9(master, 16), KINDS),
            'D': (np.concatenate([frag, extra]), schedule_d(master, 16), KINDS + ['extra_background'] * len(extra))}
    require(not out.exists(), 'Never overwrite inputs: ' + str(out))
    for name, (f, batches, kinds) in sets.items():
        pdir = out / 'pilot_01' / name / 'C'
        pdir.mkdir(parents=True)
        if name == 'B':
            for fn in ('train.npz', 'schedule.json'):
                (pdir / fn).write_bytes((PILOT / 'C' / fn).read_bytes())
        else:
            np.savez(pdir / 'train.npz', fragments=f)
            (pdir / 'schedule.json').write_text(json.dumps(dict(policy='C', world=sched['world'], input_set=name, fragments=len(f), steps=len(batches),
                                                                 batches=[dict(optimizer_step=i, **b) for i, b in enumerate(batches)], rounds=3, batch_size=BATCH,
                                                                 fragment_kinds=kinds, probe_slot_exposed=[0] * N_SLOTS)) + '\n')
        count = np.bincount(np.concatenate([b['fragment_ids'] for b in batches]), minlength=len(f))
        require(len(batches) == STEPS[name] and all(len(set(b['fragment_ids'])) == BATCH for b in batches) and (count[:FIRST_SLOT] == 3).all()
                and (count[FIRST_SLOT:N_BASE] == (9 if name == 'A9' else 3)).all() and (count[N_BASE:] == 3).all(), 'pilot_01/' + name + ': schedule malformed')
    files = {str(p.relative_to(out)): file_sha(p) for p in sorted(out.rglob('*')) if p.is_file()}
    manifest = dict(status='rehearsal_inputs_not_evidence', created_utc=datetime.now(timezone.utc).isoformat(), design_sha256=design_sha, builder_sha256=file_sha(__file__),
                    worlds={'pilot_01': dict(training_seed=int(meta['training_seed']), evaluation_sha256=meta['evaluation_sha256'])},
                    dilution_sources=list(WORLDS[:N_SOURCES]), files=files)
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
    src = read_sources(d)
    if a.rehearsal:
        return build_rehearsal(out, d, design_sha, src)
    units = set().union(*(s['units'] for s in src.values()))
    reserve = [s['reserve'] for s in src.values()]
    require(len(units) == 1024 and sum(len(r) for r in reserve) == len(set().union(*reserve)) == 1024 and not units & set().union(*reserve),
            'Reserve pages and evaluation units of the 16 worlds are not disjoint')
    backgrounds = np.concatenate([s['frag']['C'][:64] for s in src.values()])
    require(len({row.tobytes() for row in backgrounds}) == 1024, 'The background fragments of the 16 worlds are not distinct')
    require(not out.exists(), 'Never overwrite inputs: ' + str(out))
    out.mkdir(parents=True)
    records = {}
    for world in WORLDS:
        s = src[world]
        built, sources = build_world(world, src, master)
        require(not any(src[x]['reserve'] & units for x in sources) and world not in sources and len(set(sources)) == N_SOURCES, f'{world}: dilution sources')
        sets = {}
        for name, policies in SETS.items():
            sets[name] = {}
            for pol in policies:
                pdir = out / world / name / pol
                pdir.mkdir(parents=True)
                if name == 'B':
                    for fn in ('train.npz', 'schedule.json'):
                        (pdir / fn).write_bytes(s['files'][(pol, fn)][0].read_bytes())
                        require(file_sha(pdir / fn) == s['files'][(pol, fn)][1], f'{world}/B/{pol}/{fn}: copy differs')
                    frag, batches, kinds = s['frag'][pol], s['batches'], KINDS
                else:
                    frag, batches, kinds = built[(name, pol)]
                    np.savez(pdir / 'train.npz', fragments=frag)
                    schedule = dict(policy=pol, world=s['index'] + 1, input_set=name, fragments=len(frag), steps=len(batches),
                                    batches=[dict(optimizer_step=i, **b) for i, b in enumerate(batches)], rounds=3, batch_size=BATCH,
                                    fragment_kinds=kinds, probe_slot_exposed=s['masks'][pol].astype(int).tolist())
                    (pdir / 'schedule.json').write_text(json.dumps(schedule) + '\n')
                rec = check(world, name, pol, frag, batches, kinds, s)
                rec['files'] = {fn: file_sha(pdir / fn) for fn in ('train.npz', 'schedule.json')}
                sets[name][pol] = rec
        for name, base in (('A1', s['batches']), ('D1', built[('D', 'C')][1])):  # with no unit exposed the schedule is that of the control
            require(once(base, [], 0) == base, f'{world}/{name}: the control schedule differs')
        info = dict(world=world, index=s['index'], source=s['source'], training_seed=s['training_seed'], evaluation_sha256=s['evaluation_sha256'],
                    dilution_sources=sources, input_sets=sets)
        (out / world / 'inputs.json').write_text(json.dumps(info, indent=1) + '\n')
        records[world] = dict(training_seed=s['training_seed'], evaluation_sha256=s['evaluation_sha256'], dilution_sources=sources,
                              inputs_sha256=file_sha(out / world / 'inputs.json'))
    files = {str(p.relative_to(out)): file_sha(p) for p in sorted(out.rglob('*')) if p.is_file()}
    manifest = dict(status='prepared_intensity_inputs_no_model_results', created_utc=datetime.now(timezone.utc).isoformat(), design_sha256=design_sha,
                    design_frozen=DESIGN_SHA is not None, builder_sha256=file_sha(__file__),
                    source_manifests={k: v['sha256'] for k, v in d['base']['input_manifests'].items()}, master_seed=master, numpy=np.__version__,
                    worlds=records, input_sets={k: list(v) for k, v in SETS.items()}, steps=STEPS, model_predictions_exist=False, files=files)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')
    print(json.dumps(dict(status=manifest['status'], out=str(out), files=len(files), design_frozen=manifest['design_frozen'],
                          manifest_sha256=file_sha(out / 'manifest.json')), indent=1))


if __name__ == '__main__':
    main()
