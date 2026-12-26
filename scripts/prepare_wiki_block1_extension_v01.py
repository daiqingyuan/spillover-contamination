"""Q, S and T inputs for the eight Block-1 Wikipedia worlds (protocol/wiki_batch2_design_v01.json, block1_world_extension).

Rebuilds every Block-1 world with scripts/tpami_wiki_worlds_v01.py from the frozen Block-1 acquisition (offline cache
only) and requires the rebuilt evaluation arrays, masks, C/Z/Z_complement/R/L fragments, schedules, units, reserve pages
and training seeds to equal the frozen Block-1 inputs exactly; only then writes the Q, S and T fragments and schedules
(Block-1 master seed, TPAMI policy keys, w = 0..7). Block-1 files are read, never written. In the TPAMI session all
eight policies are retrained for every family: C, Z, Z_complement, R and L from the frozen Block-1 files, Q, S and T
from this directory (world_metadata.json lists every input with its SHA-256). No model, no outcomes, no network.
Usage: python3 prepare_wiki_block1_extension_v01.py --expected-design-sha256 SHA
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, json, sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tpami_wiki_worlds_v01 as WW
import tpami_policies_v01 as P
import acquire_wiki_batch2_v01 as A2

b1 = WW.b1
acq = b1.acq
ROOT = acq.ROOT
DESIGN = ROOT / 'protocol/wiki_batch2_design_v01.json'
B1_CONTROLLED = ROOT / 'data/controlled/real_exposure_v01'
OUT = ROOT / 'data/controlled/wiki_block1_extension_v01'
BLOCK1_POLICIES = ('C', 'Z', 'Z_complement', 'R', 'L')
NEW_POLICIES = ('Q', 'S', 'T')
require, sha = acq.require, acq.sha


def rel(path):
    """Project-relative path (absolute only when the output directory lies outside the project, as in tests)."""
    try:
        return str(Path(path).relative_to(ROOT))
    except ValueError:
        return str(path)


def verify_pins(design):
    for key, pin in design['block1_pins'].items():
        require(sha((ROOT / pin['path']).read_bytes()) == pin['sha256'], 'Block-1 pin changed: ' + key)
    man = json.loads((B1_CONTROLLED / 'manifest.json').read_text())
    for rel, digest in man['files'].items():
        require(sha((B1_CONTROLLED / rel).read_bytes()) == digest, 'Block-1 controlled input changed: ' + rel)
    return man


def rebuild_block1(d1):
    """All Block-1 worlds rebuilt with the shared TPAMI code (offline)."""
    master, W = d1['master_seed'], d1['windows']
    log = json.loads((b1.ACQ / 'screening_log.json').read_text())
    passing = [r for r in log if r['passed']][:512]
    evaluation, reserve = WW.split(master, passing)
    series = WW.load_series(passing, lambda project, title: b1.load(project, title)[0])
    ranked, cut, world_pairs = WW.stratify(master, evaluation, series, W)
    return master, W, series, ranked, cut, world_pairs, reserve


def compare_world(w, master, units, res_pages, ev, control, probe_true, masks, batches):
    wd = B1_CONTROLLED / f'world_{w + 1:02d}'
    meta = json.loads((wd / 'world_metadata.json').read_text())
    require(meta['units'] == units, f'world_{w + 1:02d}: units differ from Block 1')
    require(meta['reserve_pages'] == [dict(slot=i, language=k[0], title=k[1]) for i, k in enumerate(res_pages)], 'Reserve pages differ')
    require(meta['training_seed'] == WW.training_seed(master, w), 'Training seed differs')
    with np.load(wd / 'evaluation.npz', allow_pickle=False) as z:
        require(sorted(z.files) == sorted(ev) and all(np.array_equal(z[k], ev[k]) and z[k].dtype == ev[k].dtype for k in z.files),
                'Evaluation arrays differ from Block 1')
    with np.load(wd / 'assignments.npz', allow_pickle=False) as z:
        require(sorted(z.files) == sorted(BLOCK1_POLICIES) and all(np.array_equal(z[k], masks[k]) for k in z.files), 'Masks differ')
    for pol in BLOCK1_POLICIES:
        with np.load(wd / pol / 'train.npz', allow_pickle=False) as z:
            require(np.array_equal(z['fragments'], WW.policy_fragments(control, probe_true, masks[pol])), f'{pol} fragments differ')
        expected = json.dumps(WW.schedule(pol, w + 1, batches, masks[pol])) + '\n'
        require((wd / pol / 'schedule.json').read_text() == expected, f'{pol} schedule differs')
    return meta


def counts(mask):
    sib, far = P.sibling_split(mask)
    return dict(exposed=int(np.asarray(mask).sum()), unexposed_sibling_exposed=len(sib), unexposed_sibling_unexposed=len(far))


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--expected-design-sha256', required=True); a = ap.parse_args(argv)
    require(sha(DESIGN.read_bytes()) == a.expected_design_sha256, 'Frozen batch-2 design changed')
    design = json.loads(DESIGN.read_text())
    require(design['status'].startswith('frozen'), 'Batch-2 design is not frozen')
    A2.DESIGN = DESIGN
    A2.verify_design(design, a.expected_design_sha256)  # master seed rule and every Block-1 pin (scripts included)
    d1 = json.loads(b1.DESIGN.read_text())
    require(np.__version__ == d1['numpy_version'] == design['numpy_version'], 'NumPy version differs')
    b1_manifest = verify_pins(design)
    master, W, series, ranked, cut, world_pairs, reserve = rebuild_block1(d1)
    require(cut == b1_manifest['similarity_stratum_upper_bounds'], 'Stratum bounds differ from Block 1')
    require(not OUT.exists(), 'Never overwrite frozen inputs'); OUT.mkdir(parents=True)
    records = []
    for w in range(8):
        res_pages = WW.reserve_pages(master, reserve, w)
        units, ev, control, probe_true = WW.world_arrays(world_pairs[w], res_pages, series, W)
        masks = WW.masks(master, w)
        batches = WW.schedule_batches(master, w)
        compare_world(w, master, units, res_pages, ev, control, probe_true, masks, batches)
        wd_in = B1_CONTROLLED / f'world_{w + 1:02d}'
        wd = OUT / f'world_{w + 1:02d}'; wd.mkdir()
        np.savez(wd / 'assignments_tpami.npz', **{k: masks[k] for k in P.POLICIES})
        inputs = {pol: {n: dict(path=rel(wd_in / pol / n), sha256=sha((wd_in / pol / n).read_bytes()))
                        for n in ('train.npz', 'schedule.json')} for pol in BLOCK1_POLICIES}
        for pol in NEW_POLICIES:
            frag = WW.policy_fragments(control, probe_true, masks[pol])
            WW.leak_check(frag, ev, masks[pol], pol)
            pdir = wd / pol; pdir.mkdir()
            np.savez(pdir / 'train.npz', fragments=frag)
            (pdir / 'schedule.json').write_text(json.dumps(WW.schedule(pol, w + 1, batches, masks[pol])) + '\n')
            inputs[pol] = {n: dict(path=rel(pdir / n), sha256=sha((pdir / n).read_bytes())) for n in ('train.npz', 'schedule.json')}
        meta = dict(world=w + 1, world_key=f'world_{w + 1:02d}', local_index=w, master_seed=master, t_strata=list(P.t_strata(w)),
                    training_seed=WW.training_seed(master, w),
                    evaluation=dict(path=rel(wd_in / 'evaluation.npz'), sha256=sha((wd_in / 'evaluation.npz').read_bytes())),
                    block1_world_metadata_sha256=sha((wd_in / 'world_metadata.json').read_bytes()),
                    assignments_tpami_sha256=sha((wd / 'assignments_tpami.npz').read_bytes()),
                    policy_inputs={pol: inputs[pol] for pol in P.POLICIES}, exposure_counts={pol: counts(masks[pol]) for pol in P.POLICIES},
                    block1_reproduction='rebuilt evaluation arrays, masks, fragments, schedules, units, reserve pages and seed equal the frozen Block-1 inputs')
        (wd / 'world_metadata.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1) + '\n')
        records.append(dict(world=w + 1, t_strata=meta['t_strata'], world_metadata_sha256=sha((wd / 'world_metadata.json').read_bytes())))
    result = dict(status='prepared_block1_extension_inputs_no_model_results', created_utc=datetime.now(timezone.utc).isoformat(),
                  design_sha256=a.expected_design_sha256, block1_controlled_manifest_sha256=sha((B1_CONTROLLED / 'manifest.json').read_bytes()),
                  builder_sha256=sha(Path(__file__).read_bytes()), shared_module_sha256=sha(Path(WW.__file__).read_bytes()),
                  block1_builder_sha256=sha(Path(b1.__file__).read_bytes()),
                  policies_module_sha256=sha(Path(P.__file__).read_bytes()), worlds=records, new_policies=list(NEW_POLICIES),
                  retrained_in_tpami_session=list(P.POLICIES), model_predictions_exist=False,
                  files={str(p.relative_to(OUT)): sha(p.read_bytes()) for p in sorted(OUT.rglob('*')) if p.is_file()})
    (OUT / 'manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=1) + '\n')
    print(result['status'], [r['t_strata'] for r in records])


if __name__ == '__main__':
    main()
