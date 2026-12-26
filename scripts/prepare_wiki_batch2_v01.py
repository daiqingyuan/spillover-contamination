"""Wikipedia batch-2 inputs: split, strata, worlds, the eight TPAMI policies and the control bridge
(protocol/wiki_batch2_design_v01.json).

Reads only the frozen batch-2 acquisition (data/wiki_batch2_v01 and its cached raw responses) and the Block-1 windows;
every step is the Block-1 builder's (scripts/tpami_wiki_worlds_v01.py reuses its functions) with the batch-2 master seed.
Writes data/controlled/wiki_batch2_v01/world_09..world_16 once (never overwrites): per world evaluation.npz,
assignments.npz (C, Z, Z_complement, R, Q, L, S, T), <policy>/train.npz and schedule.json, and for w = 0..3 the bridge
policies C_py, Z_py and Q_py (probe slots from the reserve pages' previous-year windows; masks of C, Z and Q). Refuses
any batch-2 page whose Block-1 cache path is in the pinned Block-1 exclusion set. No model, no outcomes, no network.
Usage: python3 prepare_wiki_batch2_v01.py --expected-design-sha256 SHA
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
ACQ2 = ROOT / 'data/wiki_batch2_v01'
OUT = ROOT / 'data/controlled/wiki_batch2_v01'
BRIDGE_WORLDS = (0, 1, 2, 3)
BRIDGE = dict(C_py='C', Z_py='Z', Q_py='Q')  # bridge policy -> mask of the main policy
require, sha = acq.require, acq.sha


class Offline:
    requests = 0
    def get(self, url): raise RuntimeError('Preparation must not use the network: missing cache for ' + url)


def load_acquisition(design_sha):
    man = json.loads((ACQ2 / 'acquisition_manifest.json').read_text())
    require(man['status'] == 'complete_512_passing' and man['design_sha256'] == design_sha, 'Acquisition not complete or not bound to this design')
    require(sha((ACQ2 / 'screening_log.json').read_bytes()) == man['screening_log_sha256'], 'Screening log changed')
    for rel, rec in man['raw_file_records'].items():
        require(sha((ROOT / rel).read_bytes()) == rec['sha256'], 'Raw cache changed: ' + rel)
    log = json.loads((ACQ2 / 'screening_log.json').read_text())
    passing = [r for r in log if r['passed']][:512]
    require(len(passing) == 512, 'Need 512 passing pairs')

    def load(project, title):
        status, x, _ = A2.series2(Offline(), project, title)
        require(status == 200, f'No cached series for {project}:{title}')
        return x
    return passing, load, man


def block1_exclusion(design):
    return A2.block1_exclusion(design)[0]


def counts(mask):
    sib, far = P.sibling_split(mask)
    return dict(exposed=int(np.asarray(mask).sum()), unexposed_sibling_exposed=len(sib), unexposed_sibling_unexposed=len(far))


def build(master, passing, load, W, out, exclusion=frozenset()):
    """The whole batch-2 construction from the 512 passing pairs (in fetch order) and an offline series loader."""
    evaluation, reserve = WW.split(master, passing)
    series = WW.load_series(passing, load)
    overlap = sorted(k for k in series if A2.b1_cache_rel(k[0] + '.wikipedia', k[1]) in exclusion)
    require(not overlap, f'Batch-2 pages in the Block-1 exclusion set: {overlap[:3]}')
    ranked, cut, world_pairs = WW.stratify(master, evaluation, series, W)
    require(not out.exists(), 'Never overwrite frozen inputs'); out.mkdir(parents=True)
    records = []
    for w in range(8):
        world_number = w + 9
        res_pages = WW.reserve_pages(master, reserve, w)
        units, ev, control, probe_true = WW.world_arrays(world_pairs[w], res_pages, series, W)
        masks = WW.masks(master, w)
        batches = WW.schedule_batches(master, w)
        wd = out / f'world_{world_number:02d}'; wd.mkdir()
        np.savez(wd / 'evaluation.npz', **ev); np.savez(wd / 'assignments.npz', **{k: masks[k] for k in P.POLICIES})
        plans = {pol: (control, masks[pol]) for pol in P.POLICIES}
        if w in BRIDGE_WORLDS:
            c_py = WW.previous_year_control(control, res_pages, series)
            for bridge_policy, main_policy in BRIDGE.items():
                plans[bridge_policy] = (c_py, masks[main_policy])
        audits = {}
        for pol, (base, mask) in plans.items():
            frag = WW.policy_fragments(base, probe_true, mask)
            WW.leak_check(frag, ev, mask, pol)
            pdir = wd / pol; pdir.mkdir()
            np.savez(pdir / 'train.npz', fragments=frag)
            (pdir / 'schedule.json').write_text(json.dumps(WW.schedule(pol, world_number, batches, mask)) + '\n')
            audits[pol] = dict(exposed_units=np.flatnonzero(mask).tolist(), saturation=float(np.asarray(mask).mean()), **counts(mask),
                               changed_scalars_vs_C=int(np.count_nonzero(frag != control)), post_target_exact_hits=0,
                               files={n: dict(sha256=sha((pdir / n).read_bytes())) for n in ('train.npz', 'schedule.json')})
        meta = dict(world=world_number, world_key=f'world_{world_number:02d}', local_index=w, master_seed=master, units=units,
                    reserve_pages=[dict(slot=i, language=k[0], title=k[1]) for i, k in enumerate(res_pages)],
                    training_seed=WW.training_seed(master, w), t_strata=list(P.t_strata(w)), periods=list(WW.PERIODS), windows=W,
                    bridge=dict(policies=BRIDGE, probe_window=WW.PREVIOUS_YEAR_PROBE) if w in BRIDGE_WORLDS else None,
                    similarity_diff={str(u['pair_id']): pr['similarity_diff'] for u, pr in zip(units[::2], world_pairs[w])},
                    policies=audits, evaluation_sha256=sha((wd / 'evaluation.npz').read_bytes()),
                    assignments_sha256=sha((wd / 'assignments.npz').read_bytes()))
        (wd / 'world_metadata.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1) + '\n')
        records.append(dict(world=world_number, local_index=w, t_strata=meta['t_strata'], evaluation_sha256=meta['evaluation_sha256'],
                            assignments_sha256=meta['assignments_sha256'], training_seed=meta['training_seed'],
                            policies={k: v['files'] for k, v in audits.items()}))
    return records, cut, ranked


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--expected-design-sha256', required=True); a = ap.parse_args(argv)
    require(sha(DESIGN.read_bytes()) == a.expected_design_sha256, 'Frozen batch-2 design changed')
    design = json.loads(DESIGN.read_text())
    require(design['status'].startswith('frozen'), 'Batch-2 design is not frozen')
    d1 = json.loads(b1.DESIGN.read_text())
    require(np.__version__ == d1['numpy_version'] == design['numpy_version'], 'NumPy version differs')
    A2.verify_design(design, a.expected_design_sha256)  # status, NumPy, master seed rule, every Block-1 pin (scripts included)
    passing, load, man = load_acquisition(a.expected_design_sha256)
    records, cut, ranked = build(design['master_seed'], passing, load, d1['windows'], OUT, block1_exclusion(design))
    result = dict(status='prepared_wiki_batch2_inputs_no_model_results', created_utc=datetime.now(timezone.utc).isoformat(),
                  design_sha256=a.expected_design_sha256, acquisition_manifest_sha256=sha((ACQ2 / 'acquisition_manifest.json').read_bytes()),
                  builder_sha256=sha(Path(__file__).read_bytes()), shared_module_sha256=sha(Path(WW.__file__).read_bytes()),
                  block1_builder_sha256=sha(Path(b1.__file__).read_bytes()), acquisition_script_sha256=sha(Path(A2.__file__).read_bytes()),
                  policies_module_sha256=sha(Path(P.__file__).read_bytes()), evaluation_pairs=256, reserve_pairs=256, worlds=records,
                  similarity_stratum_upper_bounds=cut,
                  similarity_summary=dict(min=ranked[0]['similarity'], median=ranked[127]['similarity'], max=ranked[-1]['similarity']),
                  selection_used_data_through='2026-04-30', model_predictions_exist=False,
                  files={str(p.relative_to(OUT)): sha(p.read_bytes()) for p in sorted(OUT.rglob('*')) if p.is_file()})
    (OUT / 'manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=1) + '\n')
    print(result['status'], 'cuts', [round(c, 3) for c in cut])


if __name__ == '__main__':
    main()
