"""TPAMI learning-rate pilot inputs: two reserve-only Wikipedia worlds (policies C and Z).

Uses only Block-1 reserve pairs (never evaluation units anywhere) and the cached raw responses (no network).
Selection, pairing and stratification use data through 2026-04-30 only. Reuses Block 1's own preparation
functions so that windows, fragments, scales and leak checks are computed by the same code.
Writes data/controlled/tpami_lr_pilot_v01 once (never overwrites). No model, no outcomes.
Usage: python3 prepare_tpami_lr_pilot_v01.py --expected-design-sha256 SHA
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, json
import numpy as np
import prepare_real_exposure_v01 as b1

acq, require, sha, rng, span, window, corr_log, exact_hits, load = (b1.acq, b1.require, b1.sha, b1.rng, b1.span, b1.window,
                                                                   b1.corr_log, b1.exact_hits, b1.load)
ROOT = b1.ROOT
DESIGN = ROOT / 'protocol/tpami_lr_pilot_design_v01.json'
B1_DESIGN = ROOT / 'protocol/real_exposure_design_v01.json'
B1_DATA = ROOT / 'data/controlled/real_exposure_v01'
OUT = ROOT / 'data/controlled/tpami_lr_pilot_v01'
POLICIES = ('C', 'Z')
PERIODS = b1.PERIODS
WORLD_KEYS = ('pilot_01', 'pilot_02')


def block1_reserve_pairs():
    d1 = json.loads(B1_DESIGN.read_text())
    log = json.loads((b1.ACQ / 'screening_log.json').read_text())
    passing = [r for r in log if r['passed']][:512]; require(len(passing) == 512, 'Need 512 passing pairs')
    perm = rng(d1['master_seed'], 2).permutation(512)
    evaluation = [passing[int(i)] for i in perm[:256]]; reserve = [passing[int(i)] for i in perm[256:]]
    # cross-check against the frozen Block-1 worlds
    b1_eval, b1_res = set(), set()
    for w in range(1, 9):
        meta = json.loads((B1_DATA / f'world_{w:02d}' / 'world_metadata.json').read_text())
        b1_eval |= {(u['language'], u['title']) for u in meta['units']}
        b1_res |= {(p['language'], p['title']) for p in meta['reserve_pages']}
    res_pages = {('en', r['en']) for r in reserve} | {('de', r['de']) for r in reserve}
    ev_pages = {('en', r['en']) for r in evaluation} | {('de', r['de']) for r in evaluation}
    require(res_pages == b1_res and len(res_pages) == 512, 'Reserve pairs differ from the Block-1 world reserve pages')
    require(ev_pages == b1_eval and not (res_pages & b1_eval), 'Block-1 evaluation pages overlap the reserve set')
    return reserve, d1


def masks_for_world(master, w):
    m = {'C': np.zeros(64, dtype=np.int8)}
    z = rng(master, 20, w).integers(0, 2, 32); mz = np.zeros(64, dtype=np.int8); mz[2 * np.arange(32) + z] = 1
    m['Z'] = mz
    require(m['Z'].sum() == 32 and all(mz[2 * p] + mz[2 * p + 1] == 1 for p in range(32)), 'Mask sizes')
    return m


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--expected-design-sha256', required=True); a = ap.parse_args()
    require(sha(DESIGN.read_bytes()) == a.expected_design_sha256, 'Frozen pilot design changed')
    d = json.loads(DESIGN.read_text())
    require(d['status'].startswith('frozen'), 'Pilot design is not frozen')
    require(np.__version__ == d['numpy_version'], 'NumPy version differs')
    master = d['master_seed']
    reserve, d1 = block1_reserve_pairs()
    W = d1['windows']
    rp = rng(master, 1).permutation(256)
    pseudo_eval = [dict(reserve[int(i)]) for i in rp[:64]]; pseudo_res = [dict(reserve[int(i)]) for i in rp[64:128]]
    series = {}
    for pr in pseudo_eval + pseudo_res:
        series[('en', pr['en'])] = load('en.wikipedia', pr['en'])[0]; series[('de', pr['de'])] = load('de.wikipedia', pr['de'])[0]
    for pr in pseudo_eval:
        pr['similarity'] = corr_log(series[('en', pr['en'])], series[('de', pr['de'])], W['pre_context'])
    ranked = sorted(pseudo_eval, key=lambda r: (r['similarity'], r['order']))
    strata = [ranked[16 * s:16 * s + 16] for s in range(4)]
    cut = [strata[s][-1]['similarity'] for s in range(3)]
    world_pairs = [[None] * 32 for _ in range(2)]
    for s in range(4):
        ps = rng(master, 3, s).permutation(16)
        for w in range(2):
            for k in range(8): world_pairs[w][8 * s + k] = dict(strata[s][int(ps[8 * w + k])], stratum=s)
    rperm = rng(master, 4).permutation(64)
    require(not OUT.exists(), 'Never overwrite frozen inputs'); OUT.mkdir(parents=True)
    records = []
    for w in range(2):
        units = []
        for p, pr in enumerate(world_pairs[w]):
            units.append(dict(unit_id=2 * p, pair_id=p, stratum=pr['stratum'], language='en', title=pr['en'], similarity=pr['similarity'], fetch_order=pr['order']))
            units.append(dict(unit_id=2 * p + 1, pair_id=p, stratum=pr['stratum'], language='de', title=pr['de'], similarity=pr['similarity'], fetch_order=pr['order']))
        res_pairs = [pseudo_res[int(i)] for i in rperm[32 * w:32 * w + 32]]
        res_pages = [(('en', res_pairs[i // 2]['en']) if i % 2 == 0 else ('de', res_pairs[i // 2]['de'])) for i in range(64)]
        X = [series[(u['language'], u['title'])] for u in units]; Rv = [series[k] for k in res_pages]
        ev = {}
        for per in PERIODS:
            ev[per + '_context'] = np.stack([x[slice(*span(W[per + '_context']))] for x in X]).astype(np.float32)
            ev[per + '_target'] = np.stack([x[slice(*span(W[per + '_target']))] for x in X]).astype(np.float32)
        pc = ev['pre_context'].astype(np.float64)
        ev['scale_lag7_fixed_pre_context'] = np.mean(np.abs(pc[:, 7:] - pc[:, :-7]), axis=1).astype(np.float32)
        require(np.isfinite(ev['scale_lag7_fixed_pre_context']).all() and (ev['scale_lag7_fixed_pre_context'] > 0).all(), 'Invalid fixed scale')
        f = W
        control = np.concatenate([
            np.stack([window(r, f['train_background_reserve']['context'], f['train_background_reserve']['label']) for r in Rv]),
            np.stack([window(x, f['train_early_history_eval']['context'], f['train_early_history_eval']['label']) for x in X]),
            np.stack([window(x, f['train_internal_pre_context_eval']['context'], f['train_internal_pre_context_eval']['label']) for x in X]),
            np.stack([window(r, f['train_probe_slot']['context'], f['train_probe_slot']['label']) for r in Rv])]).astype(np.float32)
        require(control.shape == (256, 144) and np.isfinite(control).all(), 'Control fragments malformed')
        probe_true = np.concatenate([ev['pre_context'], ev['pre_target']], axis=1)
        masks = masks_for_world(master, w)
        batches = []
        for r_ in range(3):
            order = rng(master, 11, w, r_).permutation(256).tolist()
            for st in range(0, 256, 8): batches.append(dict(optimizer_step=len(batches), round=r_, fragment_ids=order[st:st + 8]))
        wd = OUT / WORLD_KEYS[w]; wd.mkdir()
        np.savez(wd / 'evaluation.npz', **ev); np.savez(wd / 'assignments.npz', **masks)
        post_targets = np.concatenate([ev['post_near_target'], ev['post_far_target']])
        audits = {}
        for pol in POLICIES:
            frag = control.copy(); exposed = np.flatnonzero(masks[pol])
            frag[192 + exposed] = probe_true[exposed]
            require(exact_hits(frag, post_targets) == [], f'Post target leaked into training ({pol})')
            require(sorted(exact_hits(frag, ev['pre_target'])) == sorted((192 + int(i), 128, int(i)) for i in exposed),
                    f'Unexpected pre target exposure pattern ({pol})')
            schedule = dict(policy=pol, world=WORLD_KEYS[w], fragments=256, batches=batches, rounds=3, batch_size=8,
                            fragment_kinds=['background'] * 64 + ['early_history'] * 64 + ['internal_pre_context'] * 64 + ['probe_slot'] * 64,
                            probe_slot_exposed=masks[pol].tolist())
            pdir = wd / pol; pdir.mkdir(); np.savez(pdir / 'train.npz', fragments=frag)
            (pdir / 'schedule.json').write_text(json.dumps(schedule) + '\n')
            audits[pol] = dict(exposed_units=exposed.tolist(), saturation=float(masks[pol].mean()),
                               changed_scalars_vs_C=int(np.count_nonzero(frag != control)), post_target_exact_hits=0,
                               files={n: dict(sha256=sha((pdir / n).read_bytes())) for n in ('train.npz', 'schedule.json')})
        meta = dict(world=WORLD_KEYS[w], world_index=w, units=units,
                    reserve_pages=[dict(slot=i, language=k[0], title=k[1]) for i, k in enumerate(res_pages)],
                    training_seed=int(np.random.SeedSequence([master, 10, w]).generate_state(1)[0]),
                    periods=list(PERIODS), windows=W, policies=audits,
                    evaluation_sha256=sha((wd / 'evaluation.npz').read_bytes()), assignments_sha256=sha((wd / 'assignments.npz').read_bytes()))
        (wd / 'world_metadata.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1) + '\n')
        records.append(dict(world=WORLD_KEYS[w], evaluation_sha256=meta['evaluation_sha256'], assignments_sha256=meta['assignments_sha256'],
                            training_seed=meta['training_seed'], policies={k: v['files'] for k, v in audits.items()}))
    used = {('en', p['en']) for p in pseudo_eval + pseudo_res} | {('de', p['de']) for p in pseudo_eval + pseudo_res}
    result = dict(status='prepared_tpami_lr_pilot_inputs_no_model_results', created_utc=datetime.now(timezone.utc).isoformat(),
                  design_sha256=a.expected_design_sha256, block1_design_sha256=sha(B1_DESIGN.read_bytes()),
                  block1_acquisition_manifest_sha256=sha((b1.ACQ / 'acquisition_manifest.json').read_bytes()),
                  builder_sha256=sha(Path(__file__).read_bytes()), block1_builder_sha256=sha(Path(b1.__file__).read_bytes()),
                  pseudo_evaluation_pairs=64, pseudo_reserve_pairs=64, pages_used=len(used), worlds=records,
                  similarity_stratum_upper_bounds=cut,
                  similarity_summary=dict(min=ranked[0]['similarity'], median=ranked[31]['similarity'], max=ranked[-1]['similarity']),
                  selection_used_data_through='2026-04-30', block1_evaluation_pages_used=0, model_predictions_exist=False,
                  files={str(p.relative_to(OUT)): sha(p.read_bytes()) for p in sorted(OUT.rglob('*')) if p.is_file()})
    (OUT / 'manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=1) + '\n')
    print(result['status'], 'similarity', result['similarity_summary'], 'cuts', [round(c, 3) for c in cut])


if __name__ == '__main__':
    main()
