"""Block 1 inputs: split, strata, worlds, policies, training fragments and evaluation arrays.

Reads only the frozen acquisition output (data/real_exposure_v01) and the cached raw responses; all
selection, pairing, stratification and assignment use data through 2026-04-30 only (pre_context and
earlier). Writes data/controlled/real_exposure_v01 once (never overwrites). No model, no outcomes.
Usage: python3 prepare_real_exposure_v01.py --expected-design-sha256 SHA --expected-amendment-sha256 SHA
"""
from pathlib import Path
from datetime import date, datetime, timezone
import argparse, json
import numpy as np
import acquire_real_exposure_v01 as acq

ROOT = acq.ROOT
DESIGN, AMEND = ROOT / 'protocol/real_exposure_design_v01.json', ROOT / 'protocol/real_exposure_design_v01_amendment_a.json'
ACQ = ROOT / 'data/real_exposure_v01'
OUT = ROOT / 'data/controlled/real_exposure_v01'
POLICIES = ('C', 'Z', 'Z_complement', 'R', 'L')
PERIODS = ('pre', 'post_near', 'post_far')
require, sha = acq.require, acq.sha


def rng(*key): return np.random.default_rng(np.random.SeedSequence(list(key)))
def span(w): return acq.IDX[date.fromisoformat(w[0])], acq.IDX[date.fromisoformat(w[1])] + 1


class Offline:
    requests = 0
    def get(self, url): raise RuntimeError('Preparation must not use the network: missing cache for ' + url)


def load(project, title):
    status, x, present = acq.series(Offline(), project, title)
    require(status == 200, f'No cached series for {project}:{title}')
    return x, present


def window(x, w_context, w_label=None):
    a, b = span(w_context)
    if w_label is None: return x[a:b]
    c, d = span(w_label); require(c == b, 'Context and label must be contiguous')
    return x[a:d]


def corr_log(xe, xd, w):
    a, b = span(w); u, v = np.log1p(xe[a:b]), np.log1p(xd[a:b])
    u, v = u - u.mean(), v - v.mean(); den = np.sqrt((u * u).sum() * (v * v).sum())
    return float((u * v).sum() / den) if den > 0 else 0.0


def masks_for_world(master, w):
    m = {}
    m['C'] = np.zeros(64, dtype=np.int8)
    z = rng(master, 20, w).integers(0, 2, 32); mz = np.zeros(64, dtype=np.int8); mz[2 * np.arange(32) + z] = 1
    m['Z'] = mz; m['Z_complement'] = (1 - mz).astype(np.int8)
    r = rng(master, 21, w).integers(0, 2, 32); mr = np.zeros(64, dtype=np.int8); mr[2 * np.arange(32) + r] = 1; m['R'] = mr
    bits = rng(master, 23, w).integers(0, 2, 32); ml = np.zeros(64, dtype=np.int8)
    for s in range(4):
        for k in rng(master, 22, w, s).permutation(8)[:2]:
            p = 8 * s + int(k); ml[2 * p + int(bits[p])] = 1
    m['L'] = ml
    require(m['Z'].sum() == m['R'].sum() == 32 and m['L'].sum() == 8 and (m['Z'] + m['Z_complement'] == 1).all(), 'Mask sizes')
    for name in ('Z', 'R', 'L'):
        require(all(m[name][2 * p] + m[name][2 * p + 1] <= 1 for p in range(32)), 'At most one exposed unit per pair')
    return m


def exact_hits(fragments, targets):
    """All (fragment, start, unit) where a 16-day window of a fragment equals a target row byte-for-byte."""
    index = {}
    for i, y in enumerate(targets): index.setdefault(np.asarray(y, dtype=np.float32).tobytes(), []).append(i)
    hits = []
    for f, seg in enumerate(fragments):
        for start in range(seg.shape[0] - 15):
            for i in index.get(seg[start:start + 16].tobytes(), []): hits.append((f, start, i))
    return hits


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--expected-design-sha256', required=True)
    ap.add_argument('--expected-amendment-sha256', required=True); a = ap.parse_args()
    require(sha(DESIGN.read_bytes()) == a.expected_design_sha256 and sha(AMEND.read_bytes()) == a.expected_amendment_sha256, 'Frozen design/amendment changed')
    d = json.loads(DESIGN.read_text()); W = d['windows']; master = d['master_seed']
    require(np.__version__ == d['numpy_version'], 'NumPy version differs')
    man = json.loads((ACQ / 'acquisition_manifest.json').read_text())
    require(man['status'] == 'complete_512_passing' and man['design_sha256'] == a.expected_design_sha256
            and man['amendment_sha256'] == a.expected_amendment_sha256, 'Acquisition not complete or not bound to this design')
    require(sha((ACQ / 'screening_log.json').read_bytes()) == man['screening_log_sha256'], 'Screening log changed')
    for rel, rec in man['raw_file_records'].items():
        require(sha((ROOT / rel).read_bytes()) == rec['sha256'], 'Raw cache changed: ' + rel)
    log = json.loads((ACQ / 'screening_log.json').read_text())
    passing = [r for r in log if r['passed']][:512]; require(len(passing) == 512, 'Need 512 passing pairs')
    perm = rng(master, 2).permutation(512)
    evaluation = [passing[int(i)] for i in perm[:256]]; reserve = [passing[int(i)] for i in perm[256:]]
    series = {}
    for pr in passing:
        series[('en', pr['en'])] = load('en.wikipedia', pr['en'])[0]; series[('de', pr['de'])] = load('de.wikipedia', pr['de'])[0]
    for pr in evaluation:
        pr['similarity'] = corr_log(series[('en', pr['en'])], series[('de', pr['de'])], W['pre_context'])
    ranked = sorted(evaluation, key=lambda r: (r['similarity'], r['order']))
    strata = [ranked[64 * s:64 * s + 64] for s in range(4)]
    cut = [strata[s][-1]['similarity'] for s in range(3)]
    world_pairs = [[None] * 32 for _ in range(8)]
    for s in range(4):
        ps = rng(master, 3, s).permutation(64)
        for w in range(8):
            for k in range(8): world_pairs[w][8 * s + k] = dict(strata[s][int(ps[8 * w + k])], stratum=s)
    rperm = rng(master, 4).permutation(256)
    require(not OUT.exists(), 'Never overwrite frozen inputs'); OUT.mkdir(parents=True)
    records = []
    for w in range(8):
        units = []
        for p, pr in enumerate(world_pairs[w]):
            units.append(dict(unit_id=2 * p, pair_id=p, stratum=pr['stratum'], language='en', title=pr['en'], similarity=pr['similarity'], fetch_order=pr['order']))
            units.append(dict(unit_id=2 * p + 1, pair_id=p, stratum=pr['stratum'], language='de', title=pr['de'], similarity=pr['similarity'], fetch_order=pr['order']))
        res_pairs = [reserve[int(i)] for i in rperm[32 * w:32 * w + 32]]
        res_pages = [(('en', res_pairs[i // 2]['en']) if i % 2 == 0 else ('de', res_pairs[i // 2]['de'])) for i in range(64)]
        X = [series[(u['language'], u['title'])] for u in units]; Rv = [series[k] for k in res_pages]
        ev = {}
        for per in PERIODS:
            ev[per + '_context'] = np.stack([x[slice(*span(W[per + '_context']))] for x in X]).astype(np.float32)
            ev[per + '_target'] = np.stack([x[slice(*span(W[per + '_target']))] for x in X]).astype(np.float32)
        pc = ev['pre_context'].astype(np.float64)
        ev['scale_lag7_fixed_pre_context'] = np.mean(np.abs(pc[:, 7:] - pc[:, :-7]), axis=1).astype(np.float32)
        require(np.isfinite(ev['scale_lag7_fixed_pre_context']).all() and (ev['scale_lag7_fixed_pre_context'] > 0).all(), 'Invalid fixed scale')
        f = d['windows']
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
        wd = OUT / f'world_{w + 1:02d}'; wd.mkdir()
        np.savez(wd / 'evaluation.npz', **ev); np.savez(wd / 'assignments.npz', **masks)
        post_targets = np.concatenate([ev['post_near_target'], ev['post_far_target']])
        audits = {}
        for pol in POLICIES:
            frag = control.copy(); exposed = np.flatnonzero(masks[pol])
            frag[192 + exposed] = probe_true[exposed]
            post_hits = exact_hits(frag, post_targets)
            pre_hits = exact_hits(frag, ev['pre_target'])
            expected = sorted((192 + int(i), 128, int(i)) for i in exposed)
            require(post_hits == [], f'Post target leaked into training ({pol})')
            require(sorted(pre_hits) == expected, f'Unexpected pre target exposure pattern ({pol})')
            schedule = dict(policy=pol, world=w + 1, fragments=256, batches=batches, rounds=3, batch_size=8,
                            fragment_kinds=['background'] * 64 + ['early_history'] * 64 + ['internal_pre_context'] * 64 + ['probe_slot'] * 64,
                            probe_slot_exposed=masks[pol].tolist())
            pdir = wd / pol; pdir.mkdir(); np.savez(pdir / 'train.npz', fragments=frag)
            (pdir / 'schedule.json').write_text(json.dumps(schedule) + '\n')
            audits[pol] = dict(exposed_units=exposed.tolist(), saturation=float(masks[pol].mean()), canonical_pre_windows=len(exposed),
                               canonical_presentations_planned=3 * len(exposed), changed_scalars_vs_C=int(np.count_nonzero(frag != control)),
                               post_target_exact_hits=0, files={n: dict(sha256=sha((pdir / n).read_bytes())) for n in ('train.npz', 'schedule.json')})
        meta = dict(world=w + 1, world_key=f'world_{w + 1:02d}', units=units,
                    reserve_pages=[dict(slot=i, language=k[0], title=k[1]) for i, k in enumerate(res_pages)],
                    training_seed=int(np.random.SeedSequence([master, 10, w]).generate_state(1)[0]),
                    periods=list(PERIODS), windows=W, policies=audits,
                    evaluation_sha256=sha((wd / 'evaluation.npz').read_bytes()), assignments_sha256=sha((wd / 'assignments.npz').read_bytes()))
        (wd / 'world_metadata.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1) + '\n')
        records.append(dict(world=w + 1, evaluation_sha256=meta['evaluation_sha256'], assignments_sha256=meta['assignments_sha256'],
                            training_seed=meta['training_seed'], policies={k: v['files'] for k, v in audits.items()}))
    result = dict(status='prepared_real_exposure_inputs_no_model_results', created_utc=datetime.now(timezone.utc).isoformat(),
                  design_sha256=a.expected_design_sha256, amendment_sha256=a.expected_amendment_sha256,
                  acquisition_manifest_sha256=sha((ACQ / 'acquisition_manifest.json').read_bytes()), builder_sha256=sha(Path(__file__).read_bytes()),
                  evaluation_pairs=256, reserve_pairs=256, worlds=records, similarity_stratum_upper_bounds=cut,
                  similarity_summary=dict(min=ranked[0]['similarity'], median=ranked[127]['similarity'], max=ranked[-1]['similarity']),
                  selection_used_data_through='2026-04-30', planned_trained_models=40, planned_updates=3840,
                  model_predictions_exist=False, files={str(p.relative_to(OUT)): sha(p.read_bytes()) for p in sorted(OUT.rglob('*')) if p.is_file()})
    (OUT / 'manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=1) + '\n')
    print(result['status'], 'similarity', result['similarity_summary'], 'cuts', [round(c, 3) for c in cut])


if __name__ == '__main__':
    main()
