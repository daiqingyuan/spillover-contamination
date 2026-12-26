"""Tests of scripts/prepare_station_same_date_v01.py (inputs of the same-date control, E2). They rebuild the construction of the
second attempt from the request cache and the static files; nothing is written into the project."""
from pathlib import Path
import collections, io, json, sys, zipfile

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_station_same_date_v01 as E

P, V2, C = E.P, E.V2, E.C
DOMAINS = ('usgs', 'ghcn')


@pytest.fixture(scope='module')
def R():
    out = {}
    for d in DOMAINS:
        r = E.rebuild(d)
        out[d] = dict(r, sd=E.same_date_reserves(r['built'], r['nonbridge']), units=E.units_of(r['built']))
    return out


def separate_loop(r):
    """The rule written again without pointers: every pick rescans the candidate sequence from its start."""
    built, res, main = r['built'], r['built']['reserves'], r['built']['main']
    uses = collections.Counter(s for w in range(built['W']) for s in main[w])
    out = {w: [s if res.passes_bridge(s) else None for s in main[w]] for w in r['nonbridge']}
    taken = set()
    while True:
        moved = False
        for w in r['nonbridge']:
            if None not in out[w]:
                continue
            i = out[w].index(None)
            for s in res.sequence:
                st = res.stations[s]
                if s in main[w] or s in taken or uses[s] >= 2:
                    continue
                if min(C.haversine(st['lon'], st['lat'], u['lon'], u['lat']) for u in r['units'][w]) < 100.0:
                    continue
                if not (res.passes_main(s) and res.passes_bridge(s)):
                    continue
                out[w][i] = s; taken.add(s); uses[s] += 1; moved = True
                break
        if not moved:
            return out


@pytest.mark.parametrize('domain', DOMAINS)
def test_the_rule_gives_the_same_reserves_when_written_again(R, domain):
    r = R[domain]
    assert {w: [x['station'] for x in r['sd'][w]] for w in r['nonbridge']} == separate_loop(r)


@pytest.mark.parametrize('domain', DOMAINS)
def test_every_same_date_reserve_qualifies(R, domain):
    r = R[domain]
    built, res, main = r['built'], r['built']['reserves'], r['built']['main']
    evaluation = {u['id'] for wu in r['units'] for u in wu}
    uses = collections.Counter(s for w in range(built['W']) for s in main[w])
    replacements = []
    for w in r['nonbridge']:
        sd = r['sd'][w]
        assert [x['slot'] for x in sd] == list(range(64)) and len({x['station'] for x in sd}) == 64
        for x in sd:
            assert res.passes_bridge(x['station']) and x['station'] not in evaluation and x['main_reserve'] == main[w][x['slot']]
            if x['role'] == 'main reserve':
                assert x['station'] == x['main_reserve']
            else:
                assert x['role'] == 'replacement' and not res.passes_bridge(x['main_reserve'])
                assert res.passes_main(x['station']) and x['station'] not in main[w] and P.far_enough(res, x['station'], r['units'][w])
                assert x['nearest_unit_km'] >= 100.0
                replacements.append(x['station'])
    assert len(replacements) == len(set(replacements)) > 0
    uses.update(replacements)
    assert max(uses.values()) <= E.MAX_USES


@pytest.mark.parametrize('domain', DOMAINS)
def test_a_bridge_world_through_the_call_of_e2_is_the_formal_world(R, domain):
    r = R[domain]
    built, man, w = r['built'], r['manifest'], r['bridge'][0]
    bridge = list(built['bridge']) + [[] for _ in range(built['W'] - len(built['bridge']))]
    with E.every_world_a_bridge_world(built):
        assert P.BRIDGE_WORLDS == V2.BRIDGE_WORLDS == built['W']
        blobs = P.world_blobs(dict(built, bridge=bridge), w)
    assert P.BRIDGE_WORLDS == V2.BRIDGE_WORLDS == 4
    key = f'world_{w + 1:02d}'
    assert sorted(blobs) == sorted(k for k in man['files'] if k.startswith(key + '/'))
    for rel, data in blobs.items():
        ref = (E.ROOT / r['spec']['worlds'] / rel).read_bytes()
        assert E.sha(ref) == man['files'][rel]
        assert E.same_arrays(E.npz_arrays(data), E.npz_arrays(ref)) if rel.endswith('.npz') else data == ref, rel


@pytest.mark.parametrize('domain', DOMAINS)
def test_files_of_the_world_with_most_replacements(R, domain):
    r = R[domain]
    w = max(r['nonbridge'], key=lambda w: sum(x['role'] == 'replacement' for x in r['sd'][w]))
    got, meta = E.world_files(r, w, r['sd'][w])
    assert P.BRIDGE_WORLDS == V2.BRIDGE_WORLDS == 4
    key, wdir = f'world_{w + 1:02d}', E.ROOT / r['spec']['worlds']
    names = {rel.split('/', 1)[1] for rel in got}
    assert names >= {'evaluation.npz', 'assignments.npz', 'world_metadata.json'} | {f'{p}/{n}' for p in E.SAME_DATE for n in ('train.npz', 'schedule.json')}
    assert names <= {'evaluation.npz', 'target_flags.npz', 'assignments.npz', 'world_metadata.json'} | {f'{p}/{n}' for p in E.SAME_DATE for n in ('train.npz', 'schedule.json')}
    assert got[f'{key}/evaluation.npz'] == (wdir / key / 'evaluation.npz').read_bytes()
    c_sd = E.npz_arrays(got[f'{key}/C_sd/train.npz'])['fragments']
    c = E.npz_arrays((wdir / key / 'C' / 'train.npz').read_bytes())['fragments']
    assert c_sd.shape == c.shape == (256, 144) and np.array_equal(c_sd[:192], c[:192]) and (c_sd[192:] != c[192:]).any(axis=1).all()
    masks = E.npz_arrays(got[f'{key}/assignments.npz'])
    z_sd = E.npz_arrays(got[f'{key}/Z_sd/train.npz'])['fragments']
    off = np.flatnonzero(masks['Z_sd'] == 0)
    assert np.array_equal(z_sd[192 + off], c_sd[192 + off]) and masks['Z_sd'].sum() == 32 and masks['Q_sd'].sum() == 16 and masks['C_sd'].sum() == 0
    assert meta['replaced_slots'] == sum(x['role'] == 'replacement' for x in r['sd'][w]) > 16
    assert meta['formal_files']['compared'] > 0 and set(meta['leak_checks']) == set(E.SAME_DATE)
    assert json.loads(got[f'{key}/world_metadata.json']) == json.loads(json.dumps(meta))


def test_arrays_are_compared_and_not_the_container():
    a = dict(x=np.arange(6, dtype=np.float32).reshape(2, 3), y=np.array([1, 2], dtype=np.int8))
    one, two = io.BytesIO(), io.BytesIO()
    np.savez(one, **a)
    with zipfile.ZipFile(two, 'w', zipfile.ZIP_DEFLATED) as z:        # other order, other compression
        for k in ('y', 'x'):
            buf = io.BytesIO(); np.save(buf, a[k]); z.writestr(k + '.npy', buf.getvalue())
    assert one.getvalue() != two.getvalue() and E.same_arrays(E.npz_arrays(one.getvalue()), E.npz_arrays(two.getvalue()))
    for other in (dict(a, x=a['x'].astype(np.float64)), dict(a, x=a['x'].reshape(3, 2)), dict(a, x=a['x'] + 1), dict(x=a['x']), dict(a, z=a['y'])):
        assert not E.same_arrays(a, other)


def findings(**kw):
    return dict(dict(world=5, world_key='world_05', policies={'Z_sd': {}}, unexpected=2, incomplete_exposure=False), **kw)


def test_a_failed_leak_check_is_judged_as_in_the_second_attempt(R, monkeypatch):
    r = R['usgs']
    w = r['nonbridge'][0]

    def fail(built, w_):
        raise RuntimeError(f'Leak check failed (Z_sd, world {w_ + 1})')
    monkeypatch.setattr(P, 'world_blobs', fail)
    monkeypatch.setattr(V2, 'leak_findings', lambda built, w_: findings())
    got, info = E.world_files(r, w, r['sd'][w])
    assert got is None and info['unexpected'] == 2 and info['same_date_reserves'] == r['sd'][w] and 'replaced_slots' in info
    assert P.BRIDGE_WORLDS == V2.BRIDGE_WORLDS == 4
    for bad, text in ((findings(incomplete_exposure=True), 'planned exposure'), (findings(unexpected=0), 'without a hit'),
                      (findings(policies={'Z': {}, 'Z_sd': {}}), 'main grid')):
        monkeypatch.setattr(V2, 'leak_findings', lambda built, w_, bad=bad: bad)
        with pytest.raises(RuntimeError, match=text):
            E.world_files(r, w, r['sd'][w])
        assert P.BRIDGE_WORLDS == V2.BRIDGE_WORLDS == 4

    def other(built, w_):
        raise RuntimeError('Fragments malformed')
    monkeypatch.setattr(P, 'world_blobs', other)
    with pytest.raises(RuntimeError, match='Fragments malformed'):
        E.world_files(r, w, r['sd'][w])


def test_the_domain_stops_below_eight_worlds(R, monkeypatch):
    monkeypatch.setattr(E, 'rebuild', lambda domain: R[domain])
    monkeypatch.setattr(E, 'world_files', lambda r, w, sd: (None, findings(world=w + 1, world_key=f'world_{w + 1:02d}')))
    with pytest.raises(RuntimeError, match='Fewer than 8 worlds'):
        E.build('ghcn')


def test_a_changed_formal_file_stops_the_world(R, monkeypatch):
    r = R['ghcn']
    w = r['nonbridge'][0]
    real = P.world_blobs

    def changed(built, w_):
        blobs = real(built, w_)
        rel = f'world_{w_ + 1:02d}/C/train.npz'
        buf = io.BytesIO(); np.savez(buf, fragments=E.npz_arrays(blobs[rel])['fragments'] + np.float32(1)); blobs[rel] = buf.getvalue()
        return blobs
    monkeypatch.setattr(P, 'world_blobs', changed)
    with pytest.raises(RuntimeError, match='Arrays differ from the formal build'):
        E.world_files(r, w, r['sd'][w])


def test_formal_and_draft_outputs(tmp_path):
    assert E.DESIGN_SHA is None or E.file_sha(E.DESIGN) == E.DESIGN_SHA
    if E.DESIGN_SHA is None:
        with pytest.raises(RuntimeError, match='frozen design'):
            E.main(['--domain', 'usgs', '--formal'])
    with pytest.raises(RuntimeError, match='outside the data folder'):
        E.main(['--domain', 'usgs', '--out', str(E.ROOT / 'data' / 'not_here')])
    (tmp_path / 'there').mkdir()
    with pytest.raises(RuntimeError, match='Output exists'):
        E.write(tmp_path / 'there', {}, {})
    man = E.write(tmp_path / 'new', {'world_05/a.txt': b'a'}, dict(status='built'))
    assert man['files'] == {'world_05/a.txt': E.sha(b'a')} and json.loads((tmp_path / 'new/manifest.json').read_text()) == man
