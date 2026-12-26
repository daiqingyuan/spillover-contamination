"""Invariance test of the station selection on the path of the second attempt (GHCN, static files): draft, not frozen.

The test of scripts/invariance_test_station_v01.py (designs, invariance_test) for the path of branch S: the values come
from an index of the NCEI by_year files (scripts/ghcn_static_source_v01.py), the calendar is the registered one moved by
a given number of days, the candidate pairs are fixed, the screening is the loop of the frozen acquire()
(acquire_ghcn_v02.screen_pairs) and the construction the frozen one with the shift as a parameter
(prepare_station_worlds_v02.construct). Offline: nothing is requested, a value that the index does not hold is a missing
record as in the service.

Every value and every QFLAG dated after the screening cutoff of the calendar (2026-04-30 moved by the shift), and every
MFLAG and SFLAG anywhere, are replaced at random in the answers of the static client while the positions of missing
records are kept (the transform of the frozen test, invariance_test_station_v01.ghcn_transform, on the same response
format). Screening and world construction run on the unperturbed and on the perturbed answers; the screening decisions,
the passed pairs, the world count and its history, the strata boundaries, the worlds, the main reserves and the bridge
reserves must be identical (compare of the frozen test). A negative control removes one record before the cutoff of the
first selected pair and must change the selection.

The three runs are separate invocations (--part base, perturbed, negative), each writing its summary to the work folder;
--finish compares them and writes the report once.
  python3 invariance_test_station_v02.py --index DIR --candidates FILE --shift DAYS --work DIR --part PART
  python3 invariance_test_station_v02.py --index DIR --candidates FILE --shift DAYS --work DIR --finish --out REPORT.json
      a check on other files (the 2018-2020 files with the calendar of the rehearsal)
  python3 invariance_test_station_v02.py --formal --part PART        python3 invariance_test_station_v02.py --formal --finish
      branch S: the formal index, the fixed candidate file and the shift of the rules, after the screening and before the
      admission; the baseline must equal the formal screening outputs; the report is written once to
      data/domains_v02/ghcn/invariance_v02.json, and the admission of GHCN requires it to say invariant.
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, hashlib, json, os, sys, tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import tpami_domain_common_v01 as C
import acquire_usgs_v01 as U
import acquire_ghcn_v02 as AQ
import ghcn_static_source_v01 as S
import invariance_test_station_v01 as I1      # frozen test: transform, compare, PERTURB_KEY
import prepare_station_worlds_v02 as V
import station_second_attempt_v01 as SA

PARTS = ('base', 'perturbed', 'negative')
CUTOFF, DROP_DAY = '2026-04-30', '2025-03-03'      # registered screening cutoff; a day inside the first full-record window of S1 (as the frozen test)
FORMAL_REPORT = 'data/domains_v02/ghcn/invariance_v02.json'
FORMAL_WORK = 'data/domains_v02/ghcn/invariance_work'
require = SA.require
sha = lambda b: hashlib.sha256(b).hexdigest()


class Transformed:
    """The static client with its answers transformed; counts the answers."""

    def __init__(self, index_dir, transform=None):
        self.inner = S.StaticClient(S.StaticValues(Path(index_dir)), files=None, fetch_error=U.FetchError)
        self.transform, self.answered = transform, 0

    def get(self, url, validate=None):
        body = self.inner.get(url, validate)
        self.answered += 1
        return self.transform(url, body) if self.transform else body


def run(design, shift, index_dir, candidates, transform=None):
    """Screening and world construction on the given answers; the selection summary of the frozen test."""
    client = Transformed(index_dir, transform)
    W, ev, avail, deg_window = U.rules(design, shift)
    pairs = [(p['pair'][0], p['pair'][1], p['distance_km'], p['tier']) for p in candidates['pairs']]
    log, passed, _ = AQ.screen_pairs(client, pairs, W, ev, avail, deg_window)
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        for name, value in (('candidates.json', candidates), ('screening_log.json', log), ('passed_pairs.json', passed)):
            (t / name).write_text(json.dumps(value))
        try:
            built = V.construct(design, shift, t, client, 'ghcn')
        except RuntimeError as e:
            if str(e) != V.STOP_FILL:
                raise
            built = dict(W=0, history=[], cuts=None, worlds=[], main=[], bridge=[])          # fewer than 8 worlds: nothing constructed
    decisions = [dict({k: r.get(k) for k in ('order', 'pair', 'passed', 'degenerate', 'copied', 'fetched_after_stop')},
                      **{m: ({k: v for k, v in r[m].items()} if isinstance(r.get(m), dict) else None) for m in ('member_0', 'member_1')})
                 for r in log]
    return dict(decisions=decisions, passed=[(p['order'], p['pair']) for p in passed], W=built['W'], history=built['history'],
                cuts=built['cuts'], worlds=[[(p['pair'], p['stratum']) for p in wp] for wp in built['worlds']],
                main=built['main'], bridge=built['bridge'], requests=client.answered,
                screening_log_sha256=sha((json.dumps(log) + '\n').encode()), passed_pairs_sha256=sha((json.dumps(passed) + '\n').encode()))


def part(name, design, shift, index_dir, candidates, work):
    """One of the three runs; its summary is written to the work folder once."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    out = work / f'{name}.json'
    require(not out.exists(), f'The run {name} exists in the work folder')
    cutoff = C.shift_date(CUTOFF, shift)
    if name == 'base':
        res = run(design, shift, index_dir, candidates)
    elif name == 'perturbed':
        res = run(design, shift, index_dir, candidates, I1.ghcn_transform(cutoff, C.rng(design['master_seed'], I1.PERTURB_KEY, 1)))
    else:
        base = json.loads((work / 'base.json').read_text())
        require(base['passed'], 'No pair passed in the baseline: there is no selected pair to remove a record from')
        drop = (base['passed'][0][1][0], C.shift_date(DROP_DAY, shift))
        res = dict(run(design, shift, index_dir, candidates, I1.ghcn_transform(cutoff, C.rng(design['master_seed'], I1.PERTURB_KEY, 2), drop=drop)),
                   dropped_record=list(drop))
    out.write_text(json.dumps(res) + '\n')
    return res


def finish(design_bytes, shift, work, extra=None):
    """The report from the three summaries of the work folder."""
    work = Path(work)
    runs = {name: json.loads((work / f'{name}.json').read_text()) for name in PARTS}
    base, pert, neg = runs['base'], runs['perturbed'], runs['negative']
    same, neg_same = I1.compare(base, pert), I1.compare(base, neg)
    return dict(test='station selection invariance, path of the second attempt (static files, shifted calendar)', domain='ghcn',
                created_utc=datetime.now(timezone.utc).isoformat(), shift_days=shift, cutoff=C.shift_date(CUTOFF, shift),
                perturbed='every value and QFLAG after the cutoff; MFLAG and SFLAG everywhere',
                baseline_requests=base['requests'], perturbed_requests=pert['requests'], identical=same, invariant=all(same.values()),
                negative_control=dict(dropped_record=neg['dropped_record'], identical=neg_same, selection_changed=not all(neg_same.values())),
                worlds=base['W'], strata_upper_bounds=base['cuts'], passed_pairs=len(base['passed']),
                baseline_screening_log_sha256=base['screening_log_sha256'], baseline_passed_pairs_sha256=base['passed_pairs_sha256'],
                script_sha256=sha(Path(__file__).read_bytes()), frozen_test_sha256=sha(Path(I1.__file__).read_bytes()),
                design_sha256=sha(design_bytes), environment=SA.environment(), **(extra or {}))


def formal_inputs(root):
    """Branch S: the formal index, the fixed candidate file, the shift of the rules; the screening must exist."""
    root = Path(root)
    SA.start_state(root)
    spec = SA.SPEC['ghcn']
    acq = root / spec['acquisition']
    require((acq / 'acquisition_report.json').is_file(), 'The formal screening of branch S has not been written')
    report = json.loads((acq / 'acquisition_report.json').read_text())
    index = root / spec['index']
    require(report['index_record_sha256'] == SA.file_sha(index / 'INDEX_RECORD.json') and report['shift_days'] == spec['shift'],
            'The acquisition report names another index or shift')
    _, client_record = AQ.static_client(root)                 # the index equals its record
    cpath, candidates = AQ.candidates_of_first_attempt(root)
    design_bytes = (root / spec['design']).read_bytes()
    return spec, acq, report, index, candidates, design_bytes


def formal_part(name, root=ROOT):
    spec, acq, report, index, candidates, design_bytes = formal_inputs(root)
    require(not (Path(root) / FORMAL_REPORT).exists(), 'The invariance report of branch S exists')
    return part(name, json.loads(design_bytes), spec['shift'], index, candidates, Path(root) / FORMAL_WORK)


def formal_finish(root=ROOT):
    root = Path(root)
    spec, acq, report, index, candidates, design_bytes = formal_inputs(root)
    rep = finish(design_bytes, spec['shift'], root / FORMAL_WORK,
                 extra=dict(record_id='ghcn_invariance_v02', acquisition_report_sha256=SA.file_sha(acq / 'acquisition_report.json'),
                            index_record_sha256=report['index_record_sha256'], start_record_sha256=SA.file_sha(root / SA.START_RECORD)))
    rep['baseline_equals_the_formal_screening'] = (rep['baseline_screening_log_sha256'] == report['outputs']['screening_log.json']
                                                   and rep['baseline_passed_pairs_sha256'] == report['outputs']['passed_pairs.json'])
    require(rep['baseline_equals_the_formal_screening'], 'The baseline of the invariance test differs from the formal screening outputs')
    fd = os.open(root / FORMAL_REPORT, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, 'w') as f:
        f.write(json.dumps(rep, indent=1) + '\n')
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--formal', action='store_true')
    ap.add_argument('--index', type=Path)
    ap.add_argument('--candidates', type=Path)
    ap.add_argument('--shift', type=int)
    ap.add_argument('--work', type=Path)
    ap.add_argument('--part', choices=PARTS)
    ap.add_argument('--finish', action='store_true')
    ap.add_argument('--out', type=Path)
    a = ap.parse_args(argv)
    require((a.part is None) != (not a.finish), 'Give either --part or --finish')
    if a.formal:
        require(a.index is None and a.candidates is None and a.shift is None and a.work is None and a.out is None,
                'The formal test takes its inputs from the rules')
        res = formal_finish() if a.finish else formal_part(a.part)
    else:
        require(None not in (a.index, a.candidates, a.shift, a.work) and (a.out is not None) == a.finish, '--index, --candidates, --shift and --work are required; --out with --finish')
        require(ROOT / 'data/domains_v02' not in a.work.resolve().parents, 'A check on other files does not write into the data of the second attempt')
        design_bytes = (ROOT / SA.SPEC['ghcn']['design']).read_bytes()
        if a.finish:
            res = finish(design_bytes, a.shift, a.work, extra=dict(index=str(a.index), candidates_sha256=sha(a.candidates.read_bytes())))
            with open(a.out, 'x') as f:
                f.write(json.dumps(res, indent=1) + '\n')
        else:
            res = part(a.part, json.loads(design_bytes), a.shift, a.index, json.loads(a.candidates.read_text()), a.work)
    keys = ('invariant', 'identical', 'negative_control', 'worlds', 'passed_pairs', 'cutoff') if a.finish else ('W', 'requests')
    print(json.dumps({k: res.get(k) for k in keys} if a.finish else dict(W=res['W'], passed=len(res['passed']), requests=res['requests']), indent=1))


if __name__ == '__main__':
    main()
