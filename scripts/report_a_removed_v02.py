"""Report of evaluation units removed by rule A, second attempt of the station domains: draft, not frozen.

As scripts/report_a_removed_v01.py (whose unit statistics are called unchanged), with the selected units taken from the
worlds that remain (worlds manifest of the second attempt) instead of the first 32W passed pairs; the units of a world
left out by the leak rule are summarised apart and compared with the selected units. The threshold for 'possibly
removed by reporting delay' is 45 days before the download day of the acquisition.
Usage: python3 report_a_removed_v02.py --domain {usgs,ghcn} --mode formal          (paths from the rules; written once)
       python3 report_a_removed_v02.py --domain D --shift DAYS --acq DIR --worlds DIR --download-day YYYY-MM-DD --out FILE
"""
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import argparse, hashlib, json, os, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import report_a_removed_v01 as R1      # frozen; unit_rows, summary and smd used unchanged
import acquire_usgs_v01 as U
import acquire_ghcn_v01 as G

SCRIPT_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
USGS_DOWNLOAD_DAY = '2026-11-20'       # Perth; the formal USGS acquisition of the first attempt, used unchanged
sha_file = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def report(domain, shift, acq, worlds_dir, download_day):
    acq, worlds_dir = Path(acq), Path(worlds_dir)
    design = json.loads((U.DESIGN if domain == 'usgs' else G.DESIGN).read_text())
    W, ev, avail, overall = U.rules(design, shift)
    passed = {p['order']: p for p in json.loads((acq / 'passed_pairs.json').read_text())}
    removed = json.loads((acq / 'a_removed_pairs.json').read_text())
    man = json.loads((worlds_dir / 'manifest.json').read_text())
    U.require(man.get('attempt') == 2 and man['domain'] == domain and man['shift_days'] == shift, 'Not the worlds of this domain and calendar in the second attempt')
    kept = sorted({u['screening_order'] for k in man['world_keys'] for u in json.loads((worlds_dir / k / 'world_metadata.json').read_text())['units']})
    left = sorted(p['order'] for e in man['excluded_worlds'] for p in e['pairs'])
    U.require(len(kept) == 32 * len(man['world_keys']) and not set(kept) & set(left), 'The worlds do not hold 32 pairs each, or share a pair with a world left out')
    selected = R1.unit_rows(domain, [passed[o] for o in kept], W, overall, 'selected')
    left_rows = R1.unit_rows(domain, [passed[o] for o in left], W, overall, 'left_out_world')
    rem = R1.unit_rows(domain, removed, W, overall, 'removed_pair')
    failed = [r for r in rem if r['failed_A']]
    siblings = [r for r in rem if not r['failed_A']]
    threshold = (date.fromisoformat(download_day) - timedelta(days=R1.DELAY_DAYS)).isoformat()
    delayed = [r for r in failed if r['first_missing'] >= threshold]
    s_sel, s_fail, s_left = R1.summary(selected), R1.summary(failed), R1.summary(left_rows)
    return dict(report='units removed by rule A (second attempt)', domain=domain, shift_days=shift, created_utc=datetime.now(timezone.utc).isoformat(),
                availability_window=list(avail), world_keys=man['world_keys'], worlds_left_out=[e['world_key'] for e in man['excluded_worlds']],
                worlds_manifest_sha256=sha_file(worlds_dir / 'manifest.json'), download_day=download_day, delayed_reporting_threshold=threshold,
                counts=dict(selected_units=len(selected), units_of_worlds_left_out=len(left_rows), removed_pairs=len(removed), units_failing_A=len(failed),
                            siblings_removed_with_them=len(siblings), possibly_reporting_delay=len(delayed)),
                selected=s_sel, failing_A=s_fail, siblings=R1.summary(siblings), worlds_left_out_units=s_left,
                standardized_mean_difference_failing_vs_selected=R1.smd(s_fail, s_sel),
                standardized_mean_difference_left_out_vs_selected=R1.smd(s_left, s_sel) if left_rows else None,
                units_failing_A=[{k: r[k] for k in ('station', 'pair', 'order', 'missing_dates', 'first_missing')} for r in failed],
                script_sha256=SCRIPT_SHA, frozen_statistics_script_sha256=R1.SCRIPT_SHA)


def formal(domain, root=ROOT):
    import station_second_attempt_v01 as SA
    root = Path(root)
    SA.start_state(root)
    spec = SA.SPEC[domain]
    acq, out = root / spec['acquisition'], root / spec['a_report']
    day = USGS_DOWNLOAD_DAY if domain == 'usgs' else json.loads((acq / 'acquisition_report.json').read_text())['download_day_perth']
    r = report(domain, spec['shift'], acq, root / spec['worlds'], day)
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, 'w') as f:
        f.write(json.dumps(r, indent=1) + '\n')
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--domain', required=True, choices=('usgs', 'ghcn'))
    ap.add_argument('--mode', choices=('formal',))
    ap.add_argument('--shift', type=int); ap.add_argument('--acq', type=Path); ap.add_argument('--worlds', type=Path)
    ap.add_argument('--download-day'); ap.add_argument('--out', type=Path)
    a = ap.parse_args(argv)
    if a.mode == 'formal':
        U.require(a.shift is None and a.acq is None and a.worlds is None and a.out is None, 'The formal mode takes its paths from the rules')
        r = formal(a.domain)
    else:
        r = report(a.domain, a.shift, a.acq, a.worlds, a.download_day)
        a.out.write_text(json.dumps(r, indent=1) + '\n')
    print(json.dumps(dict(r['counts'], smd=r['standardized_mean_difference_failing_vs_selected'], smd_left_out=r['standardized_mean_difference_left_out_vs_selected']), indent=1))


if __name__ == '__main__':
    main()
