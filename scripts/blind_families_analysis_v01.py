#!/usr/bin/env python3
"""Two-stage analysis of the station blind test of new model families (protocol/blind_families_design_v01.json, analysis
and judgement; protocol/BLIND_FAMILIES_DESIGN_v01_zh.md, sections 7 to 9).

stage1   Reads the world files, the job records and the predictions of the exposed policies only. For every pair of new
         families and every design it computes the gap after deletion in each world, its mean and 95% t interval over
         worlds, the tolerance, and the declarations of the plain interval and of the range margin (set S1). Writes
         STAGE1_DECLARATIONS.json and seals it (STAGE1_SEAL.json: SHA-256 and time). No prediction of control C is
         opened: the reader refuses that policy in this stage, and every file read is listed with its SHA-256.
stage2   Requires the sealed stage-1 file unchanged. Opens the predictions of control C, computes clean gaps and
         spillovers, the comparisons with one model exposed (S2) and the comparisons of a new family with a calibration
         family (S3, reported only), scores every declaration and applies the three registered lines to S1 and to S2.
replay   Runs the same code on the four calibration families' stored records and compares every quantity with
         evidence/model_comparison_v03/STATION_PAIRS.csv and STATION_MODELS.csv (written by scripts/model_comparison_v03.py).

Quantities (as scripts/model_comparison_v03.py, whose stratified mean and t interval are imported): a unit's loss is its
mean absolute error over the 16 forecast steps of the pre period divided by the unit's fixed scale; a world's value is the
mean over strata of the within-stratum means on the retained units of a design. Retained units: the units the design's
policy leaves unexposed (T: on the strata that hold its exposed units; Z+Zc: every unit, each taken from the half of the
complementary pair Z, Z_complement that leaves it unexposed).

Rules: an interval [l, u] has tolerance max(0, l, -u). The plain interval declares a winner when the tolerance is above 0,
the range margin when it is above the margin of the cell (B_unk when both models are exposed, B_t when one is clean);
the direction is the sign of the mean gap (a lower loss wins). Worlds: a world counts for a family when its eight
training jobs passed; a pair is judged in a domain on the worlds that count for both, when there are at least 8.

The formal stages read the families from the selection record of the pilot analysis, which must name the frozen design,
and require this script and the margins to be those of the freeze record. Every session of the selected families (family,
domain, world group) must have either the record of a passed verification
(evidence/blind_families_v01/sessions/<session>_verification.json) or a dated record that leaves it out
(<session>_left_out.json); only verified run copies are read, and the worlds of a session left out are missing for its
family. Stage 2 uses the worlds that stage 1 used. Counts are given for the two domains together (the registered lines)
and for each domain (descriptive); a verdict is given when comparisons of at least three new families are judged.

Standard library and numpy.
    python3 -I -B scripts/blind_families_analysis_v01.py stage1
    python3 -I -B scripts/blind_families_analysis_v01.py stage2
    python3 -I -B scripts/blind_families_analysis_v01.py replay --out DIR
"""
import argparse
import csv
import glob
import hashlib
import itertools
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import model_comparison_v03 as MC          # smean and t_interval of the frozen comparison; nothing else is used

MARGINS = 'evidence/blind_families_v01/BLIND_MARGINS_v01.json'
MARGINS_SHA256 = '5f4a12fc4efe6dfb77b21c9a9f6a3da40f945e28c676a6c6b10d58a20369809f'
SELECTION = 'protocol/blind_families_selection_v01.json'
DESIGN = 'protocol/blind_families_design_v01.json'
DESIGN_SHA256 = 'a8e6f0ad3b8125d64a751d8670f51ee02ba9c5765d42c7d8f8655c1d0c384b68'   # frozen design (protocol/blind_families_freeze_record_v01.json)
SESSIONS = 'evidence/blind_families_v01/sessions'
VERIFIED = 'passed_session_export_verification'
LEFT_OUT = 'left_out_of_the_analysis'
FREEZE_RECORD = 'protocol/blind_families_freeze_record_v01.json'
MIN_FAMILIES = 3                  # a verdict needs judged comparisons of at least this many new families
GROUP_SIZE = 8                    # world_01..08 form session group a, world_09..16 group b (scripts/run_tpami_domain_v01.py)
OUT = 'evidence/blind_families_v01/analysis'
DOMAINS = ['ghcn', 'usgs']
DESIGNS = ['Z+Zc', 'R', 'Q', 'L', 'S', 'T']
EXPOSED = ['Z', 'Z_complement', 'R', 'Q', 'L', 'S', 'T']
CONTROL = 'C'
TRAINED = [CONTROL] + EXPOSED
CALIBRATION = ['chronos2', 'moirai2', 'timesfm25', 'tirex']
MIN_WORLDS = 8
LINES = dict(coverage_at_least=0.85, opposite_share_at_most=0.05, declaration_rate_at_least=0.20)
RUNS = {'new': 'evidence/blind_families_v01/run_copies/blind_families_{fam}_{dom}_*/out/jobs/train_{fam}_{dom}_{world}_{pol}',
        'calibration': 'evidence/tpami_domain_v01/run_copies/tpami_domain_{fam}_{dom}_*/out/jobs/train_{fam}_{dom}_{world}_{pol}'}
FROZEN_PINS = {'scripts/model_comparison_v03.py': 'f327411f7b6621d5040731680691d5068c955e1b3124c94850b58d7f40a2bed6'}   # the frozen comparison module, by SHA-256


def require(ok, msg):
    if not ok:
        raise SystemExit('refused: ' + msg)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    require(not path.exists(), f'{path} exists already')
    path.write_text(json.dumps(value, indent=1, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def write_csv(path, rows):
    require(not Path(path).exists(), f'{path} exists already')
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})


class World:
    """Evaluation targets, scales, strata and exposure masks of one world; every file checked against the manifest."""

    def __init__(self, reader, dom, name):
        wdir = ROOT / f'data/domains_v02/{dom}/worlds'
        man = reader.manifest(dom)
        for part in ('world_metadata.json', 'evaluation.npz', 'assignments.npz'):
            got = reader.note(wdir / name / part)
            require(got == man['files'][f'{name}/{part}'], f'{dom}/{name}/{part} differs from the worlds manifest')
        units = json.loads((wdir / name / 'world_metadata.json').read_text())['units']
        self.strata = np.array([u['stratum'] for u in units])
        with np.load(wdir / name / 'evaluation.npz', allow_pickle=False) as z:
            self.target = z['pre_target'].astype(np.float64)
            self.scale = z['scale_lag7_fixed_pre_context'].astype(np.float64)
        with np.load(wdir / name / 'assignments.npz', allow_pickle=False) as z:
            self.masks = {k: z[k].astype(bool) for k in z.files}
        n = len(units)
        require(self.target.shape[0] == n == self.scale.shape[0] and all(self.masks[p].shape == (n,) for p in EXPOSED),
                f'{dom}/{name}: malformed world files')
        require(bool((self.masks['Z'] ^ self.masks['Z_complement']).all()), f'{dom}/{name}: Z and Z_complement are not complementary')

    def retained(self, design):
        ones = np.ones(len(self.strata), bool)
        if design == 'Z+Zc':
            return ones
        scope = np.isin(self.strata, np.unique(self.strata[self.masks['T']])) if design == 'T' else ones
        return ~self.masks[design] & scope


class Reader:
    """Access to the stored records. With allow_control False the predictions of control C cannot be opened."""

    def __init__(self, kinds, allow_control):
        self.kinds, self.allow_control = dict(kinds), bool(allow_control)
        self.files, self._man, self._worlds, self._loss, self._verified = {}, {}, {}, {}, None

    def note(self, path):
        rel = Path(path).relative_to(ROOT).as_posix()      # every path is built from ROOT
        if rel not in self.files:
            self.files[rel] = sha256(path)
        return self.files[rel]

    def manifest(self, dom):
        if dom not in self._man:
            path = ROOT / f'data/domains_v02/{dom}/worlds/manifest.json'
            self.note(path)
            self._man[dom] = json.loads(path.read_text())
        return self._man[dom]

    def world_names(self, dom):
        man = self.manifest(dom)
        names = man.get('world_keys') or [f'world_{i:02d}' for i in range(1, int(man['worlds']) + 1)]
        require(len(names) == int(man['worlds']), f'{dom}: world list differs from the manifest')
        return list(names)

    def world(self, dom, name):
        if (dom, name) not in self._worlds:
            self._worlds[(dom, name)] = World(self, dom, name)
        return self._worlds[(dom, name)]

    def verified_runs(self):
        """The run copies of formal sessions of the new families that passed the session verification under the frozen design."""
        if self._verified is None:
            self._verified = {}
            for path in sorted((ROOT / SESSIONS).glob('*_verification.json')):
                rec = json.loads(path.read_text())
                if rec.get('status') == VERIFIED and rec.get('domain') in DOMAINS and rec.get('design_sha256') == DESIGN_SHA256:
                    self.note(path)
                    self._verified[rec['run_id']] = rec['session']
        return self._verified

    def account_sessions(self, families):
        """Formal stages: every session of the given families has a passed verification record or a record that leaves it out."""
        expected = set()
        for dom in DOMAINS:
            numbers = [int(n.split('_')[1]) for n in self.world_names(dom)]
            groups = ['a'] if len(numbers) <= GROUP_SIZE else [g for g, hit in (('a', any(n <= GROUP_SIZE for n in numbers)), ('b', any(n > GROUP_SIZE for n in numbers))) if hit]
            expected |= {f'{f}_{dom}_{g}' for f in families for g in groups}
        passed = set(self.verified_runs().values())
        left = {}
        for path in sorted((ROOT / SESSIONS).glob('*_left_out.json')):
            rec = json.loads(path.read_text())
            require(rec.get('status') == LEFT_OUT and rec.get('design_sha256') == DESIGN_SHA256 and path.name == rec.get('session', '') + '_left_out.json',
                    f'{path.name} is not a record that leaves a session out under the frozen design')
            self.note(path)
            left[rec['session']] = rec['reason']
        require(not set(left) & passed, 'a session is both verified and left out: ' + ', '.join(sorted(set(left) & passed)))
        missing = sorted(expected - passed - set(left))
        require(not missing, 'sessions with neither a passed verification record nor a record that leaves them out: ' + ', '.join(missing))
        return dict(expected=sorted(expected), verified=sorted(expected & passed), left_out={s: left[s] for s in sorted(set(left) & expected)})

    def job_dir(self, fam, dom, world, pol):
        hits = sorted(glob.glob(str(ROOT / RUNS[self.kinds[fam]].format(fam=fam, dom=dom, world=world, pol=pol))))
        require(len(hits) <= 1, f'more than one record of {fam} {dom} {world} {pol}')
        if hits and self.kinds[fam] == 'new':
            require(Path(hits[0]).parents[2].name in self.verified_runs(), f'the session of {fam} {dom} {world} has no passed verification record')
        return Path(hits[0]) if hits else None

    def status(self, fam, dom, world, pol):
        d = self.job_dir(fam, dom, world, pol)
        if d is None or not (d / 'result.json').is_file():
            return 'missing'
        self.note(d / 'result.json')
        rec = json.loads((d / 'result.json').read_text())
        require(rec['job']['family'] == fam and rec['job']['world'] == world and rec['job']['policy'] == pol
                and rec['worlds_manifest_sha256'] == self.files[f'data/domains_v02/{dom}/worlds/manifest.json']
                and rec.get('worlds_mode') == 'formal' and rec.get('test_mode', False) is False,
                f'record of {fam} {dom} {world} {pol} is not a formal job on these worlds')
        return rec['status']

    def complete_worlds(self, fam, dom):
        self.manifest(dom)
        return [w for w in self.world_names(dom) if all(self.status(fam, dom, w, p) == 'passed' for p in TRAINED)]

    def loss(self, fam, dom, world, pol):
        """Scaled MAE of each unit, pre period, for the model of one family trained under one policy."""
        require(pol in TRAINED and (pol != CONTROL or self.allow_control), f'the predictions of policy {pol} are not opened in this stage')
        key = (fam, dom, world, pol)
        if key not in self._loss:
            d = self.job_dir(fam, dom, world, pol)
            require(d is not None, f'no record of {fam} {dom} {world} {pol}')
            rec = json.loads((d / 'result.json').read_text())
            got = self.note(d / 'predictions.npz')
            require(rec['status'] == 'passed' and rec['predictions']['file_sha256'] == got, f'predictions of {fam} {dom} {world} {pol} differ from their record')
            w = self.world(dom, world)
            with np.load(d / 'predictions.npz', allow_pickle=False) as z:
                med = z['median'].astype(np.float64)[0]
            require(med.shape == w.target.shape and bool(np.isfinite(med).all()), f'malformed predictions of {fam} {dom} {world} {pol}')
            self._loss[key] = np.abs(med - w.target).mean(axis=1) / w.scale
        return self._loss[key]

    def exposed_retained(self, fam, dom, world, design):
        w = self.world(dom, world)
        if design == 'Z+Zc':
            mz = w.masks['Z']
            e = np.where(mz, self.loss(fam, dom, world, 'Z_complement'), self.loss(fam, dom, world, 'Z'))
        else:
            e = self.loss(fam, dom, world, design)
        return MC.smean(e, w.retained(design), w.strata)

    def clean_retained(self, fam, dom, world, design):
        w = self.world(dom, world)
        return MC.smean(self.loss(fam, dom, world, CONTROL), w.retained(design), w.strata)

    def digest(self):
        return hashlib.sha256(''.join(f'{p}\t{s}\n' for p, s in sorted(self.files.items())).encode()).hexdigest()


def margins():
    path = ROOT / MARGINS
    require(sha256(path) == MARGINS_SHA256, 'the margins file is not the frozen one')
    cells = json.loads(path.read_text())['cells']
    out = {(c['domain'], c['design']): c for c in cells}
    require(sorted(out) == sorted((d, s) for d in DOMAINS for s in DESIGNS), 'margins table does not cover the twelve cells')
    return out


def check_frozen():
    for rel, digest in FROZEN_PINS.items():
        require(digest is None or sha256(ROOT / rel) == digest, f'{rel} differs from the pinned version')


def tolerance(iv):
    return max(0.0, iv[0], -iv[1])


def gap_row(x, margin):
    """Mean, t interval, tolerance and declarations of a gap observed in each world (x: one value per world)."""
    x = np.asarray(x, dtype=np.float64)
    iv = MC.t_interval(x)
    tol = tolerance(iv)
    g = float(x.mean())
    return dict(gap=g, interval=iv, tolerance=tol, margin=margin, plain_declares=bool(tol > 0.0), margin_declares=bool(tol > margin),
                lower_loss='A' if g < 0 else ('B' if g > 0 else 'none'))


def pair_worlds(complete, a, b, dom):
    return [w for w in complete[(a, dom)] if w in set(complete[(b, dom)])]


def stage1_rows(reader, families, M):
    """Set S1: both models exposed, every pair of the given families, every design, each domain."""
    complete = {(f, d): reader.complete_worlds(f, d) for f in families for d in DOMAINS}
    rows = []
    for dom in DOMAINS:
        for design in DESIGNS:
            for a, b in itertools.combinations(families, 2):
                worlds = pair_worlds(complete, a, b, dom)
                row = dict(set='S1', domain=dom, design=design, A=a, B=b, worlds=len(worlds), world_names=worlds,
                           judged=len(worlds) >= MIN_WORLDS)
                if row['judged']:
                    x = [reader.exposed_retained(a, dom, w, design) - reader.exposed_retained(b, dom, w, design) for w in worlds]
                    row.update(gap_by_world=[float(v) for v in x], **gap_row(x, M[(dom, design)]['B_unk']))
                rows.append(row)
    return rows, {f'{f}/{d}': complete[(f, d)] for f in families for d in DOMAINS}


def score(row, c, c_iv):
    """Scores of one declared-or-not comparison against the clean gap c (point estimate) and its t interval."""
    l, u, b, g = row['interval'][0], row['interval'][1], row['margin'], row['gap']
    opposite = bool(g * c < 0)
    clear = bool(c_iv[0] > 0 or c_iv[1] < 0)
    return dict(clean_gap=c, clean_gap_interval=c_iv, clean_gap_clear=clear,
                plain_covers=bool(l <= c <= u), margin_covers=bool(l - b <= c <= u + b),
                plain_opposite=bool(row['plain_declares'] and opposite), margin_opposite=bool(row['margin_declares'] and opposite),
                plain_clear_reversal=bool(row['plain_declares'] and opposite and clear),
                margin_clear_reversal=bool(row['margin_declares'] and opposite and clear))


def tally(rows, new):
    """Counts and the three registered lines for the plain interval and for the range margin. All rates are over the judged
    comparisons. new: the families under test; a verdict is given when judged comparisons involve at least MIN_FAMILIES of them."""
    judged = [r for r in rows if r['judged']]
    n = len(judged)
    fams = sorted({x for r in judged for x in (r['A'], r['B']) if x in new})
    out = dict(comparisons=len(rows), judged=n, not_judged=len(rows) - n, new_families_judged=fams)
    for rule in ('plain', 'margin'):
        d = sum(r[rule + '_declares'] for r in judged)
        cov = sum(r[rule + '_covers'] for r in judged)
        opp = sum(r[rule + '_opposite'] for r in judged)
        res = dict(declared=d, declaration_rate=(d / n if n else None), covered=cov, coverage=(cov / n if n else None),
                   opposite=opp, opposite_allowed=int(math.floor(LINES['opposite_share_at_most'] * d)),
                   clear_reversals=sum(r[rule + '_clear_reversal'] for r in judged))
        if n:
            ok_cov = res['coverage'] >= LINES['coverage_at_least']
            ok_opp = opp <= res['opposite_allowed']
            ok_rate = res['declaration_rate'] >= LINES['declaration_rate_at_least']
            verdict = ('reliable_and_usable' if ok_rate else 'reliable_but_too_conservative') if ok_cov and ok_opp else 'unreliable'
            res.update(line_coverage=bool(ok_cov), line_opposite=bool(ok_opp), line_declaration_rate=bool(ok_rate),
                       verdict=verdict if len(fams) >= MIN_FAMILIES else 'not_given_fewer_than_three_new_families')
        out[rule] = res
    in_range = sum(r['in_range'] for r in judged)
    out.update(in_range=in_range, outside_range=n - in_range, outside_range_share=((n - in_range) / n if n else None))
    return out


def stage2_tables(reader, families, calibration, M, s1_rows):
    complete = {(f, d): reader.complete_worlds(f, d) for f in list(families) + list(calibration) for d in DOMAINS}
    er = lambda f, d, w, s: reader.exposed_retained(f, d, w, s)
    cr = lambda f, d, w, s: reader.clean_retained(f, d, w, s)
    fam_rows = []
    for dom in DOMAINS:
        for design in DESIGNS:
            cell = M[(dom, design)]
            for f in list(families) + list(calibration):
                worlds = complete[(f, dom)]
                if len(worlds) < MIN_WORLDS:
                    continue
                s = np.array([er(f, dom, w, design) - cr(f, dom, w, design) for w in worlds])
                iv = MC.t_interval(s)
                if f in families:
                    fam_rows.append(dict(domain=dom, design=design, family=f, worlds=len(worlds), spillover=float(s.mean()), spillover_interval=iv,
                                         exposed_retained=float(np.mean([er(f, dom, w, design) for w in worlds])),
                                         clean_retained=float(np.mean([cr(f, dom, w, design) for w in worlds])),
                                         r_minus=cell['r_minus'], r_plus=cell['r_plus'],
                                         point_in_range=bool(cell['r_minus'] <= s.mean() <= cell['r_plus']),
                                         interval_meets_range=bool(iv[0] <= cell['r_plus'] and iv[1] >= cell['r_minus']),
                                         abs_spillover_within_B_t=bool(abs(s.mean()) <= cell['B_t'])))
    s1 = []
    for r in s1_rows:
        row = {k: v for k, v in r.items() if k != 'gap_by_world'}
        if r['judged']:
            a, b, dom, design, worlds = r['A'], r['B'], r['domain'], r['design'], r['world_names']
            x = [er(a, dom, w, design) - er(b, dom, w, design) for w in worlds]
            require([float(v) for v in x] == r['gap_by_world'], f'stage 1 values of {dom} {design} {a} {b} are not reproduced')
            c = np.array([cr(a, dom, w, design) - cr(b, dom, w, design) for w in worlds])
            sa = float(np.mean([er(a, dom, w, design) - cr(a, dom, w, design) for w in worlds]))
            sb = float(np.mean([er(b, dom, w, design) - cr(b, dom, w, design) for w in worlds]))
            row.update(score(r, float(c.mean()), MC.t_interval(c)), spillover_A=sa, spillover_B=sb,
                       differential_spillover=sa - sb, in_range=bool(abs(sa - sb) <= r['margin']))
        s1.append(row)

    def one_exposed(first, second, label, both_exposed_margin):
        rows = []
        for dom in DOMAINS:
            for design in DESIGNS:
                cell = M[(dom, design)]
                for a in first:
                    for b in second:
                        if a == b:
                            continue
                        worlds = pair_worlds(complete, a, b, dom)
                        row = dict(set=label, domain=dom, design=design, A=a, B=b, worlds=len(worlds), judged=len(worlds) >= MIN_WORLDS)
                        if row['judged']:
                            if both_exposed_margin:
                                x = [er(a, dom, w, design) - er(b, dom, w, design) for w in worlds]
                                row.update(gap_row(x, cell['B_unk']))
                            else:
                                x = [er(a, dom, w, design) - cr(b, dom, w, design) for w in worlds]
                                row.update(gap_row(x, cell['B_t']))
                            c = np.array([cr(a, dom, w, design) - cr(b, dom, w, design) for w in worlds])
                            sa = float(np.mean([er(a, dom, w, design) - cr(a, dom, w, design) for w in worlds]))
                            row.update(score(row, float(c.mean()), MC.t_interval(c)), spillover_A=sa)
                            if both_exposed_margin:
                                sb = float(np.mean([er(b, dom, w, design) - cr(b, dom, w, design) for w in worlds]))
                                row.update(spillover_B=sb, differential_spillover=sa - sb, in_range=bool(abs(sa - sb) <= cell['B_unk']))
                            else:
                                row.update(in_range=bool(abs(sa) <= cell['B_t']))
                        rows.append(row)
        return rows
    s2 = one_exposed(families, families, 'S2', False)                 # A exposed, B clean; ordered pairs
    s3 = one_exposed(families, calibration, 'S3', True)               # new family and calibration family, both exposed
    return s1, s2, s3, fam_rows, {f'{f}/{d}': complete[(f, d)] for (f, d) in complete}


def selection():
    path = ROOT / SELECTION
    require(path.is_file(), f'{SELECTION} does not exist: the families are selected by the learning-rate pilot first')
    rec = json.loads(path.read_text())
    fams = [f['family'] for f in rec['selected']]
    require(rec.get('status') == 'selected' and 3 <= len(fams) <= 4 and len(set(fams)) == len(fams) and not set(fams) & set(CALIBRATION),
            'the selection record does not name three or four new families')
    require(DESIGN_SHA256 is not None and sha256(ROOT / DESIGN) == DESIGN_SHA256 and rec.get('design_sha256') == DESIGN_SHA256,
            'the design file or the selection record is not that of the frozen design')
    return fams, sha256(path)


def header(stage, reader, extra):
    return dict(id='blind_families_analysis_v01', stage=stage, written_utc=now(), python=platform.python_version(), numpy=np.__version__,
                script='scripts/blind_families_analysis_v01.py', script_sha256=sha256(__file__),
                comparison_module_sha256=sha256(ROOT / 'scripts/model_comparison_v03.py'), margins_sha256=MARGINS_SHA256, design_sha256=DESIGN_SHA256,
                designs=DESIGNS, domains=DOMAINS, min_worlds=MIN_WORLDS, lines=LINES,
                files_read=len(reader.files), files_digest=reader.digest(), **extra)


def run_stage1(out, families, kinds, extra):
    out = Path(out)
    require(not (out / 'STAGE1_DECLARATIONS.json').exists() and not (out / 'STAGE1_SEAL.json').exists(), 'stage 1 was run already')
    M = margins()
    reader = Reader(kinds, allow_control=False)
    sessions = reader.account_sessions(families) if 'new' in kinds.values() else None
    rows, complete = stage1_rows(reader, families, M)
    require(not any(f'_{CONTROL}/predictions.npz' in p for p in reader.files), 'a prediction file of the control was read in stage 1')
    out.mkdir(parents=True, exist_ok=True)
    body = dict(header('stage1', reader, extra), families=list(families), sessions=sessions, complete_worlds=complete, rows=rows,
                files={p: s for p, s in sorted(reader.files.items())})
    write_json(out / 'STAGE1_DECLARATIONS.json', body)
    seal = dict(file='STAGE1_DECLARATIONS.json', sha256=sha256(out / 'STAGE1_DECLARATIONS.json'), sealed_utc=now(),
                control_predictions_opened=False, comparisons=len(rows), judged=sum(r['judged'] for r in rows))
    write_json(out / 'STAGE1_SEAL.json', seal)
    print(json.dumps(dict(stage='stage1', comparisons=len(rows), judged=seal['judged'], sha256=seal['sha256'],
                          plain_declared=sum(r.get('plain_declares', False) for r in rows),
                          margin_declared=sum(r.get('margin_declares', False) for r in rows))))
    return rows


def run_stage2(out, families, calibration, kinds, extra):
    out = Path(out)
    require((out / 'STAGE1_DECLARATIONS.json').is_file() and (out / 'STAGE1_SEAL.json').is_file(), 'stage 1 has not been sealed')
    require(not (out / 'STAGE2_RESULT.json').exists(), 'stage 2 was run already')
    seal = json.loads((out / 'STAGE1_SEAL.json').read_text())
    require(sha256(out / 'STAGE1_DECLARATIONS.json') == seal['sha256'], 'the stage-1 declarations differ from their seal')
    s1_body = json.loads((out / 'STAGE1_DECLARATIONS.json').read_text())
    require(s1_body['families'] == list(families) and s1_body['margins_sha256'] == MARGINS_SHA256, 'stage 1 was run for other families or margins')
    M = margins()
    reader = Reader(kinds, allow_control=True)
    sessions = reader.account_sessions(families) if 'new' in kinds.values() else None
    require(sessions == s1_body['sessions'], 'the sessions verified or left out changed after stage 1')
    s1, s2, s3, fam_rows, complete = stage2_tables(reader, families, calibration, M, s1_body['rows'])
    require(all(complete[f'{f}/{d}'] == s1_body['complete_worlds'][f'{f}/{d}'] for f in families for d in DOMAINS), 'the worlds that count for a family changed after stage 1')
    changed = [p for p, s in s1_body['files'].items() if reader.files.get(p, s) != s]
    require(not changed, 'files read in stage 1 changed: ' + ', '.join(changed[:3]))
    new = set(families)
    summary = dict(S1=tally(s1, new), S2=tally(s2, new), S3_reported_only=tally(s3, new))
    summary['by_domain_descriptive'] = {name: {dom: tally([r for r in rows if r['domain'] == dom], new) for dom in DOMAINS}
                                        for name, rows in (('S1', s1), ('S2', s2), ('S3', s3))}
    for name, bound in (('S1', (2, len(CALIBRATION) + 2)), ('S2', (1, len(CALIBRATION) + 1))):
        summary[name]['calibration_size_bound'] = dict(numerator=bound[0], denominator=bound[1], value=bound[0] / bound[1],
                                                       note='descriptive: comparisons that share a family are not independent')
    for name, rows in (('S1_COMPARISONS.csv', s1), ('S2_COMPARISONS.csv', s2), ('S3_COMPARISONS.csv', s3), ('FAMILY_SPILLOVERS.csv', fam_rows)):
        write_csv(out / name, rows)
    body = dict(header('stage2', reader, extra), families=list(families), calibration_families=list(calibration), sessions=sessions, stage1_sha256=seal['sha256'],
                stage1_sealed_utc=seal['sealed_utc'], complete_worlds=complete, summary=summary,
                tables={n: sha256(out / n) for n in ('S1_COMPARISONS.csv', 'S2_COMPARISONS.csv', 'S3_COMPARISONS.csv', 'FAMILY_SPILLOVERS.csv')})
    write_json(out / 'STAGE2_RESULT.json', body)
    print(json.dumps(dict(stage='stage2', S1={k: summary['S1'][k] for k in ('judged', 'plain', 'margin', 'outside_range_share')},
                          S2={k: summary['S2'][k] for k in ('judged', 'plain', 'margin', 'outside_range_share')}), indent=1))
    return s1, s2, s3, fam_rows


def close(a, b, tol=1e-12):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def run_replay(out):
    """The two stages on the calibration families, then every quantity against the frozen comparison tables."""
    kinds = {f: 'calibration' for f in CALIBRATION}
    extra = dict(mode='replay on the calibration families; scores of a family against margins it helped to set carry no evidence')
    run_stage1(out, CALIBRATION, kinds, extra)
    s1, s2, _, fam_rows = run_stage2(out, CALIBRATION, [], kinds, extra)
    with open(ROOT / 'evidence/model_comparison_v03/STATION_PAIRS.csv', newline='') as f:
        pairs = {(r['domain'], r['policy'], r['A'], r['B']): r for r in csv.DictReader(f) if r['control'] == CONTROL and r['metric'] == 'scaled_mae'}
    with open(ROOT / 'evidence/model_comparison_v03/STATION_MODELS.csv', newline='') as f:
        models = {(r['domain'], r['policy'], r['family']): r for r in csv.DictReader(f) if r['control'] == CONTROL and r['metric'] == 'scaled_mae'}
    worst, n = 0.0, 0

    def cmp(mine, theirs, what):
        nonlocal worst, n
        mine, theirs = np.atleast_1d(np.asarray(mine, dtype=np.float64)), np.atleast_1d(np.asarray(theirs, dtype=np.float64))
        require(mine.shape == theirs.shape and all(close(x, y) for x, y in zip(mine, theirs)), f'replay differs from the frozen table: {what}')
        worst = max(worst, float(np.max(np.abs(mine - theirs)))); n += mine.size
    for r in s1:
        t = pairs[(r['domain'], r['design'], r['A'], r['B'])]
        require(r['judged'] and r['worlds'] == int(t['worlds']), 'replay uses other worlds than the frozen table')
        key = '/'.join((r['domain'], r['design'], r['A'], r['B']))
        cmp(r['gap'], float(t['gap_after_deletion']), key + ' gap after deletion')
        cmp(r['interval'], json.loads(t['gap_after_deletion_t_interval']), key + ' interval')
        cmp(r['clean_gap'], float(t['clean_gap']), key + ' clean gap')
        cmp(r['clean_gap_interval'], json.loads(t['clean_gap_t_interval']), key + ' clean gap interval')
        cmp(r['differential_spillover'], float(t['differential_spillover']), key + ' differential spillover')
        require(r['plain_declares'] == (t['gap_after_deletion_clear_t'] == 'True') and r['clean_gap_clear'] == (t['clean_gap_clear_t'] == 'True'),
                key + ' clear flags differ')
        require((r['plain_declares'] and r['plain_opposite'] and r['clean_gap_clear']) == (t['category_t'] == 'clear_reversal'), key + ' category differs')
    for r in s2:
        fwd = (r['domain'], r['design'], r['A'], r['B']) in pairs
        t = pairs[(r['domain'], r['design'], r['A'], r['B'])] if fwd else pairs[(r['domain'], r['design'], r['B'], r['A'])]
        key = '/'.join((r['domain'], r['design'], r['A'] + ' exposed', r['B'] + ' clean'))
        if fwd:
            cmp(r['gap'], float(t['A_exposed_B_clean']), key); cmp(r['interval'], json.loads(t['A_exposed_B_clean_t_interval']), key + ' interval')
        else:
            iv = json.loads(t['A_clean_B_exposed_t_interval'])
            cmp(r['gap'], -float(t['A_clean_B_exposed']), key); cmp(r['interval'], [-iv[1], -iv[0]], key + ' interval')
    for r in fam_rows:
        t = models[(r['domain'], r['design'], r['family'])]
        key = '/'.join((r['domain'], r['design'], r['family']))
        cmp(r['spillover'], float(t['spillover']), key + ' spillover')
        cmp(r['spillover_interval'], json.loads(t['spillover_t_interval']), key + ' spillover interval')
        cmp(r['exposed_retained'], float(t['exposed_retained']), key + ' exposed'); cmp(r['clean_retained'], float(t['clean_retained']), key + ' clean')
    M = margins()
    for (dom, design), cell in M.items():
        sig = [r['spillover'] for r in fam_rows if r['domain'] == dom and r['design'] == design]
        require(len(sig) == len(CALIBRATION), 'replay misses a family')
        cmp(max(0.0, max(sig)) - min(0.0, min(sig)), cell['B_unk'], f'{dom}/{design} B_unk')
        cmp(max(-min(0.0, min(sig)), max(0.0, max(sig))), cell['B_t'], f'{dom}/{design} B_t')
    res = dict(id='blind_families_analysis_replay_v01', written_utc=now(), status='agrees with the frozen comparison tables',
               script_sha256=sha256(__file__), values_compared=n, largest_absolute_difference=worst, relative_tolerance=1e-12,
               s1_rows=len(s1), s2_rows=len(s2), family_rows=len(fam_rows),
               tables={'evidence/model_comparison_v03/STATION_PAIRS.csv': sha256(ROOT / 'evidence/model_comparison_v03/STATION_PAIRS.csv'),
                       'evidence/model_comparison_v03/STATION_MODELS.csv': sha256(ROOT / 'evidence/model_comparison_v03/STATION_MODELS.csv')})
    write_json(Path(out) / 'REPLAY_RESULT.json', res)
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('stage', choices=['stage1', 'stage2', 'replay'])
    ap.add_argument('--out', help='replay only: a new folder for the replay output')
    a = ap.parse_args()
    check_frozen()
    if a.stage == 'replay':
        require(a.out is not None and not Path(a.out).exists(), 'replay needs --out naming a folder that does not exist')
        run_replay(a.out)
        return
    require(a.out is None, '--out is for the replay; the formal stages write to ' + OUT)
    families, sel_sha = selection()
    require((ROOT / FREEZE_RECORD).is_file(), 'no freeze record')
    frozen = json.loads((ROOT / FREEZE_RECORD).read_text())
    require(frozen['design']['sha256'] == DESIGN_SHA256 and frozen['files'].get('scripts/blind_families_analysis_v01.py') == sha256(__file__)
            and frozen['files'].get(MARGINS) == MARGINS_SHA256, 'this script, the design or the margins are not those of the freeze record')
    kinds = dict({f: 'new' for f in families}, **{f: 'calibration' for f in CALIBRATION})
    extra = dict(mode='formal', selection_sha256=sel_sha)
    if a.stage == 'stage1':
        run_stage1(ROOT / OUT, families, kinds, extra)
    else:
        run_stage2(ROOT / OUT, families, CALIBRATION, kinds, extra)


if __name__ == '__main__':
    main()
