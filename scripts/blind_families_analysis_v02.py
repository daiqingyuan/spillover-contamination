#!/usr/bin/env python3
"""Two-stage analysis of the station blind test of new model families (protocol/blind_families_design_v02.json, analysis
and judgement; protocol/BLIND_FAMILIES_DESIGN_v02_zh.md, sections 7 to 9).

stage1   Reads the world files, the job records and the predictions of the exposed policies only. For every pair of new
         families and every design it computes the gap after deletion in each world, its mean and 95% t interval over
         worlds, the tolerance, and the declarations of the plain interval and of the range margin (set S1). It also
         writes the equal-number lists: for the two domains together and for each domain, the comparisons with the
         largest tolerances, as many as the range margin declares there. Writes STAGE1_DECLARATIONS.json and seals it
         (STAGE1_SEAL.json: SHA-256 and time). No prediction of control C is opened: the reader refuses that policy in
         this stage, and every file read is listed with its SHA-256.
stage2   Requires the sealed stage-1 file unchanged and, in the formal run, the record of its registration
         (protocol/blind_families_stage1_registration_record_v02.json), whose registration time is later than the seal.
         Opens the predictions of control C, computes clean gaps and spillovers, the comparisons with one model exposed
         (S2, with its equal-number lists) and the comparisons of a new family with a calibration family (S3, reported
         only), scores every declaration, applies the three registered lines to S1 and to S2, and writes the
         descriptive counts: failure levels, equal-number lists, pairs, families, and each new family left out in turn.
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
(evidence/blind_families_v02/sessions/<session>_verification.json) or a dated record that leaves it out
(<session>_left_out.json); only verified run copies are read, and the worlds of a session left out are missing for its
family. Stage 2 uses the worlds that stage 1 used. Counts are given for the two domains together (the registered lines)
and for each domain (descriptive); a verdict is given when, in each of the two domains, comparisons of at least three
new families are judged.

Relations checked in stage 2 for every judged comparison. On the worlds of a comparison the gap equals the clean gap
plus s, where s is the spillover difference of the two models (both exposed) or the spillover of the exposed model (one
exposed). Hence an opposite declaration is not covered; a comparison that the margin does not cover has |s| above the
margin; and |s| above the margin has a model whose spillover is outside the calibration range.

Standard library and numpy.
    python3 -I -B scripts/blind_families_analysis_v02.py stage1
    python3 -I -B scripts/blind_families_analysis_v02.py stage2
    python3 -I -B scripts/blind_families_analysis_v02.py replay --out DIR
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
SELECTION = 'protocol/blind_families_selection_v02.json'
DESIGN = 'protocol/blind_families_design_v02.json'
DESIGN_SHA256 = '49b7a0c0880228621744cd4c13df54484a61aa45838f36d76498a75c1fb0917d'   # frozen design (protocol/blind_families_freeze_record_v02.json)
SESSIONS = 'evidence/blind_families_v02/sessions'
VERIFIED = 'passed_session_export_verification'
LEFT_OUT = 'left_out_of_the_analysis'
FREEZE_RECORD = 'protocol/blind_families_freeze_record_v02.json'
STAGE1_REGISTRATION = 'protocol/blind_families_stage1_registration_record_v02.json'
MIN_FAMILIES = 3                  # a verdict needs judged comparisons of at least this many new families in each domain
NOT_GIVEN = 'not_given_fewer_than_three_new_families_in_a_domain'
SLACK = 1e-12                     # rounding slack of the relations that involve a subtraction
GROUP_SIZE = 8                    # world_01..08 form session group a, world_09..16 group b (scripts/run_tpami_domain_v01.py)
OUT = 'evidence/blind_families_v02/analysis'
DOMAINS = ['ghcn', 'usgs']
DESIGNS = ['Z+Zc', 'R', 'Q', 'L', 'S', 'T']
EXPOSED = ['Z', 'Z_complement', 'R', 'Q', 'L', 'S', 'T']
CONTROL = 'C'
TRAINED = [CONTROL] + EXPOSED
CALIBRATION = ['chronos2', 'moirai2', 'timesfm25', 'tirex']
MIN_WORLDS = 8
LINES = dict(coverage_at_least=0.85, opposite_share_at_most=0.05, declaration_rate_at_least=0.20)
SCOPES = [('pooled', DOMAINS)] + [(d, [d]) for d in DOMAINS]      # the two domains together, then each domain
RULE_FIELDS = ('declares', 'covers', 'opposite', 'clear_reversal', 'clearly_correct')
RUNS = {'new': 'evidence/blind_families_v02/run_copies/blind_families_{fam}_{dom}_*/out/jobs/train_{fam}_{dom}_{world}_{pol}',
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
            require(rec.get('status') == LEFT_OUT and rec.get('design_sha256') == DESIGN_SHA256 and path.name == rec.get('session', '') + '_left_out.json'
                    and rec.get('kind') in ('no_export', 'failed_check') and isinstance(rec.get('reason'), str) and rec['reason'],
                    f'{path.name} is not a record that leaves a session out under the frozen design, with its kind and reason')
            self.note(path)
            left[rec['session']] = rec['kind'] + ': ' + rec['reason']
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
    opposite, same = bool(g * c < 0), bool(g * c > 0)
    clear = bool(c_iv[0] > 0 or c_iv[1] < 0)
    return dict(clean_gap=c, clean_gap_interval=c_iv, clean_gap_clear=clear, same_direction=same,
                plain_covers=bool(l <= c <= u), margin_covers=bool(l - b <= c <= u + b),
                plain_opposite=bool(row['plain_declares'] and opposite), margin_opposite=bool(row['margin_declares'] and opposite),
                plain_clear_reversal=bool(row['plain_declares'] and opposite and clear),
                margin_clear_reversal=bool(row['margin_declares'] and opposite and clear),
                plain_clearly_correct=bool(row['plain_declares'] and same and clear),
                margin_clearly_correct=bool(row['margin_declares'] and same and clear))


def range_flags(cell, sa, sb=None):
    """Whether the spillover of each model of a comparison, on the worlds of that comparison, lies in the calibration range."""
    a_in = bool(cell['r_minus'] <= sa <= cell['r_plus'])
    if sb is None:
        return dict(A_in_calibration_range=a_in, family_outside_range=not a_in)
    b_in = bool(cell['r_minus'] <= sb <= cell['r_plus'])
    return dict(A_in_calibration_range=a_in, B_in_calibration_range=b_in, family_outside_range=not (a_in and b_in))


def equal_number(rows):
    """Equal-number lists. In each scope (the two domains together, each domain) the range margin declares D judged
    comparisons; the list of that scope holds the D judged comparisons with the largest tolerances, ties in the order of
    the rows: domains in the order of DOMAINS, designs in the order of DESIGNS, pairs in the order of the families (for
    ordered pairs the exposed family first, then the clean one). Every listed comparison has a plain declaration, because
    the margin declares only where the plain interval does. Sets the row flags equal_number_pooled and equal_number_domain and returns, per scope,
    the number taken and the smallest tolerance taken."""
    taken = {}
    for name, doms in SCOPES:
        judged = [(i, r) for i, r in enumerate(rows) if r['judged'] and r['domain'] in doms]
        d = sum(r['margin_declares'] for _, r in judged)
        top = sorted(judged, key=lambda t: (-t[1]['tolerance'], t[0]))[:d]
        require(all(r['tolerance'] > 0.0 for _, r in top), 'an equal-number list would hold a comparison without a plain declaration')
        chosen = {i for i, _ in top}
        for i, r in judged:
            r['equal_number_pooled' if name == 'pooled' else 'equal_number_domain'] = i in chosen
        taken[name] = dict(number=d, smallest_tolerance_taken=(min(r['tolerance'] for _, r in top) if top else None))
    return taken


def check_relations(rows, label):
    """The relations of the module text, for every judged comparison. SLACK allows for rounding where a subtraction is
    involved; a violation beyond it is an error of the computation and stops the stage."""
    for r in rows:
        if not r['judged']:
            continue
        key = f"{label} {r['domain']}/{r['design']}/{r['A']}/{r['B']}"
        s = abs(r['differential_spillover'] if 'differential_spillover' in r else r['spillover_A'])
        slack = SLACK * max(1.0, r['margin'], abs(r['gap']), abs(r['clean_gap']))
        tiny = min(abs(r['gap']), abs(r['clean_gap'])) <= slack
        require(tiny or not ((r['plain_opposite'] and r['plain_covers']) or (r['margin_opposite'] and r['margin_covers'])), key + ': an opposite declaration is covered')
        require(r['margin_covers'] or s > r['margin'] - slack, key + ': not covered although the spillover is within the margin')
        require(r['in_range'] or r['family_outside_range'] or s <= r['margin'] + slack, key + ': spillover above the margin with both models in the calibration range')


def levels(judged):
    """Failure levels under the range margin, each a subset of the one before (check_relations)."""
    return dict(a_model_outside_the_calibration_range=sum(r['family_outside_range'] for r in judged),
                spillover_above_the_margin=sum(not r['in_range'] for r in judged),
                not_covered=sum(not r['margin_covers'] for r in judged),
                opposite_declarations=sum(r['margin_opposite'] for r in judged))


def tally(rows, new, domains, key='verdict'):
    """Counts and the three registered lines for the plain interval and for the range margin. Coverage, the declaration
    rate and the share outside the margin are over the judged comparisons n; the opposite declarations are counted against
    the declarations D (their share is not defined when D is 0, and the line then holds with no opposite declaration).
    new: the families under test. The status of the three lines is stored under key when, in each of the given domains,
    judged comparisons involve at least MIN_FAMILIES of them; otherwise NOT_GIVEN is stored."""
    judged = [r for r in rows if r['judged']]
    n = len(judged)
    fams = {d: sorted({x for r in judged if r['domain'] == d for x in (r['A'], r['B']) if x in new}) for d in domains}
    enough = all(len(v) >= MIN_FAMILIES for v in fams.values())
    out = dict(comparisons=len(rows), judged=n, not_judged=len(rows) - n, new_families_judged=fams, enough_new_families_in_each_domain=enough)
    for rule in ('plain', 'margin'):
        d = sum(r[rule + '_declares'] for r in judged)
        cov = sum(r[rule + '_covers'] for r in judged)
        opp = sum(r[rule + '_opposite'] for r in judged)
        res = dict(declared=d, declaration_rate=(d / n if n else None), covered=cov, coverage=(cov / n if n else None),
                   opposite=opp, opposite_share_of_declared=(opp / d if d else None), opposite_allowed=int(math.floor(LINES['opposite_share_at_most'] * d)),
                   clear_reversals=sum(r[rule + '_clear_reversal'] for r in judged), clearly_correct=sum(r[rule + '_clearly_correct'] for r in judged))
        if n:
            ok_cov = res['coverage'] >= LINES['coverage_at_least']
            ok_opp = opp <= res['opposite_allowed']
            ok_rate = res['declaration_rate'] >= LINES['declaration_rate_at_least']
            status = ('reliable_and_usable' if ok_rate else 'reliable_but_too_conservative') if ok_cov and ok_opp else 'unreliable'
            res.update(line_coverage=bool(ok_cov), line_opposite=bool(ok_opp), line_declaration_rate=bool(ok_rate))
            res[key] = status if enough else NOT_GIVEN
        else:
            res[key] = NOT_GIVEN
        out[rule] = res
    in_range = sum(r['in_range'] for r in judged)
    out.update(in_range=in_range, outside_range=n - in_range, outside_range_share=((n - in_range) / n if n else None), levels=levels(judged))
    return out


def list_counts(sel):
    """Scores of a list of declared comparisons (each has a plain declaration)."""
    return dict(number=len(sel), opposite=sum(r['plain_opposite'] for r in sel), clear_reversals=sum(r['plain_clear_reversal'] for r in sel),
                clearly_correct=sum(r['plain_clearly_correct'] for r in sel),
                same_direction_clean_gap_not_clear=sum(r['same_direction'] and not r['clean_gap_clear'] for r in sel))


def involvement(sel):
    return dict(judged=len(sel), plain_opposite=sum(r['plain_opposite'] for r in sel), margin_opposite=sum(r['margin_opposite'] for r in sel),
                plain_not_covered=sum(not r['plain_covers'] for r in sel), margin_not_covered=sum(not r['margin_covers'] for r in sel),
                spillover_above_the_margin=sum(not r['in_range'] for r in sel))


def descriptive(rows, new, ordered):
    """Descriptive counts of a comparison set; none of them enters a verdict. ordered: the pairs are ordered (A exposed,
    B clean), as in S2."""
    judged = [r for r in rows if r['judged']]
    scopes = {name: [r for r in judged if r['domain'] in doms] for name, doms in SCOPES}
    flag = lambda name: 'equal_number_pooled' if name == 'pooled' else 'equal_number_domain'
    pairs = {}
    for r in judged:
        o = pairs.setdefault(r['A'] + ('>' if ordered else '|') + r['B'],
                             dict(judged=0, spillover_above_the_margin=0, **{f'{rule}_{f}': 0 for rule in ('plain', 'margin') for f in RULE_FIELDS}))
        o['judged'] += 1
        o['spillover_above_the_margin'] += int(not r['in_range'])
        for k in o:
            if k not in ('judged', 'spillover_above_the_margin'):
                o[k] += int(r[k])
    fams = {}
    for f in sorted(new):
        fams[f] = involvement([r for r in judged if f in (r['A'], r['B'])])
        if ordered:
            fams[f].update(as_exposed_model=involvement([r for r in judged if r['A'] == f]), as_clean_model=involvement([r for r in judged if r['B'] == f]))
    out = dict(equal_number={name: dict(range_margin=list_counts([r for r in sel if r['margin_declares']]),
                                        largest_tolerances=list_counts([r for r in sel if r[flag(name)]]),
                                        in_both=sum(1 for r in sel if r['margin_declares'] and r[flag(name)])) for name, sel in scopes.items()},
               given_up_by_the_margin={name: list_counts([r for r in sel if r['plain_declares'] and not r['margin_declares']]) for name, sel in scopes.items()},
               pairs=len(pairs), pairs_with_an_opposite_declaration=dict(plain=sum(o['plain_opposite'] > 0 for o in pairs.values()),
                                                                         margin=sum(o['margin_opposite'] > 0 for o in pairs.values())),
               by_pair=pairs, by_family=fams,
               leave_one_family_out={f: tally([r for r in rows if f not in (r['A'], r['B'])], set(new) - {f}, DOMAINS, key='descriptive_status') for f in sorted(new)})
    if ordered:
        out['distinct_exposed_model_cells'] = len({(r['domain'], r['design'], r['A']) for r in judged})
    return out


def stage1_registration(seal, path=None):
    """Formal stage 2: the sealed stage-1 file was registered before this stage. The record is written after the
    registration is read back, with the keys record_id, registration_url, registered_utc (the time the registration platform
    gives, ISO, ending in +00:00), stage1_sha256 and design_sha256. path: for tests only."""
    path = ROOT / STAGE1_REGISTRATION if path is None else Path(path)
    require(path.is_file(), f'{STAGE1_REGISTRATION} does not exist: the sealed stage-1 file is registered before stage 2')
    rec = json.loads(path.read_text())
    require(rec.get('record_id') == 'blind_families_stage1_registration_record_v02' and isinstance(rec.get('registration_url'), str) and bool(rec['registration_url']),
            'the registration record of the sealed stage-1 file needs record_id blind_families_stage1_registration_record_v02 and registration_url')
    require(rec.get('design_sha256') == DESIGN_SHA256, 'the registration record of the sealed stage-1 file names another design (design_sha256)')
    require(rec.get('stage1_sha256') == seal['sha256'], 'the registration record names another stage-1 file (stage1_sha256)')
    try:
        registered = datetime.fromisoformat(str(rec.get('registered_utc')))
        in_order = datetime.fromisoformat(seal['sealed_utc']) < registered <= datetime.now(timezone.utc)
    except (ValueError, TypeError):
        in_order = False
    require(str(rec.get('registered_utc')).endswith('+00:00') and in_order,
            'registered_utc of the registration record must be an ISO time ending in +00:00, later than the seal and not in the future')
    return dict(record=STAGE1_REGISTRATION, record_sha256=sha256(path), registration_url=rec['registration_url'], registered_utc=rec['registered_utc'])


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
                       differential_spillover=sa - sb, in_range=bool(abs(sa - sb) <= r['margin']), **range_flags(M[(dom, design)], sa, sb))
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
                                row.update(spillover_B=sb, differential_spillover=sa - sb, in_range=bool(abs(sa - sb) <= cell['B_unk']), **range_flags(cell, sa, sb))
                            else:
                                row.update(in_range=bool(abs(sa) <= cell['B_t']), **range_flags(cell, sa))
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
    return dict(id='blind_families_analysis_v02', stage=stage, written_utc=now(), python=platform.python_version(), numpy=np.__version__,
                script='scripts/blind_families_analysis_v02.py', script_sha256=sha256(__file__),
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
    lists = equal_number(rows)
    require(not any(f'_{CONTROL}/predictions.npz' in p for p in reader.files), 'a prediction file of the control was read in stage 1')
    out.mkdir(parents=True, exist_ok=True)
    body = dict(header('stage1', reader, extra), families=list(families), sessions=sessions, complete_worlds=complete, equal_number=lists, rows=rows,
                files={p: s for p, s in sorted(reader.files.items())})
    write_json(out / 'STAGE1_DECLARATIONS.json', body)
    seal = dict(file='STAGE1_DECLARATIONS.json', sha256=sha256(out / 'STAGE1_DECLARATIONS.json'), sealed_utc=now(),
                control_predictions_opened=False, comparisons=len(rows), judged=sum(r['judged'] for r in rows),
                equal_number={k: v['number'] for k, v in lists.items()})
    write_json(out / 'STAGE1_SEAL.json', seal)
    print(json.dumps(dict(stage='stage1', comparisons=len(rows), judged=seal['judged'], sha256=seal['sha256'],
                          plain_declared=sum(r.get('plain_declares', False) for r in rows),
                          margin_declared=sum(r.get('margin_declares', False) for r in rows))))
    return rows


def run_stage2(out, families, calibration, kinds, extra, formal=False):
    out = Path(out)
    require((out / 'STAGE1_DECLARATIONS.json').is_file() and (out / 'STAGE1_SEAL.json').is_file(), 'stage 1 has not been sealed')
    require(not (out / 'STAGE2_RESULT.json').exists(), 'stage 2 was run already')
    seal = json.loads((out / 'STAGE1_SEAL.json').read_text())
    require(sha256(out / 'STAGE1_DECLARATIONS.json') == seal['sha256'], 'the stage-1 declarations differ from their seal')
    if formal:
        extra = dict(extra, stage1_registration=stage1_registration(seal))
    s1_body = json.loads((out / 'STAGE1_DECLARATIONS.json').read_text())
    require(s1_body['families'] == list(families) and s1_body['margins_sha256'] == MARGINS_SHA256, 'stage 1 was run for other families or margins')
    require(s1_body['script_sha256'] == sha256(__file__) and s1_body['design_sha256'] == DESIGN_SHA256 and s1_body.get('mode') == extra.get('mode'),
            'stage 1 was run by another version of this script, under another design or in another mode')
    again = [dict(r) for r in s1_body['rows']]
    require(equal_number(again) == s1_body['equal_number'] and again == s1_body['rows'], 'the equal-number lists of stage 1 are not reproduced')
    M = margins()
    reader = Reader(kinds, allow_control=True)
    sessions = reader.account_sessions(families) if 'new' in kinds.values() else None
    require(sessions == s1_body['sessions'], 'the sessions verified or left out changed after stage 1')
    s1, s2, s3, fam_rows, complete = stage2_tables(reader, families, calibration, M, s1_body['rows'])
    require(all(complete[f'{f}/{d}'] == s1_body['complete_worlds'][f'{f}/{d}'] for f in families for d in DOMAINS), 'the worlds that count for a family changed after stage 1')
    changed = [p for p, s in s1_body['files'].items() if reader.files.get(p, s) != s]
    require(not changed, 'files read in stage 1 changed: ' + ', '.join(changed[:3]))
    s2_lists = equal_number(s2)
    for name, rows in (('S1', s1), ('S2', s2), ('S3', s3)):
        check_relations(rows, name)
    new = set(families)
    summary = dict(S1=tally(s1, new, DOMAINS), S2=tally(s2, new, DOMAINS), S3_reported_only=tally(s3, new, DOMAINS, key='descriptive_status'))
    summary['by_domain_descriptive'] = {name: {dom: tally([r for r in rows if r['domain'] == dom], new, [dom], key='descriptive_status') for dom in DOMAINS}
                                        for name, rows in (('S1', s1), ('S2', s2), ('S3', s3))}
    summary['descriptive'] = dict(S1=dict(descriptive(s1, new, False), equal_number_lists=s1_body['equal_number']),
                                  S2=dict(descriptive(s2, new, True), equal_number_lists=s2_lists))
    for name, bound in (('S1', (2, len(CALIBRATION) + 2)), ('S2', (1, len(CALIBRATION) + 1))):
        summary[name]['calibration_size_bound'] = dict(numerator=bound[0], denominator=bound[1], value=bound[0] / bound[1],
                                                       note='upper bound for one comparison if the new families are exchangeable with the calibration families; '
                                                            'descriptive: comparisons that share a family are not independent')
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
    res = dict(id='blind_families_analysis_replay_v02', written_utc=now(), status='agrees with the frozen comparison tables',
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
    require(frozen['design']['sha256'] == DESIGN_SHA256 and frozen['files'].get('scripts/blind_families_analysis_v02.py') == sha256(__file__)
            and frozen['files'].get(MARGINS) == MARGINS_SHA256, 'this script, the design or the margins are not those of the freeze record')
    kinds = dict({f: 'new' for f in families}, **{f: 'calibration' for f in CALIBRATION})
    extra = dict(mode='formal', selection_sha256=sel_sha)
    if a.stage == 'stage1':
        run_stage1(ROOT / OUT, families, kinds, extra)
    else:
        run_stage2(ROOT / OUT, families, CALIBRATION, kinds, extra, formal=True)


if __name__ == '__main__':
    main()
