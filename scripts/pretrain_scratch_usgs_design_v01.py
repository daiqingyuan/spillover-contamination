"""Writes the machine-readable design of the control pretrained from scratch in the streamflow domain (E8) from the constants of
its modules and from the frozen design of the registered control on Wikipedia page views (osf.io/2eqj4), whose model, training,
corpus, self-test and execution sections are taken over unchanged.

Usage: python3 scripts/pretrain_scratch_usgs_design_v01.py        (writes protocol/pretrain_scratch_usgs_design_v01.json, status draft)
"""
import glob
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pretrain_scratch_data_v01 as D
import pretrain_scratch_job_v01 as J
import pretrain_scratch_usgs_v01 as U
import pretrain_scratch_v01 as S
import run_pretrain_scratch_v01 as R0

ROOT = D.ROOT
OUT = ROOT / 'protocol/pretrain_scratch_usgs_design_v01.json'
REGISTERED = ROOT / 'protocol/pretrain_scratch_design_v01.json'            # frozen design of the registered control
FEASIBILITY = 'evidence/pretrain_scratch_usgs_v01/feasibility/FEASIBILITY_v01.json'
CALLED = ('scripts/pretrain_scratch_v01.py', 'scripts/pretrain_scratch_job_v01.py', 'scripts/pretrain_scratch_data_v01.py', 'scripts/pretrain_scratch_corpus_v01.py',
          'scripts/run_pretrain_scratch_v01.py', 'scripts/verify_pretrain_scratch_session_v01.py', 'scripts/score_tpami_wiki_v01.py')
SESSIONS = dict(usgs_pilot=('pilot', U.PILOT_WORLDS), usgs_confirm_a=('confirmatory', U.CONFIRMATORY_WORLDS[0:3]), usgs_confirm_b=('confirmatory', U.CONFIRMATORY_WORLDS[3:6]),
                usgs_confirm_c=('confirmatory', U.CONFIRMATORY_WORLDS[6:9]), usgs_confirm_d=('confirmatory', U.CONFIRMATORY_WORLDS[9:11]),
                usgs_confirm_e=('confirmatory', U.CONFIRMATORY_WORLDS[11:13]))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def public_forecasts():
    """Base forecasts F of the public models on the pilot worlds: the run copies of the registered sessions of the station domains."""
    out = {}
    for family in U.FAMILIES:
        out[family] = {}
        for world in U.PILOT_WORLDS:
            found = sorted(glob.glob(str(ROOT / 'evidence/tpami_domain_v01/run_copies' / f'tpami_domain_{family}_usgs_*' / 'out/jobs' / f'F_{family}_usgs_{world}' / 'predictions.npz')))
            S.require(len(found) == 1, f'One base forecast expected: {family} {world}')
            out[family][world] = dict(path=str(Path(found[0]).relative_to(ROOT)), sha256=sha(found[0]))
    return out


def build():
    base = json.loads(REGISTERED.read_text(encoding='utf-8'))
    S.require(sha(REGISTERED) == R0.DESIGN_SHA and base['status'].startswith('frozen'), 'The design of the registered control is not the frozen one')
    t = base['training']
    S.require((J.LEARNING_RATE, J.WARMUP, J.WEIGHT_DECAY, J.MAX_GRAD_NORM, J.BATCH) == (t['learning_rate'], t['warmup_steps'], t['weight_decay'], t['max_grad_norm'], t['batch'])
              and base['model']['sizes']['tiny'] == S.TINY, 'The registered design differs from the modules')
    pack = json.loads((ROOT / U.PACK / 'manifest.json').read_text(encoding='utf-8'))
    S.require(sha(ROOT / U.PACK / 'worlds_v01.npz') == pack['worlds_sha256'] and sorted(pack['worlds']) == sorted(U.PILOT_WORLDS + U.CONFIRMATORY_WORLDS)
              and all(pack['worlds'][w]['partner'] == U.PARTNER[w] for w in pack['worlds']), 'The world pack is not the pack of this study')
    model = {k: v for k, v in base['model'].items() if k != 'fallback'}
    training = {k: v for k, v in t.items() if k not in ('steps_basis', 'steps_rule')}
    training['steps_basis'] = 'the number of steps of the registered control'
    corpus = dict(base['corpus'], related_series='the corpus holds no USGS data; two of its datasets are related to the domain: monash_saugeenday (one series, the daily flow '
                                                 'of the Saugeen River, Canada, 23,741 values) and monash_weather (3,010 daily weather series of Australia); they are the same in the three arms')
    need = int(-(-U.COMPETENCE_SHARE * len(U.CONFIRMATORY_WORLDS) // 1))
    return dict(
        name=U.STUDY, status='draft',
        question='Exposure during pretraining from scratch in the streamflow domain (USGS daily mean discharge): effect on the exposed stations, on their unexposed sibling '
                 'stations and on far stations, against a control that holds same-date windows of distant stations',
        relation=dict(registered_control='https://osf.io/2eqj4 (the control pretrained from scratch on Wikipedia page views; design protocol/pretrain_scratch_design_v01.json)',
                      registered_design_sha256=R0.DESIGN_SHA,
                      unchanged='model, training recipe and number of steps, base corpus with its rules and digest, the three arms with common random numbers, the per-step checks, '
                                'the scorer, the gates and the rounds of a session; the sections model, training, corpus, selftest and execution are those of the registered design',
                      different='the worlds (streamflow stations with same-date reserves), the rule of the second sham set, one fixed number of repeats without a ladder, the pilot '
                                'conditions, the readings by the exact sign-flip test, the handling of an interrupted session',
                      called_files={p: sha(ROOT / p) for p in CALLED}),
        model=model, training=training, corpus=corpus,
        exposure=dict(repeats=U.REPEATS, basis='the number of repeats chosen by the pilot of the registered control; fixed here, no ladder and no other model size',
                      reference='a real series of the base corpus is drawn about 1,517 times on average'),
        worlds=dict(domain='streamflow, the 15 worlds of the second attempt of the station domains (world_06 was removed by the registered rule of that attempt)',
                    pilot=list(U.PILOT_WORLDS), confirmatory=list(U.CONFIRMATORY_WORLDS), partner=U.PARTNER, pack=U.PACK, pack_sha256=pack['worlds_sha256'],
                    pack_manifest_sha256=sha(ROOT / U.PACK / 'manifest.json'), sources=pack['sources'], items=64,
                    policy='Q of the world (16 exposed units, four per similarity stratum, one member of a pair; 16 siblings; 32 far units)',
                    windows='context 2025-12-24 to 2026-04-30 (128 days) and target 2026-05-01 to 2026-05-16 (16 days); the same calendar for every window of the three arms',
                    exposure_window='the own pre window of the unit (context and target): the probe-slot block of Q_sd at the exposed units',
                    sham='the same-date window of the same-date reserve station of the slot: the probe-slot block of C_sd of the same-date control of the station domains '
                         '(https://osf.io/bmzn6); a reserve lies 100 km or more from every unit of its world',
                    second_sham='the same-date reserves of the partner world in slot order; a station is kept when it is neither a main reserve nor a same-date reserve of the '
                                'world and lies 100 km or more from every unit of the world (far_enough of the frozen world builder); the first 16 kept stations fill the items of '
                                'the exposed units in ascending order, each with its window in the partner world',
                    partner_rule='the two pilot worlds are each other\'s partner; a confirmatory world takes the next confirmatory world, the last takes the first',
                    not_in_the_corpus='no other window of an evaluation station enters the corpus of any arm: the sibling and far stations are absent from the three arms, '
                                      'the exposed stations are present in arm Q only'),
        arms=dict(C='first sham window at every item', Q='own window at the items of exposed units', C2='second sham window at the items of exposed units'),
        seeds='plan, initial weights and dropout stream derived from the training seed of the world in the station domain (pretrain_scratch_job_v01.seeds); shared by the arms',
        pilot=dict(session='usgs_pilot', repeats=U.REPEATS, bootstrap=dict(key=list(U.PILOT_KEY), draws=U.PILOT_DRAWS, unit='exposed units within each pilot world'),
                   loss='scaled MAE (frozen lag-7 scale), pre period; competence over the 64 units of a world, the other conditions over its 16 exposed units',
                   competence_margin=U.COMPETENCE_MARGIN, public_factor=U.PUBLIC_FACTOR, season=S.SEASON,
                   conditions=dict(
                       competent_simple='mean scaled MAE of C over the two pilot worlds together below that of the seasonal-naive forecast (period 7) and below that of the '
                                        'last-value forecast, and in each pilot world at most competence_margin above the smaller of the two',
                       competent_public='mean scaled MAE of C over the two pilot worlds together at most public_factor times the mean, over the four families, of the mean '
                                        'scaled MAE of the base forecasts of the public models on the same units',
                       exposure='95% interval of the pooled loss(Q) - loss(C) on exposed units entirely below 0',
                       consistent='loss(Q) - loss(C) on exposed units below 0 in each pilot world',
                       placebo='absolute pooled exposure effect larger than the absolute pooled loss(C2) - loss(C)'),
                   passes='all five conditions',
                   public_models=dict(families=list(U.FAMILIES), forecasts=public_forecasts(),
                                      basis='on the 13 confirmatory worlds the public models lie at 0.79 of the better simple forecast, on the pilot worlds at 0.70; a control '
                                            'within public_factor of the public models is expected to pass the competence check of the confirmatory worlds'),
                   reported_not_conditions='the strength quantities of the registered pilot rule (the exposure effect against ten times the half-width of the placebo interval)',
                   not_passed='the study stops; no confirmatory session is run; the pilot is reported; no other number of repeats and no other model size is tried',
                   looks_at='exposed units and the control model only; the sibling and far units of the pilot worlds are computed after the confirmatory analysis is written, as exploratory results'),
        readings=dict(scorer='scripts/score_tpami_wiki_v01.record with F = C', loss='scaled MAE (frozen lag-7 scale), pre period, overall scope',
                      worlds='the confirmatory worlds; pooled values are means over worlds (ratios: ratios of the means)',
                      test='exact sign-flip test over worlds: all 2^n sign patterns, statistic the mean (pretrain_scratch_usgs_v01.sign_flip); with 13 worlds the smallest '
                           'two-sided p-value is 2/8192',
                      level=U.ALPHA, far_margin=U.FAR_MARGIN,
                      R1='exposure improves the exposed units: the mean of tau below 0 and the mean of tau - tau(placebo) below 0, each with two-sided p < level; the mean of tau '
                         'above 0 with p < level reads as opposite; otherwise not established',
                      R2='siblings favoured over far units (the main reading): undetermined unless R1 is established; then the mean of sigma_sib - sigma_far below 0 with two-sided '
                         'p < level (above 0 with p < level: opposite; otherwise not established)',
                      R3='far units unaffected (negative control): undetermined unless R1 is established; then two one-sided tests at level / 2: the mean of '
                         'sigma_far - far_margin * tau above 0 and the mean of sigma_far + far_margin * tau below 0; both: equivalent; one of them significant in the other '
                         'direction at level / 2: not equivalent; otherwise undetermined',
                      multiplicity='R2 is read only when R1 is established, so the two need no correction; R3 is a negative control',
                      intervals=dict(key=list(U.BOOTSTRAP_KEY), draws=U.BOOTSTRAP_DRAWS, unit='worlds', use='95% percentile intervals, reported and descriptive; no reading rests on them'),
                      season=S.SEASON, competence_margin=U.COMPETENCE_MARGIN, competence_share=U.COMPETENCE_SHARE, competence_min_worlds=need,
                      competence='mean scaled MAE of C over the worlds together below that of the seasonal-naive forecast (period 7) and below that of the last-value forecast, and '
                                 'in at least competence_min_worlds worlds (competence_share of the worlds, rounded up) at most competence_margin above the smaller of the two; '
                                 'when it fails, R1 to R3 are reported and not interpreted',
                      wording='summarised as exposure improving the exposed stations with sibling stations favoured over far stations only when the competence check passes and R1 '
                              'and R2 are established; an improvement of the siblings themselves is stated only when the mean of sigma_sib is below 0 with two-sided p < level',
                      assumptions='without an effect the world-level values are symmetric about 0 and independent between worlds; the worlds are trained separately with their own '
                                  'seeds, share the base corpus and the architecture, and some reserve stations serve two worlds',
                      descriptive=['per-world tau, sigma_sib and sigma_far with the number of worlds below 0', 'lambda_sib, lambda_far, (sigma_sib - sigma_far) / tau and 1 - lambda_X',
                                   'the sibling contrast against the placebo', 'tau, sigma_sib and sigma_far by similarity stratum',
                                   'the far units by distance to the nearest exposed station other than the sibling (bins of the station domains)',
                                   'the same quantities with the flagged target days masked (the sensitivity registered for the station domains)',
                                   'the pooled post-period values', 'continued training under the same-date control on the same worlds (policy Q_sd of the four public models)'],
                      continued_training_reference={f: dict(path=f'evidence/station_same_date_v01/analysis/usgs/{f}/RECORDS.csv',
                                                            sha256=sha(ROOT / f'evidence/station_same_date_v01/analysis/usgs/{f}/RECORDS.csv')) for f in U.FAMILIES}),
        selftest=dict(base['selftest'], world=U.PILOT_WORLDS[0]), execution=base['execution'],
        failures=dict(incomplete='a session that does not complete (environment, download, GPU model, gates, a job that fails for another reason than a non-finite value, a '
                                 'time-out, a lost runtime) is run again from the start with the same bundle and notebook, as a new run; every attempt stays on the drive and is '
                                 'reported; the verifier accepts only a run with every job; forecasts of an incomplete run are not read',
                      more_than_one_complete_run='when a session completed more than once, the earliest complete run is the one that is verified and analysed; the training is '
                                                 'deterministic, so a later complete run holds the same numbers',
                      nonfinite=dict(gate='the study stops and is reported',
                                     pilot='the pilot counts as not passed: its session cannot be verified, no decision record is written and no confirmatory bundle can be built',
                                     confirmatory=f'the three arms of that world leave the readings and the other worlds of the session are trained again; with at most '
                                                  f'{U.MAX_LEFT_OUT} such worlds the readings and the competence check are computed on the remaining worlds by the same rules '
                                                  f'(sign patterns over the remaining worlds; competence_share of them, rounded up); with more, R1 to R3 are undetermined',
                                     code='the frozen code handles complete sessions only; the code for the case of a left-out world is registered by addendum before any '
                                          'forecast of the confirmatory stage is read'),
                      order='no loss or difference of a confirmatory world is computed before the five confirmatory sessions are verified; the confirmatory analysis runs once'),
        known_before_freeze=dict(record=FEASIBILITY, sha256=sha(ROOT / FEASIBILITY),
                                 summary='every result of the registered control; every registered result of continued training in the streamflow domain, per world; the losses '
                                         'of the simple forecasts and of the public models before training on the 15 worlds; the counts of the second sham set; the last-value '
                                         'reference, the public-model reference and public_factor were set after these numbers were read and before any model, the micro models of the tests and of '
                                         'the CPU rehearsal included, was trained for this study'),
        registration=dict(record='protocol/pretrain_scratch_usgs_osf_registration_v01.json', rule='formal bundles are built only when this record exists and names the freeze record'),
        sessions={name: dict(kind=kind, worlds=list(worlds)) for name, (kind, worlds) in SESSIONS.items()}, gpus=base['gpus'])


if __name__ == '__main__':
    d = build()
    if OUT.exists() and json.loads(OUT.read_text()).get('status', 'draft') != 'draft':
        raise SystemExit('The design is frozen')
    OUT.write_text(json.dumps(d, indent=1) + '\n', encoding='utf-8')
    print('written', OUT.name, hashlib.sha256(OUT.read_bytes()).hexdigest()[:16], 'sessions', list(d['sessions']))
