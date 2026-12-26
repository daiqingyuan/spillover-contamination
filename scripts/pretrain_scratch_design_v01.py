"""Writes the machine-readable design of the from-scratch pretraining control from the constants of its modules (draft).

Usage: python3 scripts/pretrain_scratch_design_v01.py            (writes protocol/pretrain_scratch_design_v01.json, status draft)
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pretrain_scratch_corpus_v01 as C
import pretrain_scratch_data_v01 as D
import pretrain_scratch_job_v01 as J
import pretrain_scratch_v01 as S

OUT = D.ROOT / 'protocol/pretrain_scratch_design_v01.json'
CORPUS = dict(digest='2da002a78745bf9f1728ed859df9eeb5f6cf247d15ce8b486d29969e15301b85', real=10933, synthetic=100000, values=222629904)
PILOT_REPEATS = (10, 100, 1000)
PARALLEL = 4                     # jobs side by side on one GPU (second rehearsal: 48.9, 52.7, 61.3, 73.5 s per 1,000 steps with 1, 2, 3, 4 jobs)
JOB_TIMEOUT = 10800              # seconds; three times the time that the steps rule gives a training that runs alone
STEPS = 72000                    # by the steps rule from the speed tests of the rehearsals (49.9 and 48.9 s per 1,000 steps alone: 72,000 and 73,000; the smaller)
CONFIRMATORY_SESSIONS = dict(confirm_a=D.CONFIRMATORY_WORLDS[:3], confirm_b=D.CONFIRMATORY_WORLDS[3:6], confirm_c=D.CONFIRMATORY_WORLDS[6:])


def build():
    plan_sha = hashlib.sha256(D.PLAN.read_bytes()).hexdigest()
    pack = json.loads((D.ROOT / 'data/controlled/pretrain_scratch_v01/manifest.json').read_text())
    sessions = {}
    sessions.update({f'pilot_r{r}': dict(kind='pilot', worlds=list(D.PILOT_WORLDS), repeats=r, size='tiny') for r in PILOT_REPEATS})
    sessions.update({name: dict(kind='confirmatory', worlds=list(worlds)) for name, worlds in CONFIRMATORY_SESSIONS.items()})
    sessions['rehearsal'] = dict(kind='rehearsal', world=D.PILOT_WORLDS[0], repeats=PILOT_REPEATS[0], size='tiny', steps=3000,
                                 note='before the freeze; the speed test and one short control with its repeat; not evidence')
    sessions['rehearsal2'] = dict(kind='rehearsal_parallel', worlds=list(D.PILOT_WORLDS), levels=[1, 2, 3, 4], repeats=PILOT_REPEATS[0], size='tiny',
                                  note='before the freeze; the speed test with one to four jobs side by side on one GPU; control arm only; not evidence')
    sessions['rehearsal3'] = dict(kind='rehearsal_full', worlds=list(D.PILOT_WORLDS), repeats=PILOT_REPEATS[0], size='tiny', steps=STEPS,
                                  note='before the freeze; the control arm of the two pilot worlds at the full number of steps, side by side; not evidence')
    return dict(
        name='pretrain_scratch_v01', status='draft',
        question='Exposure during pretraining from scratch: effect on the exposed units, on their unexposed siblings and on far units',
        model=dict(model_class='chronos.chronos_bolt.ChronosBoltModelForForecasting', package='chronos-forecasting==2.3.2', initialisation='random, seeded',
                   context=S.CONTEXT, horizon=S.HORIZON, quantiles=list(S.QUANTILES), sizes=dict(tiny=S.TINY),
                   fallback='mini: architecture of autogluon/chronos-bolt-mini, pinned in an addendum before any mini session'),
        training=dict(optimizer='AdamW, betas (0.9, 0.999), eps 1e-8', learning_rate=J.LEARNING_RATE, schedule='linear warm-up, then linear decay to zero',
                      warmup_steps=J.WARMUP, weight_decay=J.WEIGHT_DECAY, max_grad_norm=J.MAX_GRAD_NORM, batch=J.BATCH, precision='FP32', deterministic=True,
                      per_step_checks='finite loss, finite gradient norm before clipping, finite parameters after the update; SHA-256 of the input batch',
                      steps=STEPS, steps_basis='the steps rule applied to the speed tests of the two rehearsals before the freeze (alone on the GPU: 49.9 and 48.9 s per 1,000 steps, '
                                               'giving 72,000 and 73,000 steps); the smaller number; there is no speed session',
                      steps_rule=dict(max_steps=200000, seconds=3600, multiple=1000, min_steps=50000, speed_test_steps=2000, timed_from_step=500)),
        corpus=dict(repository=C.REPO, revision=C.REVISION, plan='protocol/PRETRAIN_SCRATCH_CORPUS_PLAN_DRAFT_v01.json', plan_sha256=plan_sha,
                    allowed_licences=list(C.ALLOWED_LICENCES), max_bytes=C.MAX_BYTES, shares=dict(real=C.REAL_SHARE, synthetic=C.SYNTHETIC_SHARE),
                    usable_series='at least 144 values, all finite as float32', window_rule='the context (first 128 values) of a base window is not constant; such draws are drawn again',
                    sampling='a series uniformly within its kind (real, synthetic), then a window uniformly within the series', **CORPUS),
        worlds=dict(pilot=list(D.PILOT_WORLDS), confirmatory=list(D.CONFIRMATORY_WORLDS), partner=D.PARTNER, pack='data/controlled/pretrain_scratch_v01',
                    pack_sha256=pack['worlds_sha256'], items=64, policy='Q of the main grid (16 exposed units, four per similarity stratum, one member of a pair)',
                    exposure_window='the own pre window of the unit (context and target)', sham='probe-slot window of the control policy C of the world',
                    second_sham='first sham windows of the partner world'),
        arms=dict(C='first sham window at every item', Q='own window at the items of exposed units', C2='second sham window at the items of exposed units'),
        seeds='plan, initial weights and dropout stream derived from the training seed of the world (pretrain_scratch_job_v01.seeds); shared by the arms',
        pilot=dict(repeats=list(PILOT_REPEATS), order='ascending; the first number of repeats that passes is chosen', strength_factor=D.STRENGTH_FACTOR,
                   bootstrap=dict(key=list(D.PILOT_KEY), draws=D.PILOT_DRAWS, unit='exposed units within each pilot world'),
                   launch='the bundle of a number of repeats is built, and its session lists its jobs, only when every smaller number has a decision that says not passed',
                   conditions=dict(competent='mean scaled MAE of C (pre period, 64 units): over the two pilot worlds together below seasonal naive, and in each pilot world at most competence_margin above it',
                                   exposure='95% interval of the pooled loss(Q) - loss(C) on exposed units entirely below 0',
                                   consistent='loss(Q) - loss(C) on exposed units below 0 in each pilot world',
                                   placebo='absolute pooled exposure effect larger than the absolute pooled loss(C2) - loss(C)',
                                   strength='absolute pooled exposure effect at least strength_factor times the half-width of the interval of the placebo effect'),
                   looks_at='exposed units and the control model only; no sibling or far unit'),
        readings=dict(scorer='scripts/score_tpami_wiki_v01.record with F = C', loss='scaled MAE (lag-7 scale), pre period, overall scope',
                      bootstrap=dict(key=list(S.BOOTSTRAP_KEY), draws=S.BOOTSTRAP_DRAWS, unit='worlds'), far_margin=S.FAR_MARGIN, season=S.SEASON,
                      competence_min_worlds=6, competence_margin=S.COMPETENCE_MARGIN,
                      competence='mean scaled MAE of C over the worlds together below seasonal naive, and in at least competence_min_worlds worlds at most competence_margin (as a share) above it',
                      rules='R1, R2, R3 of pretrain_scratch_v01.readings; R2 and R3 are read only when R1 is established',
                      sensitivity='exact sign-flip test over worlds for tau, tau - tau(placebo) and sigma_sib - sigma_far; descriptive',
                      wording='summarised as exposure improving the exposed units with siblings favoured over far units only when the competence check passes and R1 and R2 are '
                              'established; an improvement of the siblings themselves is stated only with the pooled sigma_sib and its interval entirely below 0'),
        selftest=dict(selftest_steps=30, selftest_batch=32, selftest_repeats=3, arm='Q', world=D.PILOT_WORLDS[0],
                      records='hashes of the weights and whether the two runs and the reference training are identical; no loss or forecast is kept'),
        execution=dict(parallel=PARALLEL, job_timeout_seconds=JOB_TIMEOUT, process='one process per job; the numbers of a job do not depend on what runs beside it',
                       rounds='jobs of one round run side by side on the GPU of the session: arm by arm (C, Q, C2), the worlds of the session in groups of at most '
                              '`parallel`; the repeated control joins the last group of arm Q when that group has room and otherwise runs last, alone',
                       per_step_arrays='the per-step batch digests and losses of every training job are copied to the run folder on Drive (big/) after each round; they are not in the export',
                       failed_round='when a job of a round fails, the other jobs of the round are stopped and the session ends'),
        failures=dict(before_jobs='a session that stops before its jobs start (environment, download, GPU model, gates) is run again from the same bundle; every attempt is reported',
                      after_jobs='a session that stops after its jobs started is not run again under its name; its forecasts are not read; the whole session is rerun under a new name '
                                 'from the same frozen design and code, by an addendum registered before the rerun',
                      nonfinite=dict(gate='the study stops and is reported', pilot='that number of repeats counts as not satisfied',
                                     confirmatory='the three arms of that world leave the readings; with at most 2 such worlds the readings and the competence check (at least three '
                                                  'quarters of the remaining worlds, rounded up) are computed on the remaining worlds; with more, R1 to R3 are undetermined',
                                     code='the frozen analysis handles complete sessions only; the code for these cases is registered by addendum before any forecast of that stage is read'),
                      budget='a stage that reaches its budget without completing stops there and is reported'),
        registration=dict(record='protocol/pretrain_scratch_osf_registration_v01.json',
                          rule='formal bundles are built only when this record exists and names the freeze record'),
        sessions=sessions, gpus=['NVIDIA A100-SXM4-40GB', 'NVIDIA A100-SXM4-80GB'],
        budget_a100_hours=dict(pilot=20, pilot_with_fallback_size=20, confirmatory=30))


if __name__ == '__main__':
    d = build()
    if OUT.exists() and json.loads(OUT.read_text()).get('status', 'draft') != 'draft':
        raise SystemExit('The design is frozen')
    OUT.write_text(json.dumps(d, indent=1) + '\n', encoding='utf-8')
    print('written', OUT.name, hashlib.sha256(OUT.read_bytes()).hexdigest()[:16], 'sessions', list(d['sessions']))
