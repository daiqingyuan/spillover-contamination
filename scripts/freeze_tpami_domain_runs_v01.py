"""Freeze the TPAMI station-domain runs once: after the formal worlds of both domains exist, before any domain job.

Order (each step pins the previous one), mirroring scripts/freeze_tpami_main_wiki_v01.py:
  1. protocol/tpami_domain_runs_design_v01.json: input_pins filled for each domain (SHA-256 of the worlds manifest, of
     every world_metadata.json and of the acquisition's candidates.json), status frozen; its SHA-256 is written into
     scripts/run_tpami_domain_v01.py (DESIGN_SHA).
  2. protocol/tpami_domain_analysis_plan_v01.json: status frozen; its SHA-256 is written into
     scripts/analyze_tpami_domain_v01.py (PLAN_SHA).
  3. protocol/tpami_domain_runs_freeze_record_v01.json: SHA-256 of every frozen file, of each family's Wikipedia
     RESULT.json and DRAWS.npz (wikipedia_inputs: inputs of the cross-domain tau ratio) and the time.
Checks first, in memory: no record yet; design and plan are drafts; both station domains are frozen (their freeze records
exist and their designs carry the recorded SHA-256); each domain's worlds are formal, built, of that domain and built
from that frozen design (the manifest's design_sha256); every world listed has its metadata file; each domain's
acquisition holds candidates.json; every family of the design has its Wikipedia RESULT.json and DRAWS.npz, the result
being a passed Wikipedia result of that family that names this DRAWS.npz and the analysis script and plan SHA-256 of
protocol/tpami_main_wiki_freeze_record_v01.json. Files are written only at the end, the record last.

Station domains (single-domain amendment, protocol/single_domain_amendment_v01.json): the domains checked and pinned are
those of scripts/station_domain_set_v01.continuing_domains. When the amendment is not in force these are both domains and
everything above holds as written. When it is in force the gate record decides: in cases A and not_applicable both domains,
as written above; in case B only the continuing domain is checked and pinned, and the other domain keeps input_pins null, so
the runner refuses every job of it outside the test mode; in cases C and both_stopped, or without a gate record, the freeze
refuses before writing anything. In force, the design and the record carry the amendment section (station_domain_amendment,
with the gate's case), and the record also pins the amendment, its freeze, registration, launch and gate records.

Second attempt of the station domains (protocol/station_second_attempt_v01.json; scripts/station_domains_v02.py asks the
rules that apply): once its start record exists, the design is frozen when the first station domain is admitted and
before any job of any domain. The domains checked and pinned are those admitted by then (freeze_domains: at least one);
the design must name for them the worlds and the acquisition the rules fix. A domain admitted later keeps input_pins
null in the design and adds its own record of input pins (scripts/second_attempt_input_pins_v01.py, which calls
domain_pins below); no rule changes with it. The worlds of a domain are those its manifest lists (world_keys; a world
left out under the world-by-world rule is not listed). The design and the record carry the section
station_second_attempt, and the record also pins the rules of the second attempt, their freeze and registration records,
the start record, the gate record of the first attempt and the admission records of the domains pinned.
Checks added after the independent review of 2026-11-20 (protocol/STATION_SECOND_ATTEMPT_LATER_STEPS_REVIEW_RESPONSE_v01.md),
all before anything is written: a worlds folder holds exactly the files its manifest lists (domain_pins) and its world
keys are names world_01..world_16 (world_keys); under the second attempt the design names the fixed paths of both
domains, holds no input pins of a domain that is not admitted, the freeze follows the admission of every domain it pins,
the pins are those the admission names, and no output of a later step exists (later records and evidence folders,
bundles and session notebooks of a station domain). The record then also pins SECOND_OTHERS: the two builders whose
templates the training builder runs, the common module of the domains and the freeze record of the Wikipedia analysis,
which the domain analysis reads.
Usage (project root): python3 scripts/freeze_tpami_domain_runs_v01.py
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, re, sys

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ('usgs', 'ghcn')
DESIGN = 'protocol/tpami_domain_runs_design_v01.json'
PLAN = 'protocol/tpami_domain_analysis_plan_v01.json'
RUNNER = 'scripts/run_tpami_domain_v01.py'
ANALYSIS = 'scripts/analyze_tpami_domain_v01.py'
RECORD = 'protocol/tpami_domain_runs_freeze_record_v01.json'
OTHERS = ('scripts/run_tpami_lr_pilot_v01b.py', 'scripts/tpami_model_adapters_v01.py', 'scripts/controlled_training_cuda_runtime.py',
          'scripts/smoke_real_exposure_cuda_v01.py', 'scripts/score_tpami_wiki_v01.py', 'scripts/real_exposure_scoring_v01.py',
          'scripts/tpami_policies_v01.py', 'scripts/analyze_tpami_main_wiki_v01.py', 'scripts/run_tpami_main_wiki_v01.py',
          'scripts/prepare_station_worlds_v01.py',
          'scripts/build_tpami_domain_colab_v01.py', 'scripts/build_tpami_main_wiki_colab_v01.py', 'scripts/build_tpami_lr_pilot_colab_v01.py',
          'scripts/verify_tpami_domain_session_v01.py', 'scripts/test_run_tpami_domain_v01.py', 'scripts/test_build_tpami_domain_colab_v01.py',
          'scripts/test_build_tpami_domain_colab_release_v01.py',
          'scripts/test_verify_tpami_domain_session_v01.py', 'scripts/test_analyze_tpami_domain_v01.py', 'scripts/freeze_tpami_domain_runs_v01.py',
          'scripts/test_freeze_tpami_domain_runs_v01.py',
          'protocol/tpami_analysis_plan_v01.json', 'protocol/usgs_design_v01.json', 'protocol/usgs_freeze_record_v01.json',
          'protocol/ghcn_design_v01.json', 'protocol/ghcn_freeze_record_v01.json', 'scripts/station_domain_set_v01.py',
          'scripts/station_domains_v02.py', 'scripts/station_second_attempt_v01.py', 'scripts/prepare_station_worlds_v02.py',
          'scripts/second_attempt_input_pins_v01.py')
RUNNER_LINE = "DESIGN_SHA = None   # filled at freezing (protocol/tpami_domain_runs_freeze_record_v01.json)\n"
WIKI_EVIDENCE = 'evidence/tpami_main_wiki_v01'   # the frozen Wikipedia analysis' outputs, one folder per family
WIKI_STATUS = 'passed_tpami_main_wiki_descriptive_analysis'
WIKI_RECORD = 'protocol/tpami_main_wiki_freeze_record_v01.json'   # frozen Wikipedia analysis script and plan SHA-256
# Second attempt: pinned in addition to OTHERS. The training builder runs the templates of the first two through
# scripts/build_tpami_lr_pilot_colab_v01.py; the domain analysis imports the third and reads the fourth.
SECOND_OTHERS = ('scripts/build_scientific_colab_bundle_v01.py', 'scripts/build_controlled_colab_bundle_v02.py',
                 'scripts/tpami_domain_common_v01.py', WIKI_RECORD)
# Second attempt: outputs of later steps in dist/ and notebooks/ (bundles, their manifests and instructions, session
# notebooks of a station domain); none may exist when the design is frozen.
DELIVERABLE = re.compile(r'^(?:pretraining_exposure_(?:gradpred|tpami)_domain_(?:usgs|ghcn)_v01\.zip'
                         r'|(?:gradpred|tpami)_domain_bundle_manifest_(?:usgs|ghcn)_v01\.json'
                         r'|START_HERE_[A-Z_]*_(?:usgs|ghcn)_v01\.txt'
                         r'|\d\d_colab_(?:gradpred|tpami)_domain_[a-z0-9]+_(?:usgs|ghcn)(?:_[ab])?_v01\.ipynb)$')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def replaced(text, old, new, name):
    require(text.count(old) == 1, f'Expected exactly one occurrence in {name}: {old.strip()}')
    return text.replace(old, new)


def replace_line(text, prefix, new, name):
    lines = text.splitlines(keepends=True)
    hits = [i for i, l in enumerate(lines) if l.startswith(prefix)]
    require(len(hits) == 1, f'Expected exactly one line starting with {prefix!r} in {name}')
    lines[hits[0]] = new
    return ''.join(lines)


def world_keys(man):
    """The worlds of a manifest in key order, as scripts/run_tpami_domain_v01.world_names lists them: world_01..world_W,
    or the manifest's world_keys (worlds of the second attempt: a world left out is not listed)."""
    keys = man.get('world_keys')
    if keys is None:
        return [f'world_{i:02d}' for i in range(1, int(man['worlds']) + 1)]
    keys = list(keys)
    require(all(isinstance(k, str) and re.fullmatch(r'world_(0[1-9]|1[0-6])', k) for k in keys),
            'The world keys of the manifest are not names world_01..world_16')
    return keys


def deliverables(root):
    """Outputs of later steps of a station domain that exist in dist/ and notebooks/ (second attempt)."""
    return sorted(f'{folder}/{p.name}' for folder in ('dist', 'notebooks') if (root / folder).is_dir()
                  for p in (root / folder).iterdir() if DELIVERABLE.match(p.name))


def domain_pins(root, d, domain):
    """Check one domain's formal worlds against its frozen design and return the pins."""
    fr = json.loads((root / f'protocol/{domain}_freeze_record_v01.json').read_text())
    design_path = root / fr['design']['path']
    require(sha(design_path) == fr['design']['sha256'], f'The {domain} design differs from its freeze record')
    require(json.loads(design_path.read_text())['status'] == 'frozen_before_formal_acquisition', f'The {domain} design is not frozen')
    wdir = root / d['domains'][domain]['worlds']
    man_path = wdir / 'manifest.json'
    require(man_path.is_file(), f'No formal worlds for {domain}: {man_path}')
    man = json.loads(man_path.read_text())
    require(man['domain'] == domain and man['mode'] == 'formal' and man.get('status') == 'built', f'The {domain} worlds are not formal and built')
    require(man['design_sha256'] == fr['design']['sha256'], f'The {domain} worlds were built from another design')
    worlds = world_keys(man)
    require(worlds and all((wdir / w / 'world_metadata.json').is_file() for w in worlds), f'World metadata missing for {domain}')
    require(len(worlds) == int(man['worlds']) and worlds == sorted(set(worlds)) and {rel.split('/')[0] for rel in man['files']} == set(worlds),
            f'The worlds listed by the {domain} manifest differ from the worlds its files belong to')
    present = {p.relative_to(wdir).as_posix() for p in wdir.rglob('*') if p.is_file()} - {'manifest.json'}
    require(present == set(man['files']), f'The {domain} worlds folder holds other files than its manifest lists: '
            + ', '.join(sorted(present ^ set(man['files']))[:5]))
    for rel, digest in man['files'].items():
        require(sha(wdir / rel) == digest, f'{domain} world file differs from its manifest: {rel}')
    cand = root / d['domains'][domain]['acquisition'] / 'candidates.json'
    require(cand.is_file(), f'No candidates.json in the {domain} acquisition: {cand}')
    return dict(manifest_sha256=sha(man_path), world_metadata_sha256={w: sha(wdir / w / 'world_metadata.json') for w in worlds},
                candidates_sha256=sha(cand)), len(worlds)


def wikipedia_pins(root, families):
    """Each family's RESULT.json and DRAWS.npz of the frozen Wikipedia analysis (the analysis' cross-domain tau ratio
    reads them): both must exist, and RESULT.json must be a passed Wikipedia result of that family, written by the
    frozen Wikipedia analysis script under the frozen plan (the SHA-256 of both in the Wikipedia freeze record), naming
    this DRAWS.npz."""
    require((root / WIKI_RECORD).is_file(), 'No Wikipedia freeze record: ' + WIKI_RECORD)
    wiki = json.loads((root / WIKI_RECORD).read_text())
    pins = {}
    for family in families:
        paths = dict(result=f'{WIKI_EVIDENCE}/{family}/RESULT.json', draws=f'{WIKI_EVIDENCE}/{family}/DRAWS.npz')
        missing = [p for p in paths.values() if not (root / p).is_file()]
        require(not missing, f'Wikipedia evidence of {family} missing (input of the cross-domain tau ratio): ' + ', '.join(missing))
        res = json.loads((root / paths['result']).read_text())
        require(res.get('status') == WIKI_STATUS and res.get('family') == family
                and (res.get('draws_file') or {}).get('sha256') == sha(root / paths['draws']),
                f'Wikipedia evidence of {family} is not a passed Wikipedia result of that family with its DRAWS.npz: {paths["result"]}')
        require(res.get('analysis_script_sha256') == wiki['analysis_script_sha256'] and res.get('plan_sha256') == wiki['plan_sha256'],
                f'Wikipedia evidence of {family} was not written by the frozen Wikipedia analysis and plan ({WIKI_RECORD}): {paths["result"]}')
        pins[family] = {k: dict(path=p, sha256=sha(root / p)) for k, p in paths.items()}
    return pins


def freeze(root=ROOT, now=None):
    """Everything is computed in memory and checked first; files are written only at the end, the record last."""
    import station_domains_v02 as AM
    root = Path(root)
    require(not (root / RECORD).exists(), 'Already frozen: ' + RECORD)
    second = AM.started(root)
    others = OTHERS + (SECOND_OTHERS if second else ())
    missing = [p for p in (DESIGN, PLAN, RUNNER, ANALYSIS) + others if not (root / p).is_file()]
    require(not missing, 'Missing files: ' + ', '.join(missing))
    design, plan = json.loads((root / DESIGN).read_text()), json.loads((root / PLAN).read_text())
    require(design['status'] == 'draft_not_frozen' and plan['status'] == 'draft_not_frozen', 'Design or plan is not a draft')
    domains = AM.freeze_domains(DOMAINS, root)
    amendment = AM.section(root, domains)
    if second:
        AM.check_design_paths(design, DOMAINS)          # both domains: a domain admitted later runs under this design as well
        later = [p for p in (AM.INPUT_PINS.format(domain=dom) for dom in DOMAINS) if (root / p).exists()]
        require(not later, 'A record of input pins exists before the freeze of the design: ' + ', '.join(later))
        early = [dom for dom in DOMAINS if dom not in domains and design['input_pins'].get(dom) is not None]
        require(not early, 'The draft holds input pins of a domain that is not admitted: ' + ', '.join(early))
        outputs = AM.SA.later_outputs(root) + deliverables(root)
        require(not outputs, 'Outputs of later steps exist before the freeze of the design: ' + ', '.join(outputs))
    pins, worlds = {}, {}
    for domain in domains:
        pins[domain], worlds[domain] = domain_pins(root, design, domain)
    wiki = wikipedia_pins(root, design['families'])
    utc = now or datetime.now(timezone.utc).isoformat()
    if second:                                          # what every later step requires of the frozen design (station_domains_v02.input_pins)
        for domain in domains:
            adm, spec = AM.SA.admission(domain, root), AM.SA.SPEC[domain]
            require(AM.utc(adm['created_utc']) < AM.utc(utc), f'The freeze of the design must follow the admission of {domain}')
            require(pins[domain]['manifest_sha256'] == adm['evidence'][spec['worlds'] + '/manifest.json']
                    and sorted(pins[domain]['world_metadata_sha256']) == adm['world_keys']
                    and pins[domain]['candidates_sha256'] == adm['evidence'].get(spec['acquisition'] + '/candidates.json'),
                    f'The worlds or the candidate file of {domain} are not those its admission names')
    design['input_pins'].update(pins)
    design.update(status='frozen_before_domain_runs', frozen_utc=utc)
    if amendment is not None:
        design[AM.section_key(root)] = amendment
    design_text = json.dumps(design, indent=1, ensure_ascii=False) + '\n'
    h = lambda text: hashlib.sha256(text.encode()).hexdigest()
    design_sha = h(design_text)
    runner_text = replaced((root / RUNNER).read_text(), RUNNER_LINE,
                           f"DESIGN_SHA = '{design_sha}'  # frozen design (protocol/tpami_domain_runs_freeze_record_v01.json)\n", RUNNER)
    plan.update(status='frozen_before_domain_predictions', frozen_utc=utc)
    plan_text = json.dumps(plan, indent=1, ensure_ascii=False) + '\n'
    plan_sha = h(plan_text)
    analysis_text = replace_line((root / ANALYSIS).read_text(), 'PLAN_SHA = None', f"PLAN_SHA = '{plan_sha}'  # frozen domain plan\n", ANALYSIS)
    record = dict(record_id='tpami_domain_runs_freeze_record_v01', created_utc=utc,
                  design=dict(path=DESIGN, sha256=design_sha), runner_sha256=h(runner_text), plan_sha256=plan_sha,
                  analysis_script_sha256=h(analysis_text), input_pins=pins, worlds=worlds, wikipedia_inputs=wiki,
                  files={p: sha(root / p) for p in others + tuple(AM.pinned(root, domains))},
                  note=('Frozen after the formal worlds of both station domains were built and before any domain job. The runner '
                        'refuses real jobs unless the design SHA-256 equals DESIGN_SHA; the analysis script refuses to run unless '
                        'its SHA-256 equals analysis_script_sha256 here and, outside its test mode, reads only the worlds and '
                        'candidates.json pinned in input_pins and the Wikipedia files pinned in wikipedia_inputs; later changes '
                        'to any file above are deviations reported with both versions.'))
    if amendment is not None and amendment['case'] == 'B':
        record['note'] = record['note'].replace(
            'Frozen after the formal worlds of both station domains were built',
            f"Frozen under the single-domain amendment after the formal worlds of {amendment['continuing_domain']} were built and the "
            f"world build of {amendment['stopped_domain']} ended with its predefined stop ({amendment['stop_rule']}, {amendment['stop_branch']})")
    if second:
        record['note'] = replaced(
            record['note'], 'Frozen after the formal worlds of both station domains were built and before any domain job.',
            f"Frozen under the second attempt of the station domains ({amendment['rules']['path']}) after the formal worlds of "
            f"{' and '.join(domains)} were admitted and before any domain job; a station domain admitted later adds its record of "
            f"input pins ({AM.INPUT_PINS.format(domain='<domain>')}) and changes no rule.", 'the note of the freeze record')
    if amendment is not None:
        record[AM.section_key(root)] = amendment
    for rel, text in ((DESIGN, design_text), (RUNNER, runner_text), (PLAN, plan_text), (ANALYSIS, analysis_text),
                      (RECORD, json.dumps(record, indent=1) + '\n')):
        (root / rel).write_text(text)
    require(sha(root / DESIGN) == design_sha and sha(root / PLAN) == plan_sha and sha(root / RUNNER) == record['runner_sha256']
            and sha(root / ANALYSIS) == record['analysis_script_sha256'], 'Written files differ from the recorded hashes')
    return record


def main():
    rec = freeze()
    print(json.dumps(dict(design_sha256=rec['design']['sha256'], plan_sha256=rec['plan_sha256'], worlds=rec['worlds'],
                          record_sha256=sha(ROOT / RECORD)), indent=1))


if __name__ == '__main__':
    main()
