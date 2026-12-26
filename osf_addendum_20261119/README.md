# Addendum to registration osf.io/f8up7: continuation of one station domain when the other stops by its predefined world-count rule

Frozen on 2026-11-18T09:45:46.314762+00:00 UTC, before the OSF registration of this addendum and before any formal request of either station domain (USGS streamflow, GHCN daily temperature). Earlier addenda: https://osf.io/dyg8e, https://osf.io/hkcs6, https://osf.io/gfn5z, https://osf.io/twqfg, https://osf.io/2pk5x.

## What is fixed here

- Rules: `protocol/single_domain_amendment_v01.json`, SHA-256 `145ba201f80b1e5b6d77cde6062d6c0a611bb84f4d5d3755bbd26e38b010c2c4`.
- Freeze record: `protocol/single_domain_amendment_freeze_record_v01.json`, SHA-256 `a922dedea96364f8704fd3b2ce38a3f36a81ef10f56f3c1c2a5d6697866ba24b`; it pins the rules, `scripts/station_domain_set_v01.py`, `scripts/formal_launch_v01.py` and `scripts/single_domain_gate_v01.py`, and records the SHA-256 of the changed scripts, the tests, the test log and the equivalence result.

## Why

A stop of a station domain at world building by its predefined rules. The registered rules state how the stopped domain is handled; the scripts of the registered flow require both station domains from the freeze of the domain-run design on. This amendment states when the other domain continues alone, and what is reported then.

## Principles (2026-11-18)

1. Both station domains qualify: the registered flow applies unchanged.
2. Only one domain cannot form valid worlds under its predefined stop rule while the other passes every check on its own: the other domain may continue alone under this amendment.
3. A problem of shared code, of a freeze record or of data integrity, or a leak of unclear cause: work stops for investigation, and the other domain is not released automatically.
4. A stop that failed requests could have changed is case C. Only a duplicate shown to come from the original public data could be considered for case B; in this version every leak-check stop is case C.
5. A domain that runs to the end with results that do not support the hypotheses has not failed: it enters G2 under the registered rules.
6. Both station domains stop: no station world is trained, and G2 cannot be evaluated.
7. One evaluable station domain: G2 is recorded as 'the registered two-domain G2 cannot be evaluated in full'; the continuing domain is reported with the registered estimands, thresholds and intervals; the stopped domain is reported with the reason of its stop, not as a failure to replicate; the wind domain does not take its place.
8. The order prediction archive < OSF registration < first training is kept; no frozen file is overwritten; no check of the two-domain flow is disabled. The four unfrozen scripts that required both station domains take the domains from one module that applies this amendment (implementation).

## When the amendment is in force

- The amendment is in force when the launch record data/domains_v01/formal_launch_v01.json names the registration record protocol/single_domain_amendment_registration_v01.json with its SHA-256. The launch record is written once, exclusively, by scripts/formal_launch_v01.py at the first formal start of either station domain, and never changed by later starts; every start, first or later, appends one line (UTC time, domain, arguments, SHA-256 of the launch record) to data/domains_v01/formal_launches_v01.jsonl and then replaces its process with the frozen acquisition script, with the same arguments and environment.
- The launch script names the registration record only after checking it: the amendment frozen (protocol/single_domain_amendment_freeze_record_v01.json; every file it pins unchanged); the registration record giving the URL of the OSF registration, the registered files with their SHA-256 (this amendment and its freeze record) and a remote check that downloaded the registered files from OSF and found the same SHA-256; and the order freeze < registration submitted <= registration effective <= remote check < launch record. A registration record that exists and fails these checks stops the launch script before any formal request.
- Without a launch record, or with one that names no registration, the amendment is not in force: the registered two-domain flow applies unchanged and no gate record may exist.
- A launch record that names a registration record that later fails these checks makes every later step refuse; nothing falls back to either flow.

## The gate

- When: After the world builds of both station domains have ended (each wrote its worlds manifest or ended with a builder message of stop_rules_quoted) and the A report of every built domain is written (data/domains_v01/<domain>/a_removed_v01.json); before the freeze of the domain-run design and before any emulation or training output.
- Procedure: Without --write the script reports only what the decision needs (whether the amendment is in force; per domain whether the acquisition finished and which worlds manifest, worlds folder and A report exist) and decides nothing. With --write, run once, it runs every check, decides the case, creates protocol/single_domain_gate_record_v01.json exclusively (an existing record is never replaced, also by a run that decided at the same time) and only then prints the decision. A written record stands: the gate refuses to run again.
- Record: Case, reasons, the B0 findings (order and records), details per domain, the evidence files with their SHA-256 (per domain the acquisition report, candidates, screening log, passed pairs, request, failure and error logs, reserve-station failures and formal start where they exist, the worlds manifest and the A report where they exist; the launch record and the launch log), the SHA-256 of the gate script, the amendment freeze record, the registration record and the launch record, and the numpy and Python versions.

## Conditions

- B0: Order: amendment frozen < OSF registration submitted <= effective <= remote check < launch record < every formal request of either domain.
- B0: Every formal request record of both domains is later than the launch record: raw/requests.jsonl apart from the copies of the snapshot pinned by the domain's freeze record (they keep the snapshot's own time and are checked under B4), raw/failures.jsonl and raw/errors.jsonl. These logs are written after a response or failure, so their times bound the sending of a request from above only.
- B0: The GHCN formal start (raw/formal_start.json, written once at the first formal start and reused after restarts) is later than the launch record; a GHCN acquisition with formal records or its report has a readable formal start.
- B0: No launch in the launch log is earlier than the launch record; every domain with request records has a logged launch before its first record.
- B0, records whose times cannot be checked: A line of a request log of either domain (raw/requests.jsonl, raw/failures.jsonl, raw/errors.jsonl) that is not JSON or lacks its UTC time; a line of the launch log that is not JSON, lacks its station domain or UTC time, or names another launch record than the launch record as it is; a GHCN acquisition with formal records or its report but no readable raw/formal_start.json.
- B0, order failures: Readable records showing a formal request record or the GHCN formal start not later than the launch record, a logged launch earlier than it, or a domain whose first request record precedes every logged launch of it.
- B1: The stopped domain wrote no worlds: no worlds folder.
- B2: A read-only offline replay of the frozen world builder (scripts/prepare_station_worlds_v01.py, unchanged, in the gate's process) on the saved acquisition ends with the message 'Fewer than 8 worlds can be filled: the domain stops (no rule is changed)'. The replay serves cached responses and recorded failures only; it sends no request and writes no file. A replay that needs a request that is neither cached nor a recorded failure, ends with another error, builds the worlds, or meets a station failure the acquisition had not recorded does not meet B2.
- B3 (too few candidate pairs): Fewer than 256 passed pairs. The candidate and screening records are complete (acquisition report exhausted; the screening log covers every candidate pair once, in the order of the candidate list; the passed pairs equal the passed entries of the screening log), and floor((passed pairs + pairs left unjudged by a failed request) / 32) < 8.
- B3 (too few reserves): At least 256 passed pairs and W falls below 8 while the reserves are assigned: the domain has no failed request at all (no record in raw/failures.jsonl, no screening entry with a fetch error, no reserve-station failure). With any failed request it is case C: the frozen builder removes the stations of failed screening requests from the reserve pool before the first round, so earlier failures can shrink the pool or change the evaluation stations.
- B3 (leak stop): Every leak-check stop is case C in this version (all three causes).
- B3 (ghcn deadline): Requests after the end of the 72-hour GHCN download window are fetch failures by design; the two rules above apply to them.
- B4: For both domains: the design, every code file and numpy equal the domain's freeze record; the acquisition is formal and finished; every failure record is of a type of the design rule fetch_failures; every cached response equals its request record in SHA-256 and size and every request record has its cached response; the snapshot records equal the snapshot pinned by the freeze record, one for one.
- B4: Cases B and both_stopped also need the request record, and so the time, of every cached response: no cached response without a request record and no leftover .part file. In case A both are listed in the gate record and tolerated, as the runbook (section 1) allows for an interrupted segment.
- B5: Every check the freeze of the domain-run design makes of a domain (scripts/freeze_tpami_domain_runs_v01.py, domain_pins: the design equal to its freeze record and frozen; formal worlds built from that design; every world file equal to the manifest; the metadata of every world; candidates.json), and the A report belongs to these worlds (same domain, formal mode, worlds_for_selected equal to the number of worlds).

## Precedence

- Every check runs before the case is decided (B0, B4 and B5 for both domains, the replay of every domain without worlds whose acquisition finished).
- 1. Records whose times cannot be checked (B0), or a failed integrity check of either domain (B4 apart from interruptions; B5 of a built domain; a worlds folder without a manifest): case C, whatever else holds.
- 2. Otherwise, order failures of readable records (B0) alone: not_applicable, the registered two-domain flow.
- 3. Otherwise, a stop that B1, B2 and B3 do not establish, or interruptions when fewer than two domains hold worlds: case C.
- 4. Otherwise A, B or both_stopped.
- A damaged record or another integrity problem thus stops the run even where the order of the launch alone would send it to the registered two-domain flow; only complete, readable evidence that the launch came too late, with both domains intact, gives not_applicable.

## Cases

| case | condition | gate record | later steps |
| --- | --- | --- | --- |
| not_in_force | in_force fails | none; none may exist | the registered two-domain flow |
| not_applicable | in force; readable records fail the order of B0, and both domains pass the integrity checks (B4 apart from interruptions, B5 for built domains, no worlds folder without a manifest) | written, with the order failures | both station domains with every check of the registered flow |
| A | both domains hold formal worlds; B4 and B5 hold for both | written | both station domains with every check of the registered flow |
| B | B5 holds for one domain; B1, B2 and B3 hold for the other; B4 holds for both | written, with the continuing and the stopped domain and the stop | the continuing domain alone (later_steps) |
| both_stopped | B1, B2 and B3 hold for both domains; B4 holds | written | every later step refuses; both domains are reported, no station world is trained, G2 cannot be evaluated |
| C | anything else (precedence), among it records whose times cannot be checked, a failed integrity check with or without an order failure, every leak-check stop and a built domain without its A report | written, with the reasons | every later step refuses; the cause is investigated, and any continuation is a separate decision reported as a deviation with its date and reason |

## Later steps

| step | registered flow | amendment in force |
| --- | --- | --- |
| domain-run freeze (scripts/freeze_tpami_domain_runs_v01.py) | both domains need formal worlds and candidates.json | cases A and not_applicable: both domains as registered; case B: only the continuing domain is checked and pinned, and the stopped domain keeps input_pins null, so the runner refuses every job of it; cases C and both_stopped, or no gate record: refused before any file is written. In force, the design and the freeze record carry the section station_domain_amendment (with the case), and the freeze record also pins the amendment, its freeze record, the registration record, the launch record and the gate record. |
| emulation bundle and its freeze (scripts/build_gradpred_domain_colab_v01.py, scripts/freeze_gradpred_domain_later_v01.py) | worlds manifests of both domains; six sessions (32-37) | the continuing domains; in case B the continuing domain's sessions keep their numbers, the stopped domain's sessions are listed in sessions_not_built, and the bundle freeze also pins the five records |
| scoring and comparison freezes, scoring, prediction archive | per domain | only the continuing domains |
| OSF registration of the prediction archive and its registration record (protocol/gradpred_osf_registration_v01.json) | domains lists both domains | case B: domains lists the continuing domain alone, and the same registration adds the gate record, whose SHA-256 the registration record names (single_domain_gate_record) |
| training bundle (scripts/build_tpami_domain_colab_v01.py) | the archive manifests of both domains | case B: the archive manifest of the continuing domain; before building, the registration record of its archive is checked: the URL of an OSF registration; the continuing domain alone; exactly ARCHIVE_MANIFEST.json, PREDICTIONS.json and REFERENCES.json, each with the SHA-256 of that file of the archive as it is; registered after the archive manifest was written; the gate record with its current SHA-256 |
| session verification, domain analysis, comparison | per session and domain | unchanged; the comparison checks archive manifest < registration < first training job or session of the continuing domain, as registered |

- A continuing domain with exactly 8 worlds has no session tirex_<domain>_b under the registered designs: two emulation sessions (fast3, tirex_a) and four training sessions (group a of each family).
- Failures at the emulation or training stage of the continuing domain follow the registered rerun rules; the other station domain is not used instead, and the stop of the stopped domain is not judged again.

## Reporting with one evaluable station domain

- G2 is recorded as 'the registered two-domain G2 cannot be evaluated in full'; it is not reported as passed or failed.
- The continuing domain is reported with the registered estimands, thresholds and intervals; the gradient prediction gives its statement for that domain as registered.
- The stopped domain is reported with its stop rule, the replay in the gate record and the acquisition counts; it is not reported as a failure to replicate; its gradient prediction reads 'not run: the domain stopped by its predefined rule', distinct from the registered 'not evaluable'.
- The wind domain stays a non-blind supplementary domain as registered; it does not replace the stopped domain and does not enter G2.
- Of the comparisons between station domains only that of the continuing domain with Wikipedia remains.

## Unchanged

- The station designs and their freeze records, the acquisition and world-building code they pin, and their stop rules (stop_rules_quoted).
- Every estimand, pooling rule, threshold, interval method and reading rule of the domain-run design, the domain analysis plan and the gradient-prediction design.
- The order: prediction archive written < OSF registration of the archive < first training job or session of the domain.
- The rerun and failure rules of the emulation and training stages (gradient-prediction design: completeness; domain-run design: failure_policy).

## Limits

- A formal acquisition started without the launch script is not recorded in the launch log. Without any launch record the amendment is not in force; a domain whose first record has no earlier logged launch fails B0. Not detectable: a later restart that bypassed the launch script after a logged launch, and a request sent before the launch record whose response was logged after it (for GHCN the formal start detects it; for USGS the runbook requires every formal start through the launch script).
- A deliberately edited gate record or evidence file: the checks of every later step (record of the frozen gate script, reasons fitting the case, the A reports of the continuing domains, unchanged evidence, gate record older than the domain-run freeze) detect many such edits but not every forgery; once the freeze records pin the gate record, a later change is detected.

## Files in the archive

| file | SHA-256 | role |
| --- | --- | --- |
| `protocol/single_domain_amendment_v01.json` | `145ba201f80b1e5b6d77cde6062d6c0a611bb84f4d5d3755bbd26e38b010c2c4` | the rules of this addendum |
| `protocol/single_domain_amendment_freeze_record_v01.json` | `a922dedea96364f8704fd3b2ce38a3f36a81ef10f56f3c1c2a5d6697866ba24b` | the freeze record |
| `evidence/single_domain_amendment_v01/EQUIVALENCE_v02.json` | `27a6bfe2d91f69220d6f0f53a1f9a9faa66899e01cc09a056e783ed97e25c55d` | test or equivalence result |
| `evidence/single_domain_amendment_v01/TESTS_v03.log` | `c78bcf1de4940e382fcc33bebcab2b6eb4d341f552c5fdbf4ebc4ddcc925dfce` | test or equivalence result |
| `scripts/build_gradpred_domain_colab_v01.py` | `b604789d7d46306741dae7052fb5b3641a0b4d57dc65347baf0cb9829c82a744` | changed: takes the station domains from the module |
| `scripts/build_tpami_domain_colab_v01.py` | `4677bdd6117620ffc1eb5620becf0ad9570ad5014dafe528063a086ecf1ff964` | changed: takes the station domains from the module; the registration check of case B |
| `scripts/check_single_domain_equivalence_v01.py` | `9a43a02879c3852a1ea890948dc481c36f4b26d8754ad6e2c57327e30c3a0783` | equivalence of the registered two-domain flow before and after the change while the amendment is not in force |
| `scripts/formal_launch_v01.py` | `76f8cd89746e261b0d5e80b2dbfdb10941ce9043be951675379dfafb6446ce5b` | launch record and launch log, then the frozen acquisition script in place of its process |
| `scripts/freeze_gradpred_domain_later_v01.py` | `635aa55f59c1eba68bed2bb6f965f2b7591a2993384470333b583569437a7f6f` | changed: takes the station domains from the module |
| `scripts/freeze_single_domain_amendment_v01.py` | `a7e2029549a4d56c37c110e11a278de6e4083bcf420bdbeb119c5ae5d863621d` | the freeze of this amendment: refuses after any formal request, any launch, registration or gate record, or when the test log or the equivalence result does not match the scripts as they are |
| `scripts/freeze_tpami_domain_runs_v01.py` | `81dedfb48001f18af304ffe5256cbcae51c5db0a04fbabfd09b4cecda174a9d2` | changed: takes the station domains from the module |
| `scripts/record_single_domain_registration_v01.py` | `78f3e5195b37f926bb232df22e9247e374c4cc39e2ca06197d4a99a3ac8bf811` | the registration record: the registered files with their SHA-256, downloaded again from the OSF registration and hashed (remote check); written before the launch record |
| `scripts/single_domain_gate_v01.py` | `14c1522f5cc0973ce1c9495c23cb216b8599ea9611bc46267019761612d6cc80` | preflight; every check, the decision by the precedence, the gate record created exclusively |
| `scripts/station_domain_set_v01.py` | `e2660a9cb763b7d0ec78513d406a871d7217eeff93b86135bdbd92845f87a829` | whether the amendment is in force; the station domains that continue, from the checked gate record; the section and the five records that later freeze records and manifests carry |
| `scripts/test_freeze_single_domain_amendment_v01.py` | `76029675bd5d9ce510a74ded518edb9065231b9d683c88bcfff72b09f3311a3f` | tests of the freeze of this amendment and of its registration record |
| `scripts/test_single_domain_gate_v01.py` | `9a8bf76ff64fa2fbb4c5e4c8982b122c650a31ba43dba24fa5ad7d1fe4d72954` | tests of the module, the launch script and the gate |
| `scripts/test_single_domain_paths_v01.py` | `4a44e983491be12060e91a13df3da5b6974421a5818d3eaedfc9b12e372d774a` | tests of the four changed scripts, with the gate followed by the real domain-run freeze |
| `evidence/single_domain_amendment_v01/drafts_before_amendment/freeze_tpami_domain_runs_v01.py` | `65b49e0b7737b212966352c88e84225fb26f0226ff6ad840161aefd32a0152bd` | the script before the amendment |
| `evidence/single_domain_amendment_v01/drafts_before_amendment/build_gradpred_domain_colab_v01.py` | `5811f7b866a13a8691ab61380ae52e262639fa8bc3913ccf6563832522542e40` | the script before the amendment |
| `evidence/single_domain_amendment_v01/drafts_before_amendment/freeze_gradpred_domain_later_v01.py` | `59594e8d95f164435d7a8024974ef5b8466f881e55e2ea2fd912fe385422f1bb` | the script before the amendment |
| `evidence/single_domain_amendment_v01/drafts_before_amendment/build_tpami_domain_colab_v01.py` | `f53d499d5a63e3c69890c1240112f4ee32207af7abf0d7b55e086bd26d048700` | the script before the amendment |
