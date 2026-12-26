#!/usr/bin/env python3
"""Build the OSF addendum package (replication reading rules of the three additional domains).

Run from the project root:
    python3 scripts/build_osf_addendum_v01.py [--out osf_addendum_20261109]

Inputs (read only): protocol/tpami_domain_analysis_plan_v01.json (current draft) and the registered package
osf_registration_20261109/ (its MANIFEST.json, its copy of the plan, its zip). The output folder must already hold the
hand-written README.md, OSF_ADDENDUM_TEXT_en.md and OSF_ADDENDUM_STEPS_zh.md. The script writes files/,
REPLICATION_READING_RULES_v01.md, MANIFEST.json and TPAMI_domains_addendum_20261109.zip into the output folder, then fills
the archive's SHA-256 into the two text files. It refuses to run when the archive already exists, and changes no other file.
"""
import argparse
import datetime
import hashlib
import json
import os
import shutil
import sys
import zipfile

PLAN = 'protocol/tpami_domain_analysis_plan_v01.json'
PLAN_SHA = '35ab9d55c36a74a5b764bfbeafccbb2defea799c50cbb408444c159815484246'
REG_DIR = 'osf_registration_20261109'
REG_ZIP = 'TPAMI_domains_preregistration_20261109.zip'
REG_ZIP_SHA = 'e1ac6e077a6977a16b1e225802887ce1530ca44674d74636884c116fb5aab931'
REG_PLAN_SHA = '3674b996926a77aaf6171b7e4d0c7268f3da5770a9b5cf11bba71d293472e899'
ZIP_NAME = 'TPAMI_domains_addendum_20261109.zip'
ZIP_TIME = (2026, 11, 9, 0, 0, 0)
ORDER = ['added', 'unit', 'near_spillover', 'cluster_check', 'far_spillover', 'audit_bias', 'no_new_tests',
         'explaining_strength', 'non_replication', 'wind']
HAND_WRITTEN = ['README.md', 'OSF_ADDENDUM_TEXT_en.md', 'OSF_ADDENDUM_STEPS_zh.md']


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def key_diff(a, b, path=''):
    """Key-level comparison of two JSON values: added, removed and changed paths."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            p = path + '/' + k
            if k not in a:
                out.append({'op': 'added', 'path': p})
            elif k not in b:
                out.append({'op': 'removed', 'path': p})
            else:
                out += key_diff(a[k], b[k], p)
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += key_diff(x, y, '%s/%d' % (path, i))
        return out
    return [] if a == b else [{'op': 'changed', 'path': path or '/'}]


def fail(msg):
    sys.exit('build_osf_addendum_v01: ' + msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='osf_addendum_20261109')
    args = ap.parse_args()
    out = args.out

    for name in HAND_WRITTEN:
        if not os.path.isfile(os.path.join(out, name)):
            fail('missing hand-written file ' + os.path.join(out, name))
    if os.path.exists(os.path.join(out, ZIP_NAME)):
        fail('archive already exists; refusing to rebuild')

    if sha(PLAN) != PLAN_SHA:
        fail('current plan SHA-256 differs from the expected draft ' + PLAN_SHA)
    reg_plan = os.path.join(REG_DIR, 'files', PLAN)
    if sha(reg_plan) != REG_PLAN_SHA:
        fail('registered copy of the plan differs from ' + REG_PLAN_SHA)
    if sha(os.path.join(REG_DIR, REG_ZIP)) != REG_ZIP_SHA:
        fail('registered archive differs from ' + REG_ZIP_SHA)
    with zipfile.ZipFile(os.path.join(REG_DIR, REG_ZIP)) as z:
        zipped = [n for n in z.namelist() if n.endswith(PLAN)]
        if len(zipped) != 1 or hashlib.sha256(z.read(zipped[0])).hexdigest() != REG_PLAN_SHA:
            fail('the plan inside the registered archive differs from ' + REG_PLAN_SHA)
    with open(os.path.join(REG_DIR, 'MANIFEST.json'), encoding='utf-8') as f:
        reg_manifest = json.load(f)
    if reg_manifest['files'].get(PLAN) != REG_PLAN_SHA:
        fail('registered MANIFEST.json lists another plan SHA-256')
    others = {p: h for p, h in reg_manifest['files'].items() if p != PLAN}
    changed = sorted(p for p, h in others.items() if not os.path.isfile(p) or sha(p) != h)
    if changed:
        fail('registered files changed since the registration: ' + ', '.join(changed))

    with open(reg_plan, encoding='utf-8') as f:
        old = json.load(f)
    with open(PLAN, encoding='utf-8') as f:
        new = json.load(f)
    diff = key_diff(old, new)
    if diff != [{'op': 'added', 'path': '/replication_criteria'}]:
        fail('unexpected plan changes: ' + json.dumps(diff))
    block = new['replication_criteria']
    if list(block) != ORDER:
        fail('unexpected keys in replication_criteria: ' + json.dumps(list(block)))

    checked_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    files_dir = os.path.join(out, 'files')
    os.makedirs(os.path.join(files_dir, 'protocol'), exist_ok=True)
    shutil.copyfile(PLAN, os.path.join(files_dir, PLAN))
    if sha(os.path.join(files_dir, PLAN)) != PLAN_SHA:
        fail('copy of the plan differs from the source')

    with open(os.path.join(files_dir, 'replication_criteria_v01.json'), 'w', encoding='utf-8') as f:
        json.dump({'source': PLAN, 'source_sha256': PLAN_SHA, 'json_pointer': '/replication_criteria',
                   'replication_criteria': block}, f, ensure_ascii=False, indent=1)
        f.write('\n')

    with open(os.path.join(files_dir, 'PLAN_CHANGE_vs_registration_v01.json'), 'w', encoding='utf-8') as f:
        json.dump({
            'registration': 'https://osf.io/f8up7',
            'registered_archive': REG_ZIP, 'registered_archive_sha256': REG_ZIP_SHA,
            'plan': PLAN, 'registered_plan_sha256': REG_PLAN_SHA, 'current_plan_sha256': PLAN_SHA,
            'key_level_changes': diff,
            'method': 'recursive comparison of the two JSON documents: keys added, removed or with a changed value',
            'other_registered_files': {'n': len(others), 'unchanged': len(others) - len(changed),
                                       'checked_against': REG_DIR + '/MANIFEST.json'},
            'checked_utc': checked_utc}, f, ensure_ascii=False, indent=1)
        f.write('\n')

    lines = ['# Replication reading rules (verbatim)', '',
             'Each entry below is printed unchanged from files/replication_criteria_v01.json, a verbatim copy of the block',
             '`replication_criteria` of %s (SHA-256 %s). The JSON is authoritative.' % (PLAN, PLAN_SHA), '']
    for k in ORDER:
        lines += ['## ' + k, '', block[k], '']
    with open(os.path.join(out, 'REPLICATION_READING_RULES_v01.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))

    members = ['README.md', 'REPLICATION_READING_RULES_v01.md', 'files/PLAN_CHANGE_vs_registration_v01.json',
               'files/protocol/tpami_domain_analysis_plan_v01.json', 'files/replication_criteria_v01.json']
    manifest = {'created_utc': checked_utc, 'n_files': len(members),
                'files': {m: sha(os.path.join(out, m)) for m in members}}
    with open(os.path.join(out, 'MANIFEST.json'), 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
        f.write('\n')

    zpath = os.path.join(out, ZIP_NAME)
    with zipfile.ZipFile(zpath, 'w') as z:
        for m in sorted(members + ['MANIFEST.json']):
            info = zipfile.ZipInfo(m, date_time=ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            with open(os.path.join(out, m), 'rb') as f:
                z.writestr(info, f.read())
    zsha = sha(zpath)

    for name, token, value in [('OSF_ADDENDUM_TEXT_en.md', '{{ZIP_SHA256}}', zsha),
                               ('OSF_ADDENDUM_STEPS_zh.md', '{{ZIP_SHA256_SHORT}}', zsha[:16])]:
        p = os.path.join(out, name)
        with open(p, encoding='utf-8') as f:
            text = f.read()
        if text.count(token) != 1:
            fail('placeholder %s not found exactly once in %s' % (token, name))
        with open(p, 'w', encoding='utf-8') as f:
            f.write(text.replace(token, value))

    print(json.dumps({'archive': zpath, 'archive_sha256': zsha, 'archive_bytes': os.path.getsize(zpath),
                      'manifest': manifest['files'], 'key_level_changes': diff,
                      'other_registered_files_unchanged': len(others) - len(changed)}, indent=1))


if __name__ == '__main__':
    main()
