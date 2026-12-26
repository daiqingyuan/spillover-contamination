"""Copy the five task directories that the evaluation uses from allegro-lab/hubble at the pinned commit.

Every file is fetched from raw.githubusercontent.com at commit f9abf4b7 and checked against its git blob id.
Files are copied unchanged, except that each task YAML gains one line under dataset_kwargs:
    revision: "<pinned dataset revision>"
The record lists, per file, the blob id, the SHA-256 of the original and of the copy, and the inserted line.

    python3 -I scripts/hubble_eval_prepare_tasks_v01.py --out <new directory> --record <record.json>
"""
import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hubble_eval_common_v01 as C  # noqa: E402

FILES = {
    'hellaswag_hubble/README.md': '9fdbac13581c06430b63248514b7cf5c9610c220',
    'hellaswag_hubble/hellaswag.yaml': 'c147ea02e39927f8e9b1071433465e1241344e4c',
    'hellaswag_hubble/utils.py': 'a4d14a61ad48ba4272e394d6bf3b9d18456bf13a',
    'mmlu_hubble/mmlu_hubble.yaml': '437dcc8e3ba872c461829e7af8f914494bcbed7a',
    'mmlu_hubble/utils.py': '19081c09148ad375df202cd9d33c56a1c4188762',
    'piqa_hubble/README.md': 'e0d7d05d99fee62fed27374e5cf9f2daee9032b8',
    'piqa_hubble/piqa.yaml': 'ef333e293e4158abc2972771a10f60320180d4c8',
    'piqa_hubble/utils.py': '89b6309d36aacd3b0527ae6c32e2116fac451a2b',
    'popqa_hubble/README.md': '1722b709886b938ded164ad0eee260a2e0f6b78e',
    'popqa_hubble/popqa_hubble.yaml': '2337ff19f8427491442165a015cb63463cfc0184',
    'popqa_hubble/utils.py': '94fd97e98d945299d295b82389ceb2095ab3dad6',
    'winogrande_hubble/README.md': 'd763dffc02ada2e9c619e3ab74423f81dd368d8a',
    'winogrande_hubble/utils.py': '5fb045ade7b9175f4253b165dfe06f679d11b2ed',
    'winogrande_hubble/winogrande_hubble_infill.yaml': 'a015029e471c370e4b29a5a25c2e4bd31e8a6be0',
    'winogrande_hubble/winogrande_hubble_infill_on_mcq.yaml': '0ad8ce8d07509539532f67ac93b011747d44b38d',
    'winogrande_hubble/winogrande_hubble_mcq.yaml': 'b54e05c33a64cb337a1e4862d21bc5c2ce6b6485',
    'winogrande_hubble/winogrande_hubble_mcq_on_infill.yaml': '7123df333abe6c52eba30641a3b686656271c836',
}
YAML_TASK = {
    'hellaswag_hubble/hellaswag.yaml': 'hellaswag_hubble',
    'mmlu_hubble/mmlu_hubble.yaml': 'mmlu_hubble',
    'piqa_hubble/piqa.yaml': 'piqa_hubble',
    'popqa_hubble/popqa_hubble.yaml': 'popqa_hubble',
    'winogrande_hubble/winogrande_hubble_infill.yaml': 'winogrande_hubble_infill',
    'winogrande_hubble/winogrande_hubble_infill_on_mcq.yaml': 'winogrande_hubble_infill_on_mcq',
    'winogrande_hubble/winogrande_hubble_mcq.yaml': 'winogrande_hubble_mcq',
    'winogrande_hubble/winogrande_hubble_mcq_on_infill.yaml': 'winogrande_hubble_mcq_on_infill',
}
URL = 'https://raw.githubusercontent.com/allegro-lab/hubble/{commit}/hubble-lm-eval-tasks/{path}'


def blob_id(data):
    return hashlib.sha1(b'blob %d\x00' % len(data) + data).hexdigest()


def add_revision(text, task, revision):
    lines = text.split('\n')
    assert lines.count('dataset_kwargs:') == 1, task
    assert sum(1 for l in lines if l.lstrip().startswith('revision:')) == 0, task
    assert sum(1 for l in lines if l.startswith('task: ')) == 1 and f'task: {task}' in lines, task
    i = lines.index('dataset_kwargs:')
    new_line = f'  revision: "{revision}"'
    return '\n'.join(lines[:i + 1] + [new_line] + lines[i + 1:]), i + 2, new_line


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True, help='new directory; receives hubble-lm-eval-tasks/')
    ap.add_argument('--record', required=True)
    a = ap.parse_args()
    out = Path(a.out) / 'hubble-lm-eval-tasks'
    out.mkdir(parents=True, exist_ok=False)
    record = dict(source=f'github.com/allegro-lab/hubble at commit {C.HUBBLE_COMMIT}, directory hubble-lm-eval-tasks',
                  rule='files copied unchanged; each task YAML gains the line revision: "<dataset revision>" '
                       'directly under dataset_kwargs:', files={})
    for path, blob in FILES.items():
        with urllib.request.urlopen(URL.format(commit=C.HUBBLE_COMMIT, path=path), timeout=60) as r:
            data = r.read()
        if blob_id(data) != blob:
            raise SystemExit(f'blob id differs for {path}')
        entry = dict(git_blob=blob, original_bytes=len(data), original_sha256=hashlib.sha256(data).hexdigest())
        if path in YAML_TASK:
            task = YAML_TASK[path]
            revision = C.DATASETS[C.TASKS[task]['dataset']]['revision']
            text, line_no, line = add_revision(data.decode('utf-8'), task, revision)
            data = text.encode('utf-8')
            entry.update(task=task, inserted_line_number=line_no, inserted_line=line)
        dest = out / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        entry.update(copy_bytes=len(data), copy_sha256=hashlib.sha256(data).hexdigest())
        record['files'][path] = entry
    Path(a.record).write_text(json.dumps(record, indent=1) + '\n')
    print('copied', len(record['files']), 'files to', out)


if __name__ == '__main__':
    main()
