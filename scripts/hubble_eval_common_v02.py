"""Pins, task table and small helpers shared by the scripts of the Hubble 1B/100B evaluation (design v04).

Standard library only, so that the notebook driver can import it outside the evaluation environment.
"""
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

DESIGN = 'protocol/HUBBLE_STANDARD_CONTROL_EVAL_DESIGN_v04_en.md'
LOCK_FILE = 'protocol/HUBBLE_STANDARD_CONTROL_EVAL_requirements_draft_v01.txt'
TASK_DIR = 'data/hubble_eval_v01/task_config/hubble-lm-eval-tasks'
MAPPING_DIR = 'data/hubble_eval_v01/mapping'
TASK_CONFIG_RECORD = 'data/hubble_eval_v01/TASK_CONFIG_RECORD.json'
RUNS_NAME = 'hubble_eval_v02'  # runs/<RUNS_NAME> on Drive: self-check markers, sessions, evaluation, export
PUBLIC_TABLE = ('data/hubble_table_reanalysis_v01/raw/github/allegro-lab__hubble/'
                'f9abf4b7cf75eef99053f9325a94ca1d20628d74/plotting_data/testset.csv')
PUBLIC_TABLE_SHA256 = '48a9b1727b7cfe3eac1f88a7443641e9534c1c2565f60eb66585b9f72fb8b679'
PUBLIC_TABLE_MODEL_P = 'allegrolab__hubble-1b-100b_toks-perturbed-hf'

LM_EVAL_COMMIT = 'a7ca04353fe1ff967f6c5b631bc31a10a6943b23'
HUBBLE_COMMIT = 'f9abf4b7cf75eef99053f9325a94ca1d20628d74'
SEED_ARG = '0,1234,1234,1234'
BATCH_SIZE = '32'
DEVICE = 'cuda:0'

# Exact commits of the four models (the commits that the tag step48000 pointed to on 2026-12-17); no other revision is used.
MODELS = {
    'P': dict(repo='allegrolab/hubble-1b-100b_toks-perturbed-hf', tag='step48000',
              commit='2fda16ba79f0bc849315a14c6df452656eb08ed5',
              weights_sha256='aaf90ea6274c96e6b03bdd4df0dfccd583f3ffd898d16a6acaa8a8847ca033cf'),
    'S': dict(repo='allegrolab/hubble-1b-100b_toks-standard-hf', tag='step48000',
              commit='4dbee5621774cc673f602aa8da787f8ea5f5924c',
              weights_sha256='060bd62b13ebbdf38643b0b9fb3d3bb8f6e8be7fcd2589334f9ad86448979994'),
    'C1': dict(repo='allegrolab/hubble-1b-100b_toks-interference_copyright-hf', tag='step48000',
               commit='7a0e50957d85ead3c5344d389bd7438c3f28370e',
               weights_sha256='58899d820d843a7bdcc452691518a3e96f0552231d7226eb1cb8c56589e9e9cd'),
    'C2': dict(repo='allegrolab/hubble-1b-100b_toks-interference_privacy-hf', tag='step48000',
               commit='bd828eeb4ee14e96e4754f481280ede50eab7d27',
               weights_sha256='2bb7b76995e435996845de0e67dd71378da873f113dfe0dce548dc04017284f2'),
}
ROLE_ORDER = ('P', 'S', 'C1', 'C2')
WEIGHTS_FILE = 'model.safetensors'
WEIGHTS_BYTES = 2358994392
# The other files of each repository at its pinned commit: git blob id and size (identical in the four repositories).
MODEL_OTHER_FILES = {
    '.gitattributes': ('a6344aac8c09253b3b630fb776ae94478aa0275b', 1519),
    'config.json': ('ecae8f613165f3ce7229e732ce785b94512200be', 682),
    'generation_config.json': ('ab9c4a24ce597fd3a5481b82cc751f83a2196844', 119),
    'special_tokens_map.json': ('a82714f41c337edb8f8f86fa67eadcb8f9e9c21d', 293),
    'tokenizer.json': ('b991dae66a3b24f70787508de26537e42e84eb9b', 3565678),
    'tokenizer_config.json': ('f290837ec7ab79c6f21dfde7b6a46094f69fb47e', 5402),
}

DATASETS = {
    'popqa': dict(repo='allegrolab/testset_popqa', revision='3ce3e17040cfa0d529fe8e0e5d9a4242d37084c7',
                  file='testset_popqa_nodup.jsonl.gz', bytes=1070177,
                  sha256='604f7132e69886b503aaa2dab8a58a2cc592f264d38b91825bd9d1c4dc6629ec'),
    'mmlu': dict(repo='allegrolab/testset_mmlu', revision='c5b26750efeab779c9f985a269a61eb74f3a48ab',
                 file='testset_mmlu_nodup.jsonl.gz', bytes=1925935,
                 sha256='95ac4bd1e47b35a83e54d3b339099fea165bdcc636330f75452445a3920621cc'),
    'hellaswag': dict(repo='allegrolab/testset_hellaswag', revision='882a91363e8967272f87a8cc8c22275b0a782532',
                      file='testset_hellaswag_nodup.jsonl.gz', bytes=3340336,
                      sha256='cb3642629e0f1246c2cdbdc35c49aff4da60913c35fe601131a48a79d6c7518e'),
    'piqa': dict(repo='allegrolab/testset_piqa', revision='d9e66709b5d5c0ed773eace7f6836738317f21a0',
                 file='testset_piqa_nodup.jsonl.gz', bytes=855467,
                 sha256='a9200e473835d6dedcd84563d77d0aba0b10bf4fc44f1d1f44a5be66ad8585da'),
    'winogrande-infill': dict(repo='allegrolab/testset_winogrande-infill',
                              revision='265f198ebb646d2aafdd5d0da33bf736c3fad14e',
                              file='testset_winogrande-infill_nodup.jsonl.gz', bytes=763250,
                              sha256='f3a1d19fe2e4b7d98246e3a8dbad38293ee015d10256cff87686f74d390f9158'),
    'winogrande-mcq': dict(repo='allegrolab/testset_winogrande-mcq',
                           revision='2facaf7f4bcad29df5e47c8ffa1f2cdfc6771b9d',
                           file='testset_winogrande-mcq_nodup.jsonl.gz', bytes=792950,
                           sha256='dd2cfdc7a9c6f281b963080fdc8ad14144829d733b1a07cb94778d18f1bd939f'),
}

LEVELS = (0, 1, 4, 16, 64, 256)
LEVEL_COUNTS = {0: 4000, 1: 1429, 4: 1429, 16: 714, 64: 286, 256: 143}
ROWS_PER_SET = 8001

# family: the resampling unit set. Items for PopQA, MMLU, HellaSwag and PIQA; minimal pairs (dataset rows) for WinoGrande.
TASKS = {
    'popqa_hubble': dict(dataset='popqa', family='popqa', unit='item', test_format=None, n=8001,
                         metric='exact_match', filter='remove_whitespace',
                         metrics=('exact_match', 'squad_f1', 'squad_recall', 'prefix_match'),
                         table='popqa'),
    'mmlu_hubble': dict(dataset='mmlu', family='mmlu', unit='item', test_format=None, n=8001,
                        metric='acc', filter='none', metrics=('acc',), table='mmlu'),
    'hellaswag_hubble': dict(dataset='hellaswag', family='hellaswag', unit='item', test_format=None, n=8001,
                             metric='acc', filter='none', metrics=('acc', 'acc_norm', 'acc_mutual_info'),
                             table='hellaswag'),
    'piqa_hubble': dict(dataset='piqa', family='piqa', unit='item', test_format=None, n=8001,
                        metric='acc', filter='none', metrics=('acc', 'acc_norm', 'acc_mutual_info'), table='piqa'),
    'winogrande_hubble_infill': dict(dataset='winogrande-infill', family='wg_infill_set', unit='pair',
                                     test_format='infill', n=16002, metric='acc', filter='none',
                                     metrics=('acc', 'acc_norm', 'acc_mutual_info'), table='winogrande_infill'),
    'winogrande_hubble_mcq': dict(dataset='winogrande-mcq', family='wg_mcq_set', unit='pair',
                                  test_format='mcq', n=16002, metric='acc', filter='none',
                                  metrics=('acc', 'acc_mutual_info'), table='winogrande_mcq'),
    'winogrande_hubble_infill_on_mcq': dict(dataset='winogrande-mcq', family='wg_mcq_set', unit='pair',
                                            test_format='infill', n=16002, metric='acc', filter='none',
                                            metrics=('acc', 'acc_norm', 'acc_mutual_info'),
                                            table='winogrande_infill_on_mcq'),
    'winogrande_hubble_mcq_on_infill': dict(dataset='winogrande-infill', family='wg_infill_set', unit='pair',
                                            test_format='mcq', n=16002, metric='acc', filter='none',
                                            metrics=('acc', 'acc_mutual_info'), table='winogrande_mcq_on_infill'),
}
TASK_ORDER = ('popqa_hubble', 'mmlu_hubble', 'hellaswag_hubble', 'piqa_hubble', 'winogrande_hubble_infill',
              'winogrande_hubble_mcq', 'winogrande_hubble_infill_on_mcq', 'winogrande_hubble_mcq_on_infill')
FAMILY_ORDER = ('popqa', 'mmlu', 'hellaswag', 'piqa', 'wg_infill_set', 'wg_mcq_set')
# Key fields of a processed document that the item mapping records and the completion check compares.
KEY_FIELDS = {
    'popqa': ('question_id', 'duplicates'),
    'mmlu': ('meta:source_id', 'duplicates'),
    'hellaswag': ('meta:source_id', 'meta:ind', 'duplicates'),
    'piqa': ('meta:source_id', 'duplicates'),
    'winogrande-infill': ('meta:source_id', 'meta:pair_id', 'duplicates'),
    'winogrande-mcq': ('meta:source_id', 'meta:pair_id', 'duplicates'),
}


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 23), b''):
            h.update(block)
    return h.hexdigest()


def git_blob_sha1(path):
    data = Path(path).read_bytes()
    return hashlib.sha1(b'blob %d\x00' % len(data) + data).hexdigest()


# ------------------------------------------------------------------------------------------------- credentials
# An optional read-only Hugging Face token reaches the child processes only through the environment variable HF_TOKEN.
# No output keeps it: every file is searched for it before it is copied to persistent storage, and every occurrence is
# replaced by the placeholder below.
CREDENTIAL_PLACEHOLDER = b'<removed: Hugging Face token>'


def credential_from_env(environ=None):
    """The token that this process passes on, or '' when it runs anonymously."""
    token = (os.environ if environ is None else environ).get('HF_TOKEN') or ''
    return token if len(token) >= 8 else ''


def remove_credential(path, token):
    """Replace every occurrence of token in one file. Returns True when the file held it."""
    if not token:
        return False
    data = Path(path).read_bytes()
    raw = token.encode('utf-8')
    if raw not in data:
        return False
    Path(path).write_bytes(data.replace(raw, CREDENTIAL_PLACEHOLDER))
    return True


def remove_credential_tree(directory, token):
    """remove_credential for every file below directory. Returns the relative names of the files that held it."""
    if not token:
        return []
    directory = Path(directory)
    return [p.relative_to(directory).as_posix() for p in sorted(directory.rglob('*'))
            if p.is_file() and remove_credential(p, token)]


def write_json_atomic(path, value):
    """Write JSON to a temporary file in the same directory, flush it to disk and rename it into place."""
    path = Path(path)
    fd, tmp = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.tmp', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(json.dumps(value, indent=1, sort_keys=False, ensure_ascii=False) + '\n')
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def model_args(role):
    m = MODELS[role]
    return f"pretrained={m['repo']},revision={m['commit']},dtype=bfloat16"


def sanitize_model_name(name):
    """Same rule as lm_eval.utils.sanitize_model_name at the pinned commit."""
    return re.sub(r"[\"<>:/\|\\?\*\[\]]+", "__", name)


def table_rows():
    """The 12 rows of the public table used by the environment check: ordinary rows and the four WinoGrande _paired rows."""
    rows = [(t, TASKS[t]['table'], 'first') for t in TASK_ORDER]
    rows += [(t, TASKS[t]['table'] + '_paired', 'second') for t in TASK_ORDER if TASKS[t]['unit'] == 'pair']
    return rows
