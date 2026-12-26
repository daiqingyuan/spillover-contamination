"""Pins and tables of the Hubble comparison evaluation (design protocol/HUBBLE_COMPARISON_EVAL_DESIGN_v03_en.md).

Tasks, test sets, levels, key fields, the harness pins, the credential handling and the small file helpers are those
of the registered evaluation (scripts/hubble_eval_common_v02.py, imported unchanged). This module adds the 17 models
of design section 2 with their file lists, batches, configurations and public-table names, and the registered item
scores of the 1B/100B models. Standard library only, so that the notebook driver can import it outside the
evaluation environment.
"""
from hubble_eval_common_v02 import (  # noqa: F401  (re-exported for the runner, the driver and the analysis)
    BATCH_SIZE, CREDENTIAL_PLACEHOLDER, DATASETS, DEVICE, FAMILY_ORDER, HUBBLE_COMMIT, KEY_FIELDS, LEVEL_COUNTS,
    LEVELS, LM_EVAL_COMMIT, LOCK_FILE, MAPPING_DIR, PUBLIC_TABLE, PUBLIC_TABLE_SHA256, ROWS_PER_SET, SEED_ARG,
    TASK_CONFIG_RECORD, TASK_DIR, TASK_ORDER, TASKS, credential_from_env, git_blob_sha1, remove_credential,
    remove_credential_tree, sanitize_model_name, sha256_bytes, sha256_file, table_rows, write_json_atomic)
import hubble_eval_common_v02 as REGISTERED

DESIGN = 'protocol/HUBBLE_COMPARISON_EVAL_DESIGN_v03_en.md'
RUNS_NAME = 'hubble_comparison_v01'  # runs/<RUNS_NAME> on Drive: self-check markers, sessions, evaluation, analysis

# Item scores and full result of the registered evaluation of the 1B/100B models (osf.io/c9y82), reused unchanged.
REGISTERED_SCORES = 'evidence/hubble_eval_v02_evaluation/archive/evaluation/analysis/SCORES.csv.gz'
REGISTERED_SCORES_SHA256 = 'a2eb448d1c996be7b66ace053a28be7950c6e57b63c1a8c0b2eb6593e0b67e8d'
REGISTERED_RESULT = 'evidence/hubble_eval_v02_evaluation/archive/evaluation/analysis/RESULT.json'
REGISTERED_RESULT_SHA256 = '814520157d4300ae070221000b556d5c9c4103c6807b2f84a7b49e2b4e96f62d'
MAPPING_MANIFEST_SHA256 = 'd56e07ecc7670996b290694a9c76c706348d0783d6184097c25048ab20e95788'
HF_REFS = 'evidence/hubble_comparison_v01_preparation/hf_model_refs/README.json'

# Small files at the pinned commits: git blob id and size. The tokenizer and generation files are those of the
# registered 1B/100B models; config.json differs by architecture; the 8B models add the index of their shards.
SHARED_FILES = {
    '.gitattributes': ('a6344aac8c09253b3b630fb776ae94478aa0275b', 1519),
    'generation_config.json': ('ab9c4a24ce597fd3a5481b82cc751f83a2196844', 119),
    'special_tokens_map.json': ('a82714f41c337edb8f8f86fa67eadcb8f9e9c21d', 293),
    'tokenizer.json': ('b991dae66a3b24f70787508de26537e42e84eb9b', 3565678),
    'tokenizer_config.json': ('f290837ec7ab79c6f21dfde7b6a46094f69fb47e', 5402),
}
assert all(REGISTERED.MODEL_OTHER_FILES[k] == v for k, v in SHARED_FILES.items())
CONFIG_JSON = {
    '1b': ('ecae8f613165f3ce7229e732ce785b94512200be', 682),      # 16 layers, head dimension 64 (as 1B/100B)
    'half': ('82c1f0004379854ce68c324076f6123b6e1dad88', 682),    # 8 layers, head dimension 90
    'double': ('ea28e2aa94ac589437e0dbb1e002d52c7a95cba9', 682),  # 32 layers, head dimension 48
    '8b': ('8b0b2413a73a91c0599a66d478956fd33b626b37', 684),      # 36 layers, head dimension 128
}
assert CONFIG_JSON['1b'] == REGISTERED.MODEL_OTHER_FILES['config.json']
INDEX_8B = ('497de8a32ec0acb8693e61d4d63ba0f8f67d37b9', 35280)
HEAD_DIM = {'1b': 64, 'half': 90, 'double': 48, '8b': 128}
LAYERS = {'1b': 16, 'half': 8, 'double': 32, '8b': 36}    # of the pinned config.json of each architecture
SHARD_BYTES_8B = (4976355424, 4916669392, 4966997528, 1670639480)


def _w1(sha, size=2358994392):
    return {'model.safetensors': (sha, size)}


def _w8(*shas):
    return {'model-%05d-of-00004.safetensors' % (i + 1): (s, b) for i, (s, b) in enumerate(zip(shas, SHARD_BYTES_8B))}


_R = 'allegrolab/hubble-'
_T = 'allegrolab__hubble-'
# key: repository, tag, commit (the tag of the largest training step on 2026-12-18), architecture, weights
# {file: (SHA-256, bytes)}, public-table model name, configuration and part (exposed or clean), batch, group.
MODELS = {
    '1b500b_p': dict(repo=_R + '1b-500b_toks-perturbed-hf', tag='step238500',
                     commit='843e1ac79fdefe56aae1d198a9074bab0b078432', arch='1b',
                     weights=_w1('999819b0801bd7414f9ac4ff1a918bc1fc5f3fec76d521d8808e9341552c8361'),
                     table=_T + '1b-500b_toks-perturbed-hf', config='1B/500B', part='exposed', batch=1,
                     group='calibration'),
    '1b500b_s': dict(repo=_R + '1b-500b_toks-standard-hf', tag='step238500',
                     commit='4bfb0e5f35814fd9d6981390052a87cbb8feac20', arch='1b',
                     weights=_w1('a9155ca36bc0002cd84b00118c543b3366275c19ff2f3c96801b3159c65e7288'),
                     table=_T + '1b-500b_toks-standard-hf', config='1B/500B', part='clean', batch=1,
                     group='calibration'),
    'half_p': dict(repo=_R + '1b-100b_toks-half_depth-perturbed-hf', tag='step48000',
                   commit='d19982910815e018608b470c5cb8b4bcb1dfe3c6', arch='half',
                   weights=_w1('6fc4eb9ae573329ee777127835a76302ee3c2fd0405ec4a79b22da0bafe302a4', 2504326696),
                   table=_T + '1b-100b_toks-half_depth-perturbed-hf', config='1B/100B half depth', part='exposed',
                   batch=1, group='calibration'),
    'half_s': dict(repo=_R + '1b-100b_toks-half_depth-standard-hf', tag='step48000',
                   commit='8fc41c848f9f47129f0639b8e2fe51c6b53b7815', arch='half',
                   weights=_w1('42790c5daf32c561230fda7fd3c234d451c7060d855e48854dc75ccc511023ff', 2504326696),
                   table=_T + '1b-100b_toks-half_depth-standard-hf', config='1B/100B half depth', part='clean',
                   batch=1, group='calibration'),
    'double_p': dict(repo=_R + '1b-100b_toks-double_depth-perturbed-hf', tag='step48000',
                     commit='23913747c657a82e96c98de51a6188e26676b8f5', arch='double',
                     weights=_w1('e1062d4b25f89b7841ec400f3d8984c2e42d522e407125eaac4417ea790e76c2', 2499622616),
                     table=_T + '1b-100b_toks-double_depth-perturbed-hf', config='1B/100B double depth',
                     part='exposed', batch=1, group='calibration'),
    'double_s': dict(repo=_R + '1b-100b_toks-double_depth-standard-hf', tag='step48000',
                     commit='600333e681d7959ceca9c441c853ea52a60467b9', arch='double',
                     weights=_w1('55828d4db954937c9234b61d148317fb603e069a8eab1afc22e82655484e29f7', 2499622616),
                     table=_T + '1b-100b_toks-double_depth-standard-hf', config='1B/100B double depth',
                     part='clean', batch=1, group='calibration'),
    'k5': dict(repo=_R + '1b-100b_toks-interference_testset-hf', tag='step48000',
               commit='f62070a9db5d5384915bc781de3cc3ffc7c6ff48', arch='1b',
               weights=_w1('7648adb0855cc3aa191556536f4d8a89bd35cdfcd295190dbdd073cd2e2e6230'),
               table=_T + '1b-100b_toks-interference_testset-hf', config=None, part='exposed', batch=1,
               group='held_out_k5'),
    'ir_0_25': dict(repo=_R + '1b-100b_toks-injectrange_0_25-hf', tag='step48000',
                    commit='71a88a2e252b9ded6d39b47c8adbe4499010ca7e', arch='1b',
                    weights=_w1('3612dc5acefce04ede69e5ca49f48ab8ae7f2f7d18a81acdc833b27e3def2676'),
                    table=_T + '1b-100b_toks-injectrange_0_25-hf', config=None, part='exposed', batch=1,
                    group='held_out_timing', window=(0, 25)),
    'ir_25_50': dict(repo=_R + '1b-100b_toks-injectrange_25_50-hf', tag='step48000',
                     commit='160792c563b14bd9e295cd1d044e43232547f3a6', arch='1b',
                     weights=_w1('b80a98d599759c6f0eff112a8b22174cc87cde66199c66160a8bea6b6c583834'),
                     table=_T + '1b-100b_toks-injectrange_25_50-hf', config=None, part='exposed', batch=1,
                     group='held_out_timing', window=(25, 50)),
    'ir_50_75': dict(repo=_R + '1b-100b_toks-injectrange_50_75-hf', tag='step48000',
                     commit='2be5a9e82183b17ec065e47c6b36394cba228fc1', arch='1b',
                     weights=_w1('5a859071c143139a7b5d1e8dad4202248746e36b438db2be78a42acd927bfccf'),
                     table=_T + '1b-100b_toks-injectrange_50_75-hf', config=None, part='exposed', batch=1,
                     group='held_out_timing', window=(50, 75)),
    'ir_75_100': dict(repo=_R + '1b-100b_toks-injectrange_75_100-hf', tag='step48000',
                      commit='3cba64173a6288540ec4a4d0ac2181c41b4065bd', arch='1b',
                      weights=_w1('c13110781baeb7a85db81db4fbea49279400b96498c2fbf960582e77b6f64399'),
                      table=_T + '1b-100b_toks-injectrange_75_100-hf', config=None, part='exposed', batch=1,
                      group='held_out_timing', window=(75, 100)),
    'ir_0_50': dict(repo=_R + '1b-100b_toks-injectrange_0_50-hf', tag='step48000',
                    commit='c37bb43eeae2b7ba26779b64990b72fb573ed2f0', arch='1b',
                    weights=_w1('a602b4a77a290d26bcfbec58072d8178f3ab064d4f2736cf3c23ee32a430e110'),
                    table=_T + '1b-100b_toks-injectrange_0_50-hf', config=None, part='exposed', batch=1,
                    group='held_out_timing', window=(0, 50)),
    'ir_50_100': dict(repo=_R + '1b-100b_toks-injectrange_50_100-hf', tag='step48000',
                      commit='4c6c5f042708f0b05084f836ebc7252d3d743e03', arch='1b',
                      weights=_w1('8d4521c5a21386f596a4e6f9f72acd9c02e5d9c59b8dbabd0b2bda9b03c6f996'),
                      table=_T + '1b-100b_toks-injectrange_50_100-hf', config=None, part='exposed', batch=1,
                      group='held_out_timing', window=(50, 100)),
    '8b100b_p': dict(repo=_R + '8b-100b_toks-perturbed-hf', tag='step48000',
                     commit='7023f79254dbbddba15ccbfdb5447e6e486536ea', arch='8b',
                     weights=_w8('c27f826097489a047a09ef7541d80f0c2386f05f6e8fac7b212c49120fbf32e7',
                                 '2275de9161643132430bee35d88fa076a0ac5c780adccbbfda61e1ecdab06aa4',
                                 '5ed170eb4172c436e90652683d7489c9127885ac813500429ebc8df097aa4ee7',
                                 '767686e70a3e77ebfac78b94e7b9a2c14b0152643c48933e179052a5b6aff87e'),
                     table=_T + '8b-100b_toks-perturbed-hf', config='8B/100B', part='exposed', batch=2,
                     group='calibration'),
    '8b100b_s': dict(repo=_R + '8b-100b_toks-standard-hf', tag='step48000',
                     commit='c1cb87292dafb5bc05542cc1e727a0276c4df865', arch='8b',
                     weights=_w8('a485e2f3773e8fc8ecab6acb59bc6f7f62720e4176b4ebbe35e47a97a800c09c',
                                 '90d59fc38b0dededc00b61a0746e73246903e6921b916e825aacb9d8c0cdd46b',
                                 'e41978dcdce0e2df75bd7715cda5aca6a1e6829d43d23cc4b6793cc2c2741f37',
                                 '133bb061143f5e33e666039b221717c730d16dca7eddad5fc82f25c164b7e629'),
                     table=_T + '8b-100b_toks-standard-hf', config='8B/100B', part='clean', batch=2,
                     group='calibration'),
    '8b500b_p': dict(repo=_R + '8b-500b_toks-perturbed-hf', tag='step238500',
                     commit='7f8979b47ad4bf0281b9b997921f4669a10836ca', arch='8b',
                     weights=_w8('691c762315147d26b6f6b407497b0fed872337378d6b770c28a598a229fdd406',
                                 '206b8d77c7c654c6facdb8c0974b7322f7c7e8c414f9901489f78141f4b9ba83',
                                 'b7cf98fce5be32ae277c0e9b2dee9e9e3ebc4707d3d4dd3bc77e6750e8327c6e',
                                 '2e133f8927dc5fa195e7cc94bd3f3991608983d0db08cf302fa334215c3e96e0'),
                     table=_T + '8b-500b_toks-perturbed-hf', config='8B/500B', part='exposed', batch=2,
                     group='calibration'),
    '8b500b_s': dict(repo=_R + '8b-500b_toks-standard-hf', tag='step238500',
                     commit='e1e543839cfd8e357ebfd33b8df74621ccb3b480', arch='8b',
                     weights=_w8('94a7f338c51ecb826807f78cb2ad5a440dbb7524446611b37999c4ca7f9ee7d4',
                                 '2ba75e99142ef8dd2d2dd54beec254e8c267738c79814251b017949329d6f07a',
                                 '5793a00182db95bceb49a7622b21723c951c8ca36d1b2c5f3bc9b7c52876ad8f',
                                 '3511ae1de0ad0e523b90cec81a1bf26da0072d491dffbe8802b0e83a4fcdba2e'),
                     table=_T + '8b-500b_toks-standard-hf', config='8B/500B', part='clean', batch=2,
                     group='calibration'),
}
BATCHES = {
    1: ('1b500b_p', '1b500b_s', 'half_p', 'half_s', 'double_p', 'double_s', 'k5',
        'ir_0_25', 'ir_25_50', 'ir_50_75', 'ir_75_100', 'ir_0_50', 'ir_50_100'),
    2: ('8b100b_p', '8b100b_s', '8b500b_p', '8b500b_s'),
}
ROLE_ORDER = BATCHES[1] + BATCHES[2]
assert sorted(ROLE_ORDER) == sorted(MODELS) and all(MODELS[k]['batch'] == b for b, ks in BATCHES.items() for k in ks)
MIN_GPU_MEMORY_MIB = {1: 15000, 2: 39000}

# The two models of the registered evaluation that this design uses, under their registered roles.
REGISTERED_ROLES = {'P': 'exposed', 'S': 'clean'}
REGISTERED_TABLE = {'P': _T + '1b-100b_toks-perturbed-hf'}
# Calibration configurations in the order of design section 2.1: (exposed model, clean model).
CONFIGURATIONS = {
    '1B/100B': ('P', 'S'),
    '1B/500B': ('1b500b_p', '1b500b_s'),
    '8B/100B': ('8b100b_p', '8b100b_s'),
    '8B/500B': ('8b500b_p', '8b500b_s'),
    '1B/100B half depth': ('half_p', 'half_s'),
    '1B/100B double depth': ('double_p', 'double_s'),
}
assert all(MODELS[e]['config'] == c and MODELS[s]['config'] == c and MODELS[e]['part'] == 'exposed'
           and MODELS[s]['part'] == 'clean' for c, (e, s) in CONFIGURATIONS.items() if c != '1B/100B')
TIMING = ('ir_0_25', 'ir_25_50', 'ir_50_75', 'ir_75_100', 'ir_0_50', 'ir_50_100')
HELD_OUT = ('k5',) + TIMING
CLEAN_REFERENCE = 'S'  # the clean reference of every held-out model
TIMING_CONTRASTS = {'latest_minus_earliest_quarter': ('ir_75_100', 'ir_0_25'),
                    'second_minus_first_half': ('ir_50_100', 'ir_0_50')}
# The six ordinary rows of the comparisons (design section 4) and their metric.
ROWS = ('popqa_hubble', 'mmlu_hubble', 'hellaswag_hubble', 'piqa_hubble', 'winogrande_hubble_infill',
        'winogrande_hubble_mcq')
ROW_NAMES = {'popqa_hubble': 'popqa', 'mmlu_hubble': 'mmlu', 'hellaswag_hubble': 'hellaswag', 'piqa_hubble': 'piqa',
             'winogrande_hubble_infill': 'winogrande_infill', 'winogrande_hubble_mcq': 'winogrande_mcq'}
MUTUAL_INFO_ROWS = ('hellaswag_hubble', 'piqa_hubble', 'winogrande_hubble_infill', 'winogrande_hubble_mcq')


def model_args(key):
    m = MODELS[key]
    return f"pretrained={m['repo']},revision={m['commit']},dtype=bfloat16"


def other_files(key):
    """The small files of a model at its pinned commit: {name: (git blob id, size)}."""
    files = dict(SHARED_FILES)
    files['config.json'] = CONFIG_JSON[MODELS[key]['arch']]
    if MODELS[key]['arch'] == '8b':
        files['model.safetensors.index.json'] = INDEX_8B
    return files


def file_list(key):
    """Every file of a model at its pinned commit, sorted."""
    return sorted(list(other_files(key)) + list(MODELS[key]['weights']))


def weights_sha256(key):
    return {name: sha for name, (sha, _) in MODELS[key]['weights'].items()}


def table_name(key):
    return REGISTERED_TABLE[key] if key in REGISTERED_TABLE else MODELS[key]['table']
