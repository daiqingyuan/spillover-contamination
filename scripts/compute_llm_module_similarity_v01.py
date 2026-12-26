"""Similarity of the two language versions of every accepted pair (protocol/llm_module_pilot_worlds_design_v01.json, similarity).

Reads the text only: the context and the target of the two chunks of a pair are embedded with the similarity model of the
design (mean pooling over the tokens, at most 128 word pieces, unit length, one text at a time, CPU). Per pair:
  target_coverage = mean of (larger cosine between the English target and the two German segments) and
                    (larger cosine between the German target and the two English segments)      [stratification]
  target_cosine   = cosine between the two targets                                              [also reported]
The result file names the acquisition manifest, the model files (SHA-256) and the environment; the world builder reads it.
The model is loaded from local files (HF_HOME); --fetch downloads it at the pinned revision and does nothing else. The
script needs no access to Wikipedia and can run on any machine that holds the acquisition files.
Usage: HF_HOME=... python3 scripts/compute_llm_module_similarity_v01.py [--fetch] [--acquisition DIR] [--out FILE] [--test]
"""
from pathlib import Path
import argparse, hashlib, json, platform, sys

import numpy as np

import llm_module_text_v01 as T

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / 'protocol/llm_module_pilot_worlds_design_v01.json'
DESIGN_SHA = '955999806f7391346c36198abe3f4ab55b014675f745e620242e3c975308aced'      # frozen worlds design (protocol/llm_module_pilot_worlds_freeze_record_v01.json)
ACQUISITION = ROOT / 'data/llm_module_v01/pilot/acquisition'
OUT = ROOT / 'data/llm_module_v01/pilot/similarity_v01.json'
LANG = ('en', 'de')
INPUT_FILES = ('pairs.json', 'chunks.jsonl')
MODEL_FILES = ('config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json',
               'sentencepiece.bpe.model', 'unigram.json')
MAX_PIECES = 128


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def design():
    raw = DESIGN.read_bytes()
    require(DESIGN_SHA is None or hashlib.sha256(raw).hexdigest() == DESIGN_SHA, 'The worlds design differs from the frozen one')
    return json.loads(raw)


def model_spec(d):
    repo, rest = d['similarity']['model'].split(', revision ')
    return repo, rest.split(' ')[0]


def segments_of(chunk):
    """Context and target of a chunk as they are embedded (the target without its leading space)."""
    context, target = T.segments(chunk['chunk'], chunk['bounds'])
    return [context, target.strip()]


def pair_values(pairs, chunks, embed):
    """One row per pair with the four cosines of the targets, target_coverage and target_cosine."""
    texts = [s for p in pairs for lang in LANG for s in segments_of(chunks[(lang, p[lang]['pageid'])])]
    v = np.asarray(embed(texts), dtype=np.float64)
    require(v.shape[0] == 4 * len(pairs) and np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-4), 'The embeddings are not unit vectors')
    rows = []
    for k, p in enumerate(pairs):
        en_c, en_t, de_c, de_t = v[4 * k:4 * k + 4]
        cos = dict(en_target_de_context=float(en_t @ de_c), en_target_de_target=float(en_t @ de_t), de_target_en_context=float(de_t @ en_c))
        cover_en = max(cos['en_target_de_context'], cos['en_target_de_target'])       # the English target in the German chunk
        cover_de = max(cos['de_target_en_context'], cos['en_target_de_target'])
        rows.append(dict(pair=p['pair'], en=p['en']['pageid'], de=p['de']['pageid'], target_coverage=(cover_en + cover_de) / 2,
                         target_cosine=cos['en_target_de_target'], cosines=cos))
    return rows


def load_inputs(folder):
    folder = Path(folder)
    man = json.loads((folder / 'manifest.json').read_text())
    for name in INPUT_FILES:
        require(file_sha(folder / name) == man['files'][name]['sha256'], f'{name} differs from the acquisition manifest')
    pairs = json.loads((folder / 'pairs.json').read_text())
    chunks = {(c['lang'], c['pageid']): c for c in map(json.loads, (folder / 'chunks.jsonl').read_text().splitlines())}
    for p in pairs:
        for lang in LANG:
            require(T.sha(chunks[(lang, p[lang]['pageid'])]['chunk']) == p[lang]['chunk_sha256'], 'A chunk differs from pairs.json')
    return pairs, chunks, file_sha(folder / 'manifest.json')


def compute(acquisition, embed, model, environment, test=False):
    d = design()
    pairs, chunks, manifest_sha = load_inputs(acquisition)
    require(test or manifest_sha == d['acquisition'].get('manifest_sha256'), 'The acquisition manifest differs from the pin of the worlds design')
    return dict(result_id='llm_module_pilot_similarity_v01', test=bool(test), design_sha256=file_sha(DESIGN), design_frozen=DESIGN_SHA is not None,
                acquisition_manifest_sha256=manifest_sha, model=dict(spec=d['similarity']['model'], max_pieces=MAX_PIECES, **model),
                environment=environment, script_sha256={name: file_sha(Path(__file__).resolve().parent / name)
                                                        for name in ('compute_llm_module_similarity_v01.py', 'llm_module_text_v01.py')},
                pairs=pair_values(pairs, chunks, embed))


# ---- the model, from local files ----------------------------------------------------------------------------------------

def fetch(d):
    from huggingface_hub import snapshot_download
    repo, revision = model_spec(d)
    snapshot_download(repo, revision=revision, allow_patterns=list(MODEL_FILES))


def model_files(d):
    from huggingface_hub import hf_hub_download
    repo, revision = model_spec(d)
    files = {}
    for name in MODEL_FILES:
        try:
            files[name] = file_sha(hf_hub_download(repo, name, revision=revision, local_files_only=True))
        except Exception:
            pass
    require('model.safetensors' in files and 'config.json' in files, 'The similarity model is not in the local files')
    return dict(repo=repo, revision=revision, files_sha256=files)


def embedder(d):
    """Mean pooling over the tokens of one text (no padding), at most MAX_PIECES word pieces, unit length; float32 on CPU."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    repo, revision = model_spec(d)
    tok = AutoTokenizer.from_pretrained(repo, revision=revision, local_files_only=True)
    model = AutoModel.from_pretrained(repo, revision=revision, local_files_only=True).eval()

    def embed(texts):
        out = []
        with torch.no_grad():
            for t in texts:
                enc = tok([t], truncation=True, max_length=MAX_PIECES, return_tensors='pt')
                hidden = model(**enc).last_hidden_state[0]
                out.append(torch.nn.functional.normalize(hidden.mean(dim=0), dim=0).double().numpy())
        return np.stack(out)
    return embed


def environment_of():
    import tokenizers, torch, transformers
    return dict(python=sys.version.split()[0], platform=platform.platform(), machine=platform.machine(), numpy=np.__version__, torch=torch.__version__,
                torch_threads=torch.get_num_threads(), transformers=transformers.__version__, tokenizers=tokenizers.__version__)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--acquisition', default=str(ACQUISITION))
    ap.add_argument('--out', default=str(OUT))
    ap.add_argument('--fetch', action='store_true')
    ap.add_argument('--test', action='store_true', help='accept a design that is not frozen; the result is marked as a test')
    args = ap.parse_args(argv)
    d = design()
    if args.fetch:
        fetch(d)
        print('fetched')
        return
    out = Path(args.out)
    require(DESIGN_SHA is not None or args.test, 'The worlds design is not frozen (a run with --test is not evidence)')
    require(not out.exists(), 'The result file exists')
    result = compute(args.acquisition, embedder(d), model_files(d), environment_of(), test=args.test)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + '\n')
    cover = [r['target_coverage'] for r in result['pairs']]
    print(json.dumps(dict(pairs=len(cover), quantiles=[round(float(np.quantile(cover, q)), 4) for q in (0, 0.25, 0.5, 0.75, 1)])))


if __name__ == '__main__':
    main()
