"""Build a small randomly initialised model for the format check of the evaluation pipeline (design v04, section 10).

The model has the architecture family, vocabulary and tokenizer of the Hubble models (Llama, 50,304 tokens, the
tokenizer files of the pinned perturbed model, checked by git blob id) but 2 layers of width 64, random weights
(torch seed 0) and no training. It is used only to run the harness on the first 8 items of every task through the
runner, to check the output format, the completion check and the GPU path. It says nothing about any Hubble model.

    python -I scripts/hubble_eval_tiny_model_v02.py --tokenizer-dir <dir with the tokenizer files> --out <new dir>
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hubble_eval_common_v02 as C  # noqa: E402

TOKENIZER_FILES = ('tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tokenizer-dir', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    src, out = Path(a.tokenizer_dir), Path(a.out)
    for name in TOKENIZER_FILES:
        if C.git_blob_sha1(src / name) != C.MODEL_OTHER_FILES[name][0]:
            raise SystemExit(f'tokenizer file differs from the pinned model: {name}')
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=50304, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, hidden_act='silu',
                      max_position_embeddings=2048, rms_norm_eps=1e-5, rope_theta=10000.0, attention_bias=False,
                      mlp_bias=True, tie_word_embeddings=False, bos_token_id=50279, eos_token_id=50279)
    model = LlamaForCausalLM(cfg)
    model.save_pretrained(out, safe_serialization=True)
    for name in TOKENIZER_FILES:
        shutil.copyfile(src / name, out / name)
    (out / 'TINY_MODEL_NOTE.json').write_text(json.dumps(dict(
        purpose='format check of the evaluation pipeline only; random weights (torch seed 0), never trained',
        parameters=sum(p.numel() for p in model.parameters()), tokenizer='files of the pinned perturbed model'),
        indent=1) + '\n')
    print('tiny model written to', out)


if __name__ == '__main__':
    main()
