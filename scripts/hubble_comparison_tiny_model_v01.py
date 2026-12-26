"""Build a small randomly initialised model for the format check of the comparison evaluation (design
protocol/HUBBLE_COMPARISON_EVAL_DESIGN_v03_en.md, section 14).

The model of the format check of the registered evaluation (scripts/hubble_eval_tiny_model_v02.py, design
osf.io/c9y82, section 10), with one change: the attention head dimension is that of one architecture of the
comparison (64, 90, 48 or 128), so that the format check runs the attention path of each architecture on the GPU.
Llama, 50,304 tokens, the tokenizer files of the pinned models (checked by git blob id), 2 layers of width 64,
4 attention heads and 2 key-value heads, random weights (torch seed 0) and no training. It is used only to run the
harness on the first 8 items of every task through the runner. It says nothing about any Hubble model.

    python -I scripts/hubble_comparison_tiny_model_v01.py --tokenizer-dir <dir with the tokenizer files> \
        --head-dim <64, 90, 48 or 128> --out <new dir>
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hubble_comparison_common_v01 as C  # noqa: E402

TOKENIZER_FILES = ('tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tokenizer-dir', required=True)
    ap.add_argument('--head-dim', type=int, required=True, choices=sorted(set(C.HEAD_DIM.values())))
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    src, out = Path(a.tokenizer_dir), Path(a.out)
    for name in TOKENIZER_FILES:
        if C.git_blob_sha1(src / name) != C.SHARED_FILES[name][0]:
            raise SystemExit(f'tokenizer file differs from the pinned models: {name}')
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=50304, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=a.head_dim, hidden_act='silu',
                      max_position_embeddings=2048, rms_norm_eps=1e-5, rope_theta=10000.0, attention_bias=False,
                      mlp_bias=True, tie_word_embeddings=False, bos_token_id=50279, eos_token_id=50279)
    model = LlamaForCausalLM(cfg)
    got = model.model.layers[0].self_attn.q_proj.out_features // cfg.num_attention_heads
    if got != a.head_dim:
        raise SystemExit(f'head dimension of the built model is {got}, not {a.head_dim}')
    model.save_pretrained(out, safe_serialization=True)
    for name in TOKENIZER_FILES:
        shutil.copyfile(src / name, out / name)
    (out / 'TINY_MODEL_NOTE.json').write_text(json.dumps(dict(
        purpose='format check of the evaluation pipeline only; random weights (torch seed 0), never trained',
        head_dim=a.head_dim, parameters=sum(p.numel() for p in model.parameters()),
        tokenizer='files of the pinned models'), indent=1) + '\n')
    print('tiny model written to', out)


if __name__ == '__main__':
    main()
