"""Build a tiny, randomly initialised Qwen3.5-architecture model for smoke tests.

    python -m training.make_tiny_model --out training/work/tiny --data training/work/dataset

It has the same layer types as Qwen3.5-9B (Gated DeltaNet + full attention, gated q_proj) but only
a few million parameters, and a small BPE tokenizer trained on the dataset with a ChatML template.
Use it to test the GPU stack (ROCm, bitsandbytes 4-bit, LoRA, checkpoints) in minutes before
downloading the real 9B:

    python -m training.train_qlora --model training/work/tiny --out training/work/runs/smoke --max-steps 20
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

CHAT_TEMPLATE = (
    "{%- for m in messages -%}"
    "{{- '<|im_start|>' + m['role'] + '\\n' + m['content'] + '<|im_end|>\\n' -}}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}"
    "{{- '<|im_start|>assistant\\n' -}}"
    "{%- if enable_thinking is defined and enable_thinking is false -%}{{- '<think>\\n\\n</think>\\n\\n' -}}{%- endif -%}"
    "{%- endif -%}"
)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data", type=Path, help="dataset folder (train.jsonl) to train the tokenizer on")
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    args = ap.parse_args(argv)

    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen3_5ForCausalLM, Qwen3_5TextConfig

    texts = ["int main(void) { return 0; }", "ld a, [hl+]"]
    if args.data and (args.data / "train.jsonl").exists():
        for line in (args.data / "train.jsonl").read_text(encoding="utf-8").splitlines():
            texts += [m["content"] for m in json.loads(line)["messages"]]
    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
    bpe = Tokenizer(models.BPE())
    bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    bpe.decoder = decoders.ByteLevel()
    bpe.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=args.vocab, special_tokens=specials,
                                                       initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=bpe, eos_token="<|im_end|>", pad_token="<|endoftext|>",
                                  bos_token=None, unk_token=None)
    tok.chat_template = CHAT_TEMPLATE

    n = args.layers
    cfg = Qwen3_5TextConfig(
        vocab_size=len(tok), hidden_size=args.hidden, intermediate_size=args.hidden * 3, num_hidden_layers=n,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32, linear_key_head_dim=32, linear_value_head_dim=32,
        linear_num_key_heads=2, linear_num_value_heads=4, max_position_embeddings=8192,
        layer_types=["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(n)],
        eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, tie_word_embeddings=False)
    model = Qwen3_5ForCausalLM(cfg)
    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"tiny model ({sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params, vocab {len(tok)}) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
