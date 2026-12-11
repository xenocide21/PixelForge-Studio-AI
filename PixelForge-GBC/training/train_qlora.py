"""QLoRA fine-tune of Qwen3.5-9B on the Pixelforge dataset (built for one RX 6950 XT, 16 GB, ROCm).

    source training/env.sh                     # written by setup_rocm.sh
    python -m training.train_qlora --data training/work/dataset --out training/work/runs/r1

Defaults: 4-bit NF4 base (bitsandbytes), LoRA r=16 on every attention / DeltaNet / MLP projection,
sequence length 4096, effective batch 16, 2 epochs, cosine LR 1e-4, gradient checkpointing.
Only the final assistant turn of each example is trained on. Thinking is off in the chat template,
matching how the 8 GB edition is run (reasoning_effort "none") and keeping answers short.

Checkpoints go to <out>/checkpoint-*; --resume picks up the latest one after a crash or reboot.
The adapter ends up in <out>/adapter; export_gguf.py merges it and builds the GGUF files.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj",            # full-attention layers
                "in_proj_qkv", "in_proj_z", "out_proj",             # Gated DeltaNet (linear-attention) layers
                "gate_proj", "up_proj", "down_proj"]                # MLP


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def render(tok, messages, **kw) -> str:
    try:
        return tok.apply_chat_template(messages, tokenize=False, enable_thinking=False, **kw)
    except TypeError:  # templates without the thinking switch
        return tok.apply_chat_template(messages, tokenize=False, **kw)


def encode(tok, messages: list[dict], max_len: int) -> dict | None:
    """Tokens for the whole chat, labels only on the final assistant turn (plus its end token)."""
    prompt = render(tok, messages[:-1], add_generation_prompt=True)
    full = render(tok, messages)
    if not full.startswith(prompt):
        # Some templates rewrite earlier turns (e.g. drop old reasoning); find the last answer instead.
        cut = full.rfind(messages[-1]["content"])
        if cut < 0:
            return None
        prompt = full[:cut]
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"]
    if len(f_ids) > max_len or f_ids[:len(p_ids)] != p_ids:
        return None
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    return {"input_ids": f_ids, "labels": labels}


class Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), self.pad_id, dtype=torch.long)
        labels = torch.full((len(batch), n), -100, dtype=torch.long)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            k = len(b["input_ids"])
            ids[i, :k] = torch.tensor(b["input_ids"])
            labels[i, :k] = torch.tensor(b["labels"])
            mask[i, :k] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": mask}


def pick_dtype(name: str) -> torch.dtype:
    if name == "auto":
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16 if torch.cuda.is_available() else torch.float32
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[name]


def load_model(args, dtype):
    from transformers import AutoConfig, AutoModelForCausalLM, BitsAndBytesConfig

    kw = {"dtype": dtype, "low_cpu_mem_usage": True}
    if args.quant != "none":
        if not torch.cuda.is_available():
            raise SystemExit("--quant 4bit/8bit needs the GPU (bitsandbytes); use --quant none for CPU tests")
        kw["quantization_config"] = (
            BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=dtype)
            if args.quant == "4bit" else BitsAndBytesConfig(load_in_8bit=True))
    if torch.cuda.is_available():
        kw["device_map"] = {"": 0}
    cfg = AutoConfig.from_pretrained(args.model)
    if cfg.model_type in ("qwen3_5", "qwen3_5_text"):
        # Text-only head: the Qwen3.5 checkpoints are multimodal; we fine-tune the language model only.
        from transformers import Qwen3_5ForCausalLM
        return Qwen3_5ForCausalLM.from_pretrained(args.model, **kw)
    return AutoModelForCausalLM.from_pretrained(args.model, **kw)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B", help="HF id or local folder of the base model")
    ap.add_argument("--data", type=Path, default=Path(__file__).parent / "work" / "dataset")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--quant", choices=["4bit", "8bit", "none"], default="4bit")
    ap.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto",
                    help="compute dtype; auto = bf16 if the GPU reports support, else fp16")
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=-1, help="stop after N optimizer steps (smoke tests)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--targets", nargs="*", default=LORA_TARGETS)
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--eval-steps", type=int, default=100)
    ap.add_argument("--save-steps", type=int, default=100)
    ap.add_argument("--resume", action="store_true", help="continue from the latest checkpoint in --out")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoTokenizer, Trainer, TrainingArguments

    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        print(f"GPU: {name}, {total:.1f} GiB, torch {torch.__version__}, HIP {getattr(torch.version, 'hip', None)}")
    else:
        print("No GPU visible to torch: running on CPU (only sensible for tiny smoke-test models)")
    dtype = pick_dtype(args.dtype)

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    def prep(name):
        rows = load_jsonl(args.data / f"{name}.jsonl")
        enc = [encode(tok, r["messages"], args.max_len) for r in rows]
        kept = [e for e in enc if e]
        if len(kept) < len(rows):
            print(f"{name}: dropped {len(rows) - len(kept)} of {len(rows)} examples (longer than {args.max_len} tokens "
                  "or template mismatch)")
        return kept

    train, val = prep("train"), prep("val")
    if not train:
        raise SystemExit("no training examples left")
    lens = sorted(len(e["input_ids"]) for e in train)
    print(f"train {len(train)} examples, val {len(val)}; tokens per example median {lens[len(lens) // 2]}, "
          f"max {lens[-1]}; trained tokens {sum(sum(l != -100 for l in e['labels']) for e in train)}")

    model = load_model(args, dtype)
    model.config.use_cache = False
    if args.quant != "none":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=not args.no_grad_ckpt)
    elif not args.no_grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    present = {n.rsplit(".", 1)[-1] for n, _ in model.named_modules()}
    targets = [t for t in args.targets if t in present]
    missing = sorted(set(args.targets) - present)
    if missing:
        print(f"note: LoRA targets not in this model, skipped: {missing}")
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
                                             target_modules=targets, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    steps_per_epoch = math.ceil(len(train) / (args.batch * args.grad_accum))
    print(f"{steps_per_epoch} optimizer steps per epoch")
    targs = TrainingArguments(
        output_dir=str(args.out), num_train_epochs=args.epochs, max_steps=args.max_steps,
        per_device_train_batch_size=args.batch, per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr, lr_scheduler_type="cosine",
        warmup_steps=max(1, int(0.03 * steps_per_epoch * args.epochs)), weight_decay=0.0, max_grad_norm=1.0,
        bf16=dtype == torch.bfloat16 and torch.cuda.is_available(),
        fp16=dtype == torch.float16 and torch.cuda.is_available(),
        logging_steps=5, eval_strategy="steps" if val else "no", eval_steps=args.eval_steps,
        save_strategy="steps", save_steps=args.save_steps, save_total_limit=3,
        gradient_checkpointing=False,  # already set up above
        optim="paged_adamw_8bit" if args.quant != "none" else "adamw_torch",
        report_to="none", seed=args.seed, remove_unused_columns=False, dataloader_num_workers=0,
        use_cpu=not torch.cuda.is_available(),
    )
    trainer = Trainer(model=model, args=targs, train_dataset=train, eval_dataset=val or None,
                      data_collator=Collator(tok.pad_token_id))
    resume = args.resume and any(args.out.glob("checkpoint-*"))
    t0 = time.time()
    trainer.train(resume_from_checkpoint=True if resume else None)
    hours = (time.time() - t0) / 3600

    adapter = args.out / "adapter"
    model.save_pretrained(adapter)
    tok.save_pretrained(adapter)
    metrics = trainer.evaluate() if val else {}
    meta = {"base_model": args.model, "quant": args.quant, "dtype": str(dtype), "hours": round(hours, 2),
            "train_examples": len(train), "val_examples": len(val), "lora_targets": targets,
            "args": {k: str(v) for k, v in vars(args).items()}, "final_eval": metrics,
            "peak_gpu_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None}
    (args.out / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"adapter -> {adapter}  ({hours:.2f} h)")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    raise SystemExit(main())
