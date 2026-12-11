"""Merge the LoRA adapter into the base model and build GGUF files for LM Studio.

    python -m training.export_gguf --adapter training/work/runs/r1/adapter \\
        --name pixelforge-gbc-9b --quants Q4_K_M Q5_K_M

Steps:
  1. merge   load the base model in bf16 on the CPU, apply the adapter, save a merged HF folder
             (needs about 20 GB of free RAM+swap for the 9B; the GPU is not used)
  2. convert llama.cpp convert_hf_to_gguf.py -> <name>-BF16.gguf
  3. quantize llama-quantize -> <name>-Q4_K_M.gguf (8 GB edition), <name>-Q5_K_M.gguf (12 GB edition)

Then copy the GGUFs to the laptop and run `lms import <file>` (or drop them in LM Studio's models
folder) and re-run the bake-off against the new model.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(cmd: list[str]) -> None:
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def merge(adapter: Path, base: str | None, out: Path) -> None:
    import torch
    from peft import PeftConfig, PeftModel
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    base = base or PeftConfig.from_pretrained(adapter).base_model_name_or_path
    print(f"merging {adapter} into {base} (bf16, CPU)")
    cfg = AutoConfig.from_pretrained(base)
    if cfg.model_type in ("qwen3_5", "qwen3_5_text"):
        from transformers import Qwen3_5ForCausalLM as cls
    else:
        cls = AutoModelForCausalLM
    model = cls.from_pretrained(base, dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map={"": "cpu"})
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.save_pretrained(out, safe_serialization=True, max_shard_size="4GB")
    tok = AutoTokenizer.from_pretrained(base)  # the base tokenizer and chat template, unchanged
    tok.save_pretrained(out)
    (out / "pixelforge.json").write_text(json.dumps({"base_model": base, "adapter": str(adapter)}, indent=2))


def find_quantize(llama: Path) -> Path:
    for cand in (llama / "build" / "bin" / "llama-quantize", llama / "build" / "bin" / "llama-quantize.exe",
                 llama / "llama-quantize"):
        if cand.exists():
            return cand
    found = shutil.which("llama-quantize")
    if found:
        return Path(found)
    raise SystemExit(f"llama-quantize not found under {llama}/build/bin; run setup_rocm.sh (it builds llama.cpp)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--base", help="base model (default: the one recorded in the adapter)")
    ap.add_argument("--name", default="pixelforge-gbc-9b")
    ap.add_argument("--out", type=Path, default=HERE / "work" / "export")
    ap.add_argument("--llama-cpp", type=Path, default=Path(os.environ.get("LLAMA_CPP", HERE / ".tools" / "llama.cpp")))
    ap.add_argument("--quants", nargs="*", default=["Q4_K_M", "Q5_K_M"])
    ap.add_argument("--outtype", default="bf16", help="intermediate GGUF type passed to convert_hf_to_gguf.py")
    ap.add_argument("--skip-merge", action="store_true", help="reuse an existing merged folder")
    ap.add_argument("--keep-merged", action="store_true", help="keep the merged HF folder (about 18 GB)")
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    merged = args.out / f"{args.name}-merged"
    if not args.skip_merge:
        merge(args.adapter, args.base, merged)

    full = args.out / f"{args.name}-{args.outtype.upper()}.gguf"
    # --no-mtp: the text-only fine-tune does not load or train Qwen3.5's multi-token-prediction head,
    # so the merged folder has none; LM Studio does not need it.
    run([sys.executable, args.llama_cpp / "convert_hf_to_gguf.py", merged, "--outtype", args.outtype,
         "--no-mtp", "--outfile", full])
    quantize = find_quantize(args.llama_cpp)
    made = [full]
    for q in args.quants:
        target = args.out / f"{args.name}-{q}.gguf"
        run([quantize, full, target, q])
        made.append(target)
    if not args.keep_merged:
        shutil.rmtree(merged)
    print("\nBuilt:")
    for p in made:
        print(f"  {p}  ({p.stat().st_size / 2**30:.2f} GiB)")
    print("\nCopy the quantized files to the laptop, then:  lms import <file>.gguf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
