# Training on the RX 6950 XT

Scripts to fine-tune the 8 GB edition (Qwen3.5-9B, exported as Q4_K_M) on one AMD Radeon
RX 6950 XT (16 GB, RDNA2, `gfx1030`) with QLoRA, then export GGUF files for LM Studio.

| File | What it does |
|---|---|
| `setup_rocm.sh` | Installs ROCm PyTorch, bitsandbytes (4-bit), transformers/PEFT and llama.cpp; writes `env.sh` |
| `check_gpu.py` | Checks the GPU stack: torch sees the card, bf16, bitsandbytes 4-bit forward/backward |
| `gen_tasks.py` | Generates training tasks from 12 parameterised families, each with a reference solution and emulator checks |
| `distill.py` | A local teacher model solves the generated tasks; the harness keeps only answers that pass |
| `build_dataset.py` | Builds `train.jsonl` / `val.jsonl`, drops anything close to an eval task, writes `report.md` |
| `train_qlora.py` | QLoRA training (4-bit base, LoRA r=16), resumable checkpoints |
| `export_gguf.py` | Merges the adapter, converts to GGUF, quantizes to Q4_K_M (8 GB edition) and Q5_K_M (12 GB edition) |
| `make_tiny_model.py` | A tiny random Qwen3.5-shaped model for smoke tests |
| `guard.py` | Keeps `tasks/` and `heldout/` out of training data |

Everything this writes (venv, tools, data, checkpoints, GGUFs) goes under `training/` in
git-ignored folders.

## Eval tasks never become training data

`tasks/` (public dev set) and `heldout/` (private) are only for scoring. The scripts enforce it:

- `distill.py` and `build_dataset.py` refuse to read either folder as input.
- `build_dataset.py` drops any example whose task id is an eval id, whose prompt shares too many
  5-word runs with an eval prompt (Jaccard ≥ 0.3, shared boilerplate removed), or whose code is
  too close to an eval solution (8-word runs, Jaccard ≥ 0.5). `report.md` lists every drop.
- The generator families teach the same hardware skills as the dev tasks (sprites, palettes,
  input...), so after training the **dev score will be optimistic**. The held-out set is the real gate.

## 0. Requirements

- Linux (Ubuntu 22.04 or 24.04 is the easy path) with the `amdgpu` driver and ROCm installed:
  https://rocm.docs.amd.com → Install. Add the user to the `render` and `video` groups.
- Python 3.10 to 3.13, `git`, `cmake`, `build-essential`.
- About 60 GB free disk, 32 GB RAM (or 16 GB plus 16 GB swap) for the merge step.
- `HSA_OVERRIDE_GFX_VERSION` is **not** needed: the 6950 XT is `gfx1030` natively.

## 1. Set up and check the card

```bash
git clone https://github.com/xenocide21/PixelForge-Studio-AI && cd PixelForge-Studio-AI/PixelForge-GBC
./setup.sh                    # GBDK, RGBDS, PyBoy (the harness)
./training/setup_rocm.sh      # GPU stack; ends with check_gpu.py
source training/env.sh        # in every new shell
```

bitsandbytes is the risky part on RDNA2: its PyPI wheels only include `gfx1030` kernels for
ROCm 7.14. The script tries the wheel, runs a 4-bit test, and builds from source for `gfx1030`
if the test fails (`BNB_FROM_SOURCE=1` forces the source build).

## 2. Smoke test (10 minutes, no big downloads)

```bash
python -m training.gen_tasks --out training/work/smoke-tasks --per-family 3
python -m harness.evaluate training/work/smoke-tasks          # all references must PASS
python -m training.build_dataset --gold training/work/smoke-tasks --out training/work/smoke-data
python -m training.make_tiny_model --out training/work/tiny --data training/work/smoke-data
python -m training.train_qlora --model training/work/tiny --data training/work/smoke-data \
    --out training/work/runs/smoke --max-steps 20 --grad-accum 2
```

This exercises ROCm, 4-bit loading, LoRA, the Qwen3.5 DeltaNet layers and checkpointing on the GPU.

## 3. Generate tasks

```bash
python -m training.gen_tasks --out training/work/generated --per-family 400 --seed 1
python -m harness.evaluate training/work/generated | tail -1   # expect N/N passed
```

Families: background colour, scrolling, sprite placement, D-pad movement, button counting,
window position, frame timers (loop and V-blank ISR), APU channels 2 and 4, background tiles
with CGB attributes, tile uploads to VRAM banks 0/1, and two RGBDS assembly families. Twelve
families are a narrow start. Adding families in `gen_tasks.py` is the main way to widen what the
model learns.

## 4. Distill from a local teacher

The card can either serve the teacher or train, not both, so distill first. Serve the teacher
with LM Studio or llama.cpp (`LLAMA_HIP=1 ./training/setup_rocm.sh` builds `llama-server` for
the card). A 27B-class teacher needs a ~4-bit or smaller quant to fit 16 GB.

```bash
# Check the teacher is actually better than the student first (baseline: 9B = 3/14):
python -m bakeoff.run_bakeoff --model <teacher> --stage1 --reasoning-effort none --context-length 16384
python -m training.distill --teacher <teacher> --tasks training/work/generated --samples 2
```

It resumes after a crash (finished rows are skipped). Half the prompts include the retrieved
header reference and a quarter include the starter template, like the Stage 1 aids at inference.
Each passing task gives a "solve" example; a task fixed on a retry also gives a "repair" example.

## 5. Build the dataset

```bash
python -m training.build_dataset --distill training/work/distill/*.jsonl \
    --gold training/work/generated --gold-max 100 --out training/work/dataset
cat training/work/dataset/report.md
```

`--gold` adds the generator's own reference solutions. They are correct but templated, so cap
them per family with `--gold-max`. If the teacher turns out weak, a gold-only dataset still works
as a first run.

## 6. Train

```bash
python -m training.train_qlora --model Qwen/Qwen3.5-9B --data training/work/dataset \
    --out training/work/runs/r1
# after a crash or reboot, the same command with --resume
```

Defaults: 4-bit NF4 base, LoRA r=16/alpha=32 on q/k/v/o, the DeltaNet `in_proj_qkv`/`in_proj_z`/`out_proj`
and the MLP, 4096 tokens, batch 1 × 16 accumulation, 2 epochs, LR 1e-4 cosine, gradient
checkpointing, thinking off in the chat template. The model is loaded text-only
(`Qwen3_5ForCausalLM`); the vision tower is not trained. If you run out of memory, lower `--max-len`
to 3072. If bf16 is slow on this card, try `--dtype fp16`. Optional: `pip install flash-linear-attention`
for faster DeltaNet kernels, if it works on ROCm (`check_gpu.py` reports it).

Training time is not measured yet. The smoke test prints seconds per step, and the real run
prints its step count up front.

## 7. Export GGUF

```bash
python -m training.export_gguf --adapter training/work/runs/r1/adapter --name pixelforge-gbc-9b
```

This merges in bf16 on the CPU (about 20 GB of RAM+swap), converts with llama.cpp
(`--no-mtp`: the multi-token-prediction head isn't part of the text-only fine-tune), and writes
`pixelforge-gbc-9b-Q4_K_M.gguf` (8 GB edition) and `-Q5_K_M.gguf` (12 GB edition) in
`training/work/export/`.

## 8. Score it

Copy the Q4_K_M file to the laptop, `lms import` it, load it at 16K context and run the same
bake-off as the baseline (`--stage1 --reasoning-effort none`, and without aids). Compare with
`docs/stage0-baseline-2026-12-11.md` and `docs/stage1-aids-2026-12-11.md`, then run `--tasks heldout`.

## What has been tested

Everything was dry-run on a CPU: generating 291 tasks (all references pass the harness, and
broken solutions fail), distillation against a fake teacher, dataset building with the eval
filter, training and resuming a tiny Qwen3.5-shaped model, merging, GGUF conversion,
Q4_K_M quantization, and loading the GGUF in llama.cpp. **Not tested: an actual RX 6950 XT.**
The ROCm, bitsandbytes and memory steps are written from AMD's, PyTorch's and bitsandbytes'
documentation, which is why `check_gpu.py` and the smoke test come first.
