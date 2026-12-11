# PixelForge GBC

A local, specialized AI for Game Boy Color homebrew development. The architecture is in
[PixelForge GBC: System Architecture v0.1](https://claude.ai/artifact/AxpYVFzUYuBiNNu5xDnRJQ).

This folder holds the evaluation harness and model bake-off (Stage 0), the Stage 1 aids, and
the training scripts for the fine-tune (`training/`, see [training/README.md](training/README.md)).

## Layout

| Path | What it is |
| --- | --- |
| `harness/toolchain.py` | Builds C with GBDK-2020 (`lcc`) or assembly with RGBDS (`rgbasm`, `rgblink`, `rgbfix`) |
| `harness/emu.py` | Runs the ROM headless in PyBoy in CGB mode, plays scripted input, evaluates checks |
| `harness/evaluate.py` | Build, run and check one solution; validates every reference solution |
| `tasks/<id>/task.toml` | A task: prompt, language, files to write, steps and checks |
| `tasks/<id>/reference/` | A known-good solution that must pass every check |
| `bakeoff/run_bakeoff.py` | Asks models in LM Studio to solve every task, with a repair loop |
| `bakeoff/reference_card.md` | Compact GBC and GBDK notes used as a stand-in for retrieval |
| `training/` | Task generator, verified distillation, QLoRA training on the RX 6950 XT (ROCm), GGUF export |

## Setup

Windows (PowerShell, from this folder):

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

Linux: `./setup.sh`. Both download GBDK-2020 and RGBDS into a folder without spaces
(GBDK's `lcc` breaks on spaces), create `.venv`, install PyBoy and validate all reference
solutions. Expect `14/14 tasks passed`.

## Run the bake-off

1. In LM Studio, download the candidates (see below), open the Developer tab and start the
   server (default `http://localhost:1234`). Turn on just-in-time model loading so each model
   loads when it is first requested.
2. Find each model's identifier with `lms ls` or in the server tab.
3. Load each model at 16K context (`lms load <id> --gpu max --context-length 16384`) and run it
   without and with the reference card:

```powershell
.\.venv\Scripts\python -m bakeoff.run_bakeoff --model <id> --context-length 16384 --resume
.\.venv\Scripts\python -m bakeoff.run_bakeoff --model <id> --context-length 16384 --resume --context bakeoff\reference_card.md
```

Add `--reasoning-effort none` to turn Qwen3.5's thinking off. `--resume` skips tasks already
recorded, so an interrupted run (or a forced Windows restart) can be restarted safely.
Each failed attempt is tagged `format`, `build`, `checks`, `truncated` or `harness`.

### Stage 1 aids

These flags test how much the model improves without training:

| Flag | What it does |
| --- | --- |
| `--template` | Gives the model `templates/c/main.c` or `templates/asm/main.asm`, starters that already build |
| `--retrieve K` | Adds K relevant declarations pulled from the installed GBDK headers or `hardware.inc` (`harness/knowledge.py`) |
| `--hints` | After a failed build, adds hints with real names (for example `SHOW_BG` -> `SHOW_BKG`, `<gbdk/gb.h>` -> `<gb/gb.h>`) |
| `--autofix` | Corrects known header and type slips before building, and records each change (`harness/autofix.py`) |
| `--stage1` | All four at once, with `--retrieve 30` |

The first baseline is in [docs/stage0-baseline-2026-12-11.md](docs/stage0-baseline-2026-12-11.md).

Results land in `results/<model>__plain/` and `results/<model>__rag/`: `results.jsonl` holds
every attempt with the harness feedback, `summary.md` the headline numbers (built on first
try, pass@1, pass within 3 attempts, median tokens per second).

### Candidates for an 8 GB GPU

| Model | Quant | Question it answers |
| --- | --- | --- |
| Qwen3.5-9B | IQ4_XS | Is this the 8 GB edition? |
| Qwen3.5-9B | Q4_K_M | How much does the lighter quant cost in quality? |
| Qwen3.5-4B | Q8_0 | Does a smaller model at high precision beat the compressed 9B? |
| Qwen3.5-4B | Q4_K_M | The fallback tier |

On a 12 to 16 GB GPU add Qwen3.5-9B at Q5_K_M and Gemma 4 12B at Q4_K_M.

## Public dev tasks and private held-out tasks

`tasks/` is the public **dev set**: use it to build and debug the harness and prompts. Because
this repo is public, anything in it may end up in future models' training data, so a score on
`tasks/` can be inflated by memorization.

Real scores come from a **held-out set** kept outside the repo, in `heldout/` (git-ignored) or a
private repo, with the same format. Point any command at it with `--tasks heldout`. Never
train on held-out tasks or paste them into prompts while developing.

## Task format

```toml
id = "cgb_sprite_move"
language = "c"              # or "asm"
category = "sprites"
files = ["main.c"]          # files the model must write
build_flags = ["-Wm-yc"]    # optional; C default is CGB-compatible
prompt = """..."""

[[steps]]
op = "wait"                 # frames are counted from the boot ROM handing over at $0100
frames = 30

[[steps]]
op = "check"
kind = "sprite"
index = 0
x = 80
y = 72
```

Steps: `wait`, `press` (hold a button N frames), `tap` (press and release repeatedly),
`snapshot` (remember values for a later `delta` check), `check`.

Checks: `header`, `value` (symbol, register or address, with mask, exact or range),
`delta`, `sprite` (position, tile, flips, CGB palette and bank), `sprites_visible`,
`pixel`, `region`, `screen_colors`, `tile_bytes`, `bg_map` (tile and CGB palette),
`rom_bytes` (data placed in a given ROM bank).

Write `uint8_t` globals as non-static so the symbol file exports them; C symbols are found
with or without the leading underscore.

## What this harness catches, and what it does not yet

- It catches wrong behaviour, not just wrong-looking code: in a check of deliberately broken
  solutions, a sprite moving 2 px per frame, a held button counted every frame, and a VRAM
  copy during LCD mode 3 were all caught (PyBoy blocks VRAM writes in mode 3).
- PyBoy is fast (all 14 tasks run in about 2 seconds) but is not cycle-accurate. Timing-sensitive
  tasks will need the planned SameBoy cross-check before a pass counts.
- 14 tasks is a seed, not the 100+ Stage 0 calls for. Categories still missing: SRAM saves,
  collision, metatile maps, HDMA, STAT interrupts, double-speed mode, music drivers, and
  multi-file game templates.
