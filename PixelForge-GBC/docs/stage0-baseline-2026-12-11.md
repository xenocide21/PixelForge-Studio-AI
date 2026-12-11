# Stage 0 baseline bake-off, 2026-12-11

**No off-the-shelf small model can write working GBC code yet.** Across 16 runs, the best result
was Qwen3.5-9B at Q4_K_M with thinking on and the reference card: 3 of 14 tasks passed within
three attempts, 0 on the first try. That is the baseline any fine-tuning has to beat.

## Setup

- Machine: Lenovo Legion Slim 7, Ryzen 9 6900HX, RX 6800S 8 GB, 40 GB RAM, Windows, LM Studio
  with the Vulkan llama.cpp runtime 2.86.1.
- Models: unsloth GGUFs of Qwen3.5-9B (IQ4_XS 4.81 GiB, Q4_K_M 5.29 GiB) and Qwen3.5-4B
  (Q8_0 4.17 GiB, Q4_K_M 2.55 GiB).
- Settings: 16K context, 4,000-token cap per reply, 3 attempts (first try plus 2 repairs with
  harness feedback), temperature 0.2. "Thinking off" sends `reasoning_effort: none`.
- Tasks: the 14 public dev tasks in `tasks/` (12 C, 2 assembly). "rag" means the
  `bakeoff/reference_card.md` notes were added to every prompt.

## Results

Columns: built on first try / passed on first try / passed within 3 attempts, out of 14.

| Model | Thinking | Card | Built first | Pass@1 | Pass within 3 | Median tok/s | VRAM in use |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 9B Q4_K_M | on | yes | 2 | 0 | **3** | 31.3 | 5.8 GB |
| 9B Q4_K_M | off | yes | 0 | 0 | 1 | 28.8 | 5.8 GB |
| 9B IQ4_XS | on | yes | 1 | 1 | 1 | 34.7 | 5.3 GB |
| 9B IQ4_XS | off | yes | 0 | 0 | 0 | 30.4 | 5.3 GB |
| 9B Q4_K_M | on | no | 0 | 0 | 0 | 31.3 | 5.8 GB |
| 9B Q4_K_M | off | no | 0 | 0 | 0 | 30.0 | 5.8 GB |
| 9B IQ4_XS | on | no | 0 | 0 | 0 | 34.6 | 5.3 GB |
| 9B IQ4_XS | off | no | 0 | 0 | 0 | 33.2 | 5.3 GB |
| 4B Q8_0 | either | either | 0 | 0 | 0 | 33.6 to 39.2 | 6.6 GB* |
| 4B Q4_K_M | either | either | 0 | 0 | 0 | 42.7 to 52.8 | 5.0 GB* |

\* The 4B figures include the 1.24 GiB vision projector that LM Studio loaded with it.

Tasks that ever passed: `vbl_isr_counter`, `a_press_counter`, `sound_square_ch1`. No assembly
task, and no task involving graphics, palettes or banking, passed in any run.

## Why they fail

- **Invented headers.** Most build failures include `gbdk/gb.h`, `gbdk/cgb.h`, `gbdk.h`,
  `gbdk-cgb.h` or `gbdk/gbc.h`. GBDK's real headers are `gb/gb.h` and `gb/cgb.h`. The reference
  card names the right ones, and models still often ignore it.
- **Wrong dialects.** Types GBDK does not define (`u8`, `bool` without a header) and RGBDS
  assembly written in other assemblers' syntax (`ORG`, `#$80`, labels outside a `SECTION`).
- **Runaway replies.** With thinking off, every model often repeats itself until it hits the
  cap. With thinking on, the 9B usually finishes, but the 4B thinks past 4,000 tokens on 36 to 40
  of 42 attempts, so its thinking-on numbers mostly measure verbosity.
- **Harness check.** No harness or Windows errors in any run; two failures were rebuilt by hand
  and matched the recorded verdict.

## What this changes

1. **The 8 GB edition should be the 9B, and Q4_K_M fits.** It used 5.8 GB at 16K context on the
   RX 6800S and repaired better than IQ4_XS (3 passes against 1). The 4B is not viable as a
   general coding model at this stage.
2. **Fine-tuning is clearly needed**, and the headroom is large. Retrieval alone moved the 9B
   from 0 to at most 3 of 14.
3. **Cheap wins come first.** Most failures are a handful of repeated mistakes (headers, types,
   assembler syntax). Starting every task from a known-good project template, as the
   architecture's "tested templates" rule says, should remove most of them before any training.
4. **The sample is small.** A difference of 1 to 3 tasks out of 14 is within noise. Comparisons
   between quants need the full 100+ task suite.

## Next experiments

- Template mode: give the model a minimal, compiling `main.c` or `main.asm` skeleton with the
  correct includes and main loop, and measure the jump.
- Thinking on with a larger cap (8,000 tokens) for the 9B only, to see whether truncation hides passes.
- Grow the suite toward 100+ tasks and create the private held-out set.
