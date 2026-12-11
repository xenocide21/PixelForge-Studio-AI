"""Generate synthetic training tasks, each with a reference solution and emulator checks.

    python -m training.gen_tasks --out training/work/generated --per-family 40 --seed 1
    python -m harness.evaluate training/work/generated        # every reference must pass

Each family is a parameterised template: random parameters produce a prompt (with varied
wording), harness steps/checks, and a reference solution. The output folders use the same
format as tasks/, so the normal harness loads them. These tasks are TRAINING data only:
they are never used to score the model (tasks/ and heldout/ are), and build_dataset.py drops
any example whose prompt is too close to an eval task.
"""
from __future__ import annotations

import argparse
import random
import shutil
from dataclasses import dataclass, field
from pathlib import Path

C_HEAD = "Write a GBDK-2020 program for the Game Boy Color in a single file, main.c."
ASM_HEAD = """Write an RGBDS assembly program for the Game Boy Color in a single file, main.asm.
The harness assembles every .asm file, links them, and runs `rgbfix -v -C -p 0xFF`.
A CC0 copy of gbdev's hardware.inc (version 6) is available via INCLUDE "hardware.inc"."""

SOLID = "{ 0xFF,0xFF, 0xFF,0xFF, 0xFF,0xFF, 0xFF,0xFF, 0xFF,0xFF, 0xFF,0xFF, 0xFF,0xFF, 0xFF,0xFF }"
BUTTONS = {"a": "J_A", "b": "J_B", "start": "J_START", "select": "J_SELECT"}
DIRS = {"left": ("J_LEFT", -1, 0), "right": ("J_RIGHT", 1, 0), "up": ("J_UP", 0, -1), "down": ("J_DOWN", 0, 1)}
COLOURS = {
    "red": (31, 0, 0), "green": (0, 31, 0), "blue": (0, 0, 31), "yellow": (31, 31, 0),
    "magenta": (31, 0, 31), "cyan": (0, 31, 31), "white": (31, 31, 31), "orange": (31, 16, 0),
    "purple": (16, 0, 24), "dark grey": (8, 8, 8), "teal": (0, 16, 16), "pink": (31, 16, 24),
}
VAR_NAMES = ["counter", "score", "hits", "presses", "total", "tally", "clicks", "points"]


@dataclass
class Gen:
    id: str
    title: str
    language: str
    category: str
    difficulty: int
    prompt: str
    steps: list[dict]
    files: dict[str, str]
    tags: list[str] = field(default_factory=list)
    family: str = ""


def pick(rng: random.Random, *options: str) -> str:
    return rng.choice(options)


def colour(rng: random.Random, exclude: tuple = ()) -> tuple[str, tuple[int, int, int]]:
    name = rng.choice([n for n in COLOURS if n not in exclude])
    return name, COLOURS[name]


def rgb(c) -> str:
    return f"RGB({c[0]}, {c[1]}, {c[2]})"


def rgb555_word(c) -> int:
    return c[0] | (c[1] << 5) | (c[2] << 10)


# --------------------------------------------------------------------------- families
def fam_bg_colour(rng, i):
    name, c = colour(rng)
    pal, idx = rng.randrange(8), rng.randrange(4)
    pattern = {0: "0x00,0x00", 1: "0xFF,0x00", 2: "0x00,0xFF", 3: "0xFF,0xFF"}[idx]
    prompt = f"""{C_HEAD}

- {pick(rng, "Fill the whole visible background", "Cover the visible 20x18 background map")} with one tile whose
  every pixel uses colour index {idx}.
- Make that colour {name} {rgb(c)} by setting CGB background palette {pal}, colour {idx}.
- {"Use the CGB attribute map (VRAM bank 1) so every visible tile uses palette " + str(pal) + "." if pal else "The tiles use palette 0 (the default attributes)."}
- Show the background and keep the program running."""
    attr = ""
    if pal:
        attr = f"""    VBK_REG = VBK_ATTRIBUTES;
    fill_bkg_rect(0, 0, 20, 18, {pal});
    VBK_REG = VBK_TILES;
"""
    pals = ", ".join(rgb(c) if k == idx else "RGB(0, 0, 0)" for k in range(4))
    code = f"""#include <gb/gb.h>
#include <gb/cgb.h>
#include <stdint.h>

static const palette_color_t pal[4] = {{ {pals} }};
static const uint8_t tile[16] = {{ {", ".join([pattern] * 8)} }};

void main(void) {{
    DISPLAY_OFF;
    set_bkg_palette({pal}, 1, pal);
    set_bkg_data(0, 1, tile);
{attr}    fill_bkg_rect(0, 0, 20, 18, 0);
    SHOW_BKG;
    DISPLAY_ON;
    while (1) vsync();
}}
"""
    steps = [{"op": "wait", "frames": 30},
             {"op": "check", "kind": "region", "label": f"screen is {name}", "box": [0, 0, 160, 144],
              "rgb555": list(c), "fraction": 0.95}]
    return Gen(f"gen_bg_colour_{i:04d}", f"Fill the screen with {name}", "c", "palettes", 1, prompt, steps,
               {"main.c": code}, ["palettes", "cgb-attributes"])


def fam_scroll(rng, i):
    dx, dy = rng.choice([(rng.choice([-3, -2, -1, 1, 2, 3]), 0), (0, rng.choice([-2, -1, 1, 2])),
                         (rng.choice([-1, 1]), rng.choice([-1, 1]))])
    every = rng.choice([1, 1, 2, 4])
    words = []
    if dx:
        words.append(f"SCX {'increases' if dx > 0 else 'decreases'} by {abs(dx)}")
    if dy:
        words.append(f"SCY {'increases' if dy > 0 else 'decreases'} by {abs(dy)}")
    period = "every frame" if every == 1 else f"once every {every} frames"
    prompt = f"""{C_HEAD}

Turn on the background and scroll it so that {" and ".join(words)} {period}, forever.
Synchronise the movement to the vertical blank."""
    if every == 1:
        loop = f"        scroll_bkg({dx}, {dy});\n        vsync();"
    else:
        loop = f"        if ((++frame % {every}) == 0) scroll_bkg({dx}, {dy});\n        vsync();"
    code = f"""#include <gb/gb.h>
#include <stdint.h>

void main(void) {{
    uint8_t frame = 0;
    SHOW_BKG;
    DISPLAY_ON;
    while (1) {{
{loop}
    }}
}}
"""
    frames = 120
    steps = [{"op": "wait", "frames": 10},
             {"op": "snapshot", "name": "start", "values": {"scx": {"register": "SCX"}, "scy": {"register": "SCY"}}},
             {"op": "wait", "frames": frames}]
    for key, d in (("scx", dx), ("scy", dy)):
        total = d * frames // every
        exp, tol = total % 256, abs(d)  # one step of phase slack; an axis that never moves must stay put
        lo, hi = exp - tol, exp + tol
        if lo < 0 or hi > 255:  # the window crosses the wrap point: shift the wait instead of weakening the check
            raise ValueError("retry")
        steps.append({"op": "check", "kind": "delta", "label": f"{key.upper()} changed by {total}",
                      "since": "start", "key": key, "wrap8": True, "min": lo, "max": hi})
    steps.append({"op": "check", "kind": "value", "label": "background enabled", "register": "LCDC",
                  "mask": 0x81, "equals": 0x81})
    return Gen(f"gen_scroll_{i:04d}", "Scroll the background", "c", "background", 1, prompt, steps,
               {"main.c": code}, ["scx", "scy", "vsync"])


def fam_sprite_place(rng, i):
    n = rng.randrange(40)
    x, y = rng.randrange(8, 144), rng.randrange(8, 128)
    tile = rng.randrange(1, 64)
    xf, yf = rng.random() < 0.4, rng.random() < 0.4
    pal = rng.randrange(8)
    flags = [f for f, on in (("S_FLIPX", xf), ("S_FLIPY", yf)) if on] + ([str(pal)] if pal else [])
    flip_words = ", ".join(w for w, on in (("flipped horizontally", xf), ("flipped vertically", yf)) if on) or "not flipped"
    prompt = f"""{C_HEAD}

- Load a solid (every pixel colour 3) 8x8 sprite tile into sprite tile slot {tile}.
- Show hardware sprite {n} using that tile, with its top-left corner at screen position ({x}, {y}).
- The sprite is {flip_words} and uses CGB sprite palette {pal}.
- Enable sprites and the display, then idle with vsync()."""
    code = f"""#include <gb/gb.h>
#include <stdint.h>

static const uint8_t tile[16] = {SOLID};

void main(void) {{
    set_sprite_data({tile}, 1, tile);
    set_sprite_tile({n}, {tile});
    set_sprite_prop({n}, {" | ".join(flags) if flags else "0"});
    move_sprite({n}, {x} + 8, {y} + 16);
    SHOW_SPRITES;
    DISPLAY_ON;
    while (1) vsync();
}}
"""
    steps = [{"op": "wait", "frames": 20},
             {"op": "check", "kind": "sprite", "label": f"sprite {n} placed", "index": n, "x": x, "y": y,
              "tile": tile, "x_flip": xf, "y_flip": yf, "cgb_palette": pal},
             {"op": "check", "kind": "tile_bytes", "label": f"sprite tile {tile} is solid", "index": tile,
              "bytes": [0xFF] * 16},
             {"op": "check", "kind": "value", "label": "sprites enabled", "register": "LCDC", "mask": 0x82,
              "equals": 0x82}]
    return Gen(f"gen_sprite_place_{i:04d}", "Place a hardware sprite", "c", "sprites", 1, prompt, steps,
               {"main.c": code}, ["oam", "sprites"])


def fam_sprite_input(rng, i):
    speed = rng.choice([1, 1, 2, 3])
    x0, y0 = rng.randrange(40, 120), rng.randrange(40, 100)
    var_x, var_y = rng.choice([("player_x", "player_y"), ("ship_x", "ship_y"), ("pos_x", "pos_y")])
    seq = rng.sample(list(DIRS), 2)
    prompt = f"""{C_HEAD}

- Show hardware sprite 0 (a solid tile in slot 0) with its top-left corner at ({x0}, {y0}).
- Keep its screen position in global `uint8_t {var_x}` and `uint8_t {var_y}`.
- While a direction is held on the D-pad, move it {speed} pixel{"s" if speed > 1 else ""} per frame in that direction.
- Update the sprite once per frame, synchronised to V-blank."""
    code = f"""#include <gb/gb.h>
#include <stdint.h>

static const uint8_t tile[16] = {SOLID};
uint8_t {var_x} = {x0};
uint8_t {var_y} = {y0};

void main(void) {{
    set_sprite_data(0, 1, tile);
    set_sprite_tile(0, 0);
    move_sprite(0, {var_x} + 8, {var_y} + 16);
    SHOW_SPRITES;
    DISPLAY_ON;
    while (1) {{
        uint8_t keys = joypad();
        if (keys & J_LEFT)  {var_x} -= {speed};
        if (keys & J_RIGHT) {var_x} += {speed};
        if (keys & J_UP)    {var_y} -= {speed};
        if (keys & J_DOWN)  {var_y} += {speed};
        move_sprite(0, {var_x} + 8, {var_y} + 16);
        vsync();
    }}
}}
"""
    steps = [{"op": "wait", "frames": 20},
             {"op": "check", "kind": "sprite", "label": "start position", "index": 0, "x": x0, "y": y0}]
    x, y = x0, y0
    for d in seq:
        frames = rng.randrange(4, 12)
        _, ddx, ddy = DIRS[d]
        x, y = x + ddx * speed * frames, y + ddy * speed * frames
        steps += [{"op": "press", "button": d, "frames": frames, "after": 4},
                  {"op": "check", "kind": "value", "label": f"{var_x} after {d}", "symbol": var_x, "equals": x % 256,
                   "tol": speed},
                  {"op": "check", "kind": "value", "label": f"{var_y} after {d}", "symbol": var_y, "equals": y % 256,
                   "tol": speed},
                  {"op": "check", "kind": "sprite", "label": f"sprite follows after {d}", "index": 0, "x": x, "y": y,
                   "tol": speed}]
    return Gen(f"gen_sprite_input_{i:04d}", "Move a sprite with the D-pad", "c", "input", 2, prompt, steps,
               {"main.c": code}, ["input", "sprites"])


def fam_button_counter(rng, i):
    btn = rng.choice(list(BUTTONS))
    var = rng.choice(VAR_NAMES)
    step = rng.choice([1, 1, 2, 5])
    taps = rng.randrange(2, 7)
    prompt = f"""{C_HEAD}

Keep a global `uint8_t {var}` that starts at 0 and increases by {step} each time the {btn.upper()}
button is pressed. Holding the button down must count only once (count new presses, not frames).
Poll the joypad once per frame."""
    code = f"""#include <gb/gb.h>
#include <stdint.h>

uint8_t {var};

void main(void) {{
    uint8_t prev = 0;
    DISPLAY_ON;
    while (1) {{
        uint8_t keys = joypad();
        if ((keys & {BUTTONS[btn]}) && !(prev & {BUTTONS[btn]})) {var} += {step};
        prev = keys;
        vsync();
    }}
}}
"""
    steps = [{"op": "wait", "frames": 20},
             {"op": "check", "kind": "value", "label": f"{var} starts at 0", "symbol": var, "equals": 0},
             {"op": "tap", "button": btn, "times": taps, "hold": 6, "gap": 6},
             {"op": "check", "kind": "value", "label": f"{taps} taps counted", "symbol": var,
              "equals": (taps * step) % 256},
             {"op": "press", "button": btn, "frames": 30, "after": 5},
             {"op": "check", "kind": "value", "label": "long hold counts once", "symbol": var,
              "equals": ((taps + 1) * step) % 256}]
    return Gen(f"gen_button_counter_{i:04d}", f"Count {btn.upper()} presses", "c", "input", 1, prompt, steps,
               {"main.c": code}, ["input", "edge-detect"])


def fam_window(rng, i):
    wx, wy = rng.randrange(7, 160), rng.randrange(0, 136)
    prompt = f"""{C_HEAD}

Enable the background and the window layer. Place the window so its top-left corner is at screen
pixel ({wx - 7}, {wy}) (remember the hardware offset on WX). Keep the program running."""
    code = f"""#include <gb/gb.h>
#include <stdint.h>

void main(void) {{
    move_win({wx}, {wy});
    SHOW_BKG;
    SHOW_WIN;
    DISPLAY_ON;
    while (1) vsync();
}}
"""
    steps = [{"op": "wait", "frames": 20},
             {"op": "check", "kind": "value", "label": f"WX = {wx}", "register": "WX", "equals": wx},
             {"op": "check", "kind": "value", "label": f"WY = {wy}", "register": "WY", "equals": wy},
             {"op": "check", "kind": "value", "label": "window and background on", "register": "LCDC",
              "mask": 0xA1, "equals": 0xA1}]
    return Gen(f"gen_window_{i:04d}", "Position the window layer", "c", "background", 1, prompt, steps,
               {"main.c": code}, ["window", "wx-offset"])


def fam_frame_timer(rng, i):
    every = rng.choice([2, 3, 4, 5, 6, 8, 10, 15, 30])
    var = rng.choice(["ticks", "seconds_ish", "beat", "timer", "steps"])
    isr = rng.random() < 0.5
    how = ("from a V-blank interrupt handler (add it with add_VBL and enable the V-blank interrupt); "
           "the main loop only spins") if isr else "in the main loop, synchronised with vsync()"
    prompt = f"""{C_HEAD}

Keep a global 16-bit counter `{var}` that increases by 1 once every {every} frames. Count the frames
{how}."""
    if isr:
        code = f"""#include <gb/gb.h>
#include <stdint.h>

volatile uint16_t {var};
static uint8_t sub;

void tick(void) {{
    if (++sub == {every}) {{ sub = 0; {var}++; }}
}}

void main(void) {{
    CRITICAL {{
        add_VBL(tick);
    }}
    set_interrupts(VBL_IFLAG);
    DISPLAY_ON;
    enable_interrupts();
    while (1) {{ }}
}}
"""
    else:
        code = f"""#include <gb/gb.h>
#include <stdint.h>

uint16_t {var};

void main(void) {{
    uint8_t sub = 0;
    DISPLAY_ON;
    while (1) {{
        vsync();
        if (++sub == {every}) {{ sub = 0; {var}++; }}
    }}
}}
"""
    frames = every * 20
    steps = [{"op": "wait", "frames": 10},
             {"op": "snapshot", "name": "start", "values": {"t": {"symbol": var, "size": 2}}},
             {"op": "wait", "frames": frames},
             {"op": "check", "kind": "delta", "label": f"{var} rose 20 in {frames} frames", "since": "start",
              "key": "t", "min": 19, "max": 21}]
    return Gen(f"gen_frame_timer_{i:04d}", "Count time in frames", "c", "interrupts" if isr else "timing", 2, prompt,
               steps, {"main.c": code}, ["vblank", "interrupts" if isr else "vsync"])


def fam_sound(rng, i):
    ch = rng.choice([2, 4])
    vol, env_dir, pace = rng.randrange(8, 16), rng.choice([0, 1]), rng.randrange(1, 8)
    env = (vol << 4) | (env_dir << 3) | pace
    if ch == 2:
        duty = rng.randrange(4)
        freq = rng.randrange(1200, 2000)
        regs = [("NR21", duty << 6), ("NR22", env), ("NR23", freq & 0xFF), ("NR24", 0x80 | (freq >> 8))]
        what = (f"square channel 2 with duty setting {duty} (NR21 bits 6-7), period value {freq} "
                f"(11-bit, NR23/NR24)")
        checks = [("NR22", 0xFF, env, "envelope")]
    else:
        poly = rng.randrange(0, 256) & 0xF7
        regs = [("NR41", 0x00), ("NR42", env), ("NR43", poly), ("NR44", 0x80)]
        what = f"the noise channel 4 with NR43 = 0x{poly:02X}"
        checks = [("NR42", 0xFF, env, "envelope"), ("NR43", 0xFF, poly, "noise settings")]
    prompt = f"""{C_HEAD}

Turn the APU on, route every channel to both speakers at full master volume, then trigger
{what}, with initial volume {vol}, envelope direction {"up" if env_dir else "down"} and envelope pace {pace}.
Idle afterwards."""
    body = "\n".join(f"    {r}_REG = 0x{v:02X};" for r, v in regs)
    code = f"""#include <gb/gb.h>
#include <stdint.h>

void main(void) {{
    NR52_REG = 0x80;
    NR50_REG = 0x77;
    NR51_REG = 0xFF;
{body}
    DISPLAY_ON;
    while (1) vsync();
}}
"""
    steps = [{"op": "wait", "frames": 10},
             {"op": "check", "kind": "value", "label": "APU on", "register": "NR52", "mask": 0x80, "equals": 0x80},
             {"op": "check", "kind": "value", "label": "both speakers", "register": "NR51", "equals": 0xFF},
             {"op": "check", "kind": "value", "label": "master volume", "register": "NR50", "mask": 0x77,
              "equals": 0x77}]
    steps += [{"op": "check", "kind": "value", "label": label, "register": r, "mask": m, "equals": v}
              for r, m, v, label in checks]
    return Gen(f"gen_sound_{i:04d}", f"Play a sound on channel {ch}", "c", "sound", 2, prompt, steps,
               {"main.c": code}, ["apu", f"ch{ch}"])


def fam_bg_tiles(rng, i):
    n = rng.randrange(2, 5)
    cells, seen = [], set()
    while len(cells) < n:
        x, y = rng.randrange(20), rng.randrange(18)
        if (x, y) not in seen:
            seen.add((x, y))
            cells.append((x, y, rng.randrange(1, 4), rng.randrange(1, 8)))
    lines = "\n".join(f"  - map cell ({x}, {y}): tile {t}, palette {p}" for x, y, t, p in cells)
    prompt = f"""{C_HEAD}

Load four background tiles into slots 0-3 (slot 0 blank, slots 1-3 any non-blank pattern), clear the
whole 32x32 background map to tile 0 with palette 0, then set these cells using the tile map
(VRAM bank 0) and the CGB attribute map (VRAM bank 1):
{lines}
Leave VRAM bank 0 selected and show the background."""
    sets = "\n".join(f"    set_bkg_tile_xy({x}, {y}, {t});" for x, y, t, _ in cells)
    attrs = "\n".join(f"    set_bkg_tile_xy({x}, {y}, {p});" for x, y, _, p in cells)
    code = f"""#include <gb/gb.h>
#include <gb/cgb.h>
#include <stdint.h>

static const uint8_t tiles[64] = {{
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0xFF,0x00,0xFF,0x00,0xFF,0x00,0xFF,0x00,0xFF,0x00,0xFF,0x00,0xFF,0x00,0xFF,0x00,
    0x00,0xFF,0x00,0xFF,0x00,0xFF,0x00,0xFF,0x00,0xFF,0x00,0xFF,0x00,0xFF,0x00,0xFF,
    0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF
}};

void main(void) {{
    DISPLAY_OFF;
    set_bkg_data(0, 4, tiles);
    VBK_REG = VBK_ATTRIBUTES;
    fill_bkg_rect(0, 0, 32, 32, 0);
{attrs}
    VBK_REG = VBK_TILES;
    fill_bkg_rect(0, 0, 32, 32, 0);
{sets}
    SHOW_BKG;
    DISPLAY_ON;
    while (1) vsync();
}}
"""
    steps = [{"op": "wait", "frames": 20}]
    steps += [{"op": "check", "kind": "bg_map", "label": f"cell ({x},{y})", "x": x, "y": y, "tile": t, "palette": p}
              for x, y, t, p in cells]
    steps.append({"op": "check", "kind": "bg_map", "label": "other cells cleared", "x": 31, "y": 31, "tile": 0,
                  "palette": 0})  # cells are drawn from the visible 20x18 area, so (31, 31) is never set
    steps.append({"op": "check", "kind": "value", "label": "VRAM bank 0 selected", "register": "VBK", "mask": 1,
                  "equals": 0})
    return Gen(f"gen_bg_tiles_{i:04d}", "Place background tiles with attributes", "c", "background", 2, prompt,
               steps, {"main.c": code}, ["bg-map", "cgb-attributes"])


def fam_tile_upload(rng, i):
    slot, bank = rng.randrange(128, 256), rng.randrange(2)  # 128-255 sit at $8800-$8FFF in both addressing modes
    data = [rng.randrange(256) for _ in range(16)]
    hexes = ", ".join(f"0x{b:02X}" for b in data)
    prompt = f"""{C_HEAD}

Copy these 16 bytes of 2bpp tile data into background tile slot {slot} in VRAM bank {bank}:
{{ {hexes} }}
Do the copy while the display is off (or otherwise safely), {"switch back to VRAM bank 0 afterwards, " if bank else ""}then
turn the display on."""
    vbk_on = "    VBK_REG = VBK_BANK_1;\n" if bank else ""
    vbk_off = "    VBK_REG = VBK_BANK_0;\n" if bank else ""
    code = f"""#include <gb/gb.h>
#include <gb/cgb.h>
#include <stdint.h>

static const uint8_t tile[16] = {{ {hexes} }};

void main(void) {{
    DISPLAY_OFF;
{vbk_on}    set_bkg_data({slot}, 1, tile);
{vbk_off}    SHOW_BKG;
    DISPLAY_ON;
    while (1) vsync();
}}
"""
    steps = [{"op": "wait", "frames": 20},
             {"op": "check", "kind": "tile_bytes", "label": f"tile {slot} bank {bank}", "index": slot, "bank": bank,
              "bytes": data},
             {"op": "check", "kind": "value", "label": "VRAM bank 0 selected", "register": "VBK", "mask": 1,
              "equals": 0}]
    return Gen(f"gen_tile_upload_{i:04d}", "Upload tile data to VRAM", "c", "graphics", 1, prompt, steps,
               {"main.c": code}, ["vram", "tiles"])


def fam_asm_stripes(rng, i):
    names = rng.sample(list(COLOURS), 4)
    cols = [COLOURS[n] for n in names]
    pal = rng.randrange(8)
    attr = ""
    if pal:
        attr = f"""
    ld a, 1                 ; attribute map (VRAM bank 1): palette {pal} everywhere visible
    ldh [rVBK], a
    ld b, {pal}
    call FillVisibleMap
    xor a
    ldh [rVBK], a
"""
    pal_bytes = "\n".join(f"    ld a, ${rgb555_word(c) & 0xFF:02X}\n    ldh [rBCPD], a\n    ld a, ${rgb555_word(c) >> 8:02X}\n"
                          f"    ldh [rBCPD], a" for c in cols)
    listing = ", ".join(f"colour {k} = {n} RGB({c[0]}, {c[1]}, {c[2]})" for k, (n, c) in enumerate(zip(names, cols)))
    prompt = f"""{ASM_HEAD}
- Provide the cartridge entry point at $0100 and leave room for the header up to $0150.
- With the LCD off (turn it off only during V-blank), write background tile 0 so that every row is
  2 pixels of colour 0, 2 of colour 1, 2 of colour 2, then 2 of colour 3 (left to right), and point
  the whole visible 20x18 map at tile 0.
- Set all four colours of CGB background palette {pal}: {listing}.{" Use the attribute map in VRAM bank 1 so the visible map uses palette " + str(pal) + ", then select bank 0 again." if pal else ""}
- Turn the LCD back on with the background enabled and tile data read from $8000 (LCDC bit 4),
  then idle forever."""
    code = f"""INCLUDE "hardware.inc"

SECTION "Header", ROM0[$100]
    nop
    jp Main
    ds $150 - @, 0

SECTION "Main", ROM0
Main:
    di
.waitVBlank:
    ldh a, [rLY]
    cp 144
    jr c, .waitVBlank
    xor a
    ldh [rLCDC], a          ; LCD off (safe: we are in V-blank)

    ld hl, $8000            ; tile 0: low plane %00110011, high plane %00001111 on every row
    ld b, 8
.tile:
    ld a, $33
    ld [hl+], a
    ld a, $0F
    ld [hl+], a
    dec b
    jr nz, .tile

    ld b, 0                 ; tile map: tile 0 everywhere visible
    call FillVisibleMap
{attr}
    ld a, $80 | {pal * 8}           ; palette {pal}, colour 0, auto-increment
    ldh [rBCPS], a
{pal_bytes}

    ld a, LCDC_ON | LCDC_BLOCK01 | LCDC_BG_ON
    ldh [rLCDC], a
.loop:
    halt
    nop
    jr .loop

; Write B into the visible 20x18 part of the map at $9800.
FillVisibleMap:
    ld hl, $9800
    ld de, 32 - 20
    ld c, 18
.row:
    push bc
    ld c, 20
.col:
    ld a, b
    ld [hl+], a
    dec c
    jr nz, .col
    add hl, de
    pop bc
    dec c
    jr nz, .row
    ret
"""
    steps = [{"op": "wait", "frames": 20}]
    for k, (n, c) in enumerate(zip(names, cols)):
        x0 = 2 * k
        steps.append({"op": "check", "kind": "region", "label": f"stripe {k} is {n}",
                      "box": [8 * rng.randrange(20) + x0, 8, 8 * rng.randrange(20) + x0 + 2, 136],
                      "rgb555": list(c), "fraction": 0.0})
        steps[-1]["box"][2] = steps[-1]["box"][0] + 2  # one 2-pixel stripe, full height
        steps[-1]["fraction"] = 0.95
    steps.append({"op": "check", "kind": "value", "label": "LCD, $8000 tiles and background on",
                  "register": "LCDC", "mask": 0x91, "equals": 0x91})
    return Gen(f"gen_asm_stripes_{i:04d}", "Draw colour stripes in assembly", "asm", "palettes", 3, prompt,
               steps, {"main.asm": code}, ["rgbds", "palette-ram", "tile-data"])


def fam_asm_counter(rng, i):
    every = rng.choice([1, 2, 4, 8])
    var = rng.choice(["wFrames", "wTicks", "wCount", "wTimer"])
    prompt = f"""{ASM_HEAD}
- Provide the cartridge entry point at $0100 and leave room for the header up to $0150.
- Keep a WRAM byte exported as `{var}`, starting at 0, that increases by 1 once every {every} frame{"s" if every > 1 else ""}.
- Use the V-blank interrupt: put a handler at the $40 vector, enable only the V-blank interrupt in IE,
  clear any pending flags in IF, and enable interrupts. The main loop just halts.
- Keep the LCD on (do not turn it off)."""
    inc = f"""    ld hl, {var}
    inc [hl]""" if every == 1 else f"""    ld hl, wSub
    inc [hl]
    ld a, [hl]
    cp {every}
    jr nz, .done
    xor a
    ld [hl], a
    ld hl, {var}
    inc [hl]
.done:"""
    code = f"""INCLUDE "hardware.inc"

SECTION "VBlank", ROM0[$40]
    jp VBlankHandler

SECTION "Header", ROM0[$100]
    nop
    jp Main
    ds $150 - @, 0

SECTION "Main", ROM0
Main:
    di
    xor a
    ld [{var}], a
    ld [wSub], a
    ld a, IE_VBLANK
    ldh [rIE], a
    xor a
    ldh [rIF], a
    ei
.loop:
    halt
    nop
    jr .loop

VBlankHandler:
    push af
    push hl
{inc}
    pop hl
    pop af
    reti

SECTION "Vars", WRAM0
{var}:: db
wSub: db
"""
    frames = every * 30
    steps = [{"op": "wait", "frames": 10},
             {"op": "snapshot", "name": "start", "values": {"c": {"symbol": var}}},
             {"op": "wait", "frames": frames},
             {"op": "check", "kind": "delta", "label": f"{var} rose 30", "since": "start", "key": "c", "wrap8": True,
              "min": 29, "max": 31},
             {"op": "check", "kind": "value", "label": "only V-blank enabled", "register": "IE", "mask": 0x1F,
              "equals": 0x01}]
    return Gen(f"gen_asm_counter_{i:04d}", "Count frames in a V-blank handler", "asm", "interrupts", 2, prompt,
               steps, {"main.asm": code}, ["rgbds", "interrupts"])


FAMILIES = {f.__name__[4:]: f for f in (
    fam_bg_colour, fam_scroll, fam_sprite_place, fam_sprite_input, fam_button_counter, fam_window,
    fam_frame_timer, fam_sound, fam_bg_tiles, fam_tile_upload, fam_asm_stripes, fam_asm_counter)}


# --------------------------------------------------------------------------- TOML writer
def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(v, list):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{k} = {_toml_value(x)}" for k, x in v.items()) + " }"
    raise TypeError(type(v))


def write_task(g: Gen, root: Path) -> Path:
    d = root / g.id
    if d.exists():
        shutil.rmtree(d)
    (d / "reference").mkdir(parents=True)
    head = {"id": g.id, "title": g.title, "language": g.language, "category": g.category,
            "difficulty": g.difficulty, "tags": g.tags, "family": g.family, "files": list(g.files)}
    out = [f"{k} = {_toml_value(v)}" for k, v in head.items()]
    out.append('prompt = """\n' + g.prompt.replace("\\", "\\\\").strip() + '\n"""')
    for s in g.steps:
        out.append("\n[[steps]]")
        out += [f"{k} = {_toml_value(v)}" for k, v in s.items()]
    (d / "task.toml").write_text("\n".join(out) + "\n", encoding="utf-8")
    for name, body in g.files.items():
        (d / "reference" / name).write_text(body, encoding="utf-8")
    return d


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "work" / "generated")
    ap.add_argument("--per-family", type=int, default=40)
    ap.add_argument("--families", nargs="*", choices=sorted(FAMILIES), help="default: all")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    seen_prompts: set[str] = set()
    count = 0
    for name in args.families or sorted(FAMILIES):
        made = tries = 0
        while made < args.per_family and tries < args.per_family * 20:
            tries += 1
            try:
                g = FAMILIES[name](rng, made)
            except ValueError:  # a family rejected its own random draw
                continue
            if g.prompt in seen_prompts:
                continue
            seen_prompts.add(g.prompt)
            g.family = name
            write_task(g, args.out)
            made += 1
        count += made
        print(f"{name:16s} {made}")
    print(f"{count} tasks -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
