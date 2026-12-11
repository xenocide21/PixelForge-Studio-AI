# GBC quick reference (GBDK-2020 4.6 and RGBDS 1.0)

This card stands in for retrieval during the Stage 0 bake-off. Keep it general: it must not
contain task solutions.

## Hardware facts (Pan Docs)
- Screen 160x144. Background and window maps are 32x32 tiles at $9800 or $9C00.
- Tiles are 8x8, 16 bytes, 2 bits per pixel: each row is two bytes (low bitplane, then high).
  Row byte pair $FF,$00 = colour 1; $00,$FF = colour 2; $FF,$FF = colour 3.
- CGB VRAM has two 8 KiB banks selected by VBK ($FF4F). In bank 1, the map area holds
  attributes: bits 0-2 palette, bit 3 tile VRAM bank, bit 5 X flip, bit 6 Y flip, bit 7 priority.
- 8 background and 8 sprite palettes, 4 colours each, RGB555 little-endian. Sprite colour 0 is transparent.
- Palette RAM is written through BCPS/BCPD ($FF68/$FF69, background) and OCPS/OCPD ($FF6A/$FF6B, sprites).
  Writing $80 to BCPS selects index 0 with auto-increment.
- OAM holds 40 sprites, at most 10 per scanline. OAM Y is screen Y + 16 and X is screen X + 8.
  Sprite attribute bits: 0-2 CGB palette, 3 tile VRAM bank, 5 X flip, 6 Y flip, 7 behind background.
- 8x16 sprite mode (LCDC bit 2) ignores bit 0 of the tile index: the top tile is even.
- VRAM is not accessible during LCD mode 3. Write it with the LCD off (only turn the LCD off during
  V-blank, LY >= 144) or during V-blank/H-blank.
- The boot ROM leaves logo tiles in VRAM and the map; clear what you rely on.
- Window: visible when LCDC bit 5 is set; its top-left is at screen (WX - 7, WY).
- Interrupt enable IE is $FFFF; V-blank is bit 0.
- Audio: NR52 bit 7 powers the APU; bits 0-3 report channels playing. NR51 routes channels
  (low nibble right, high nibble left). NR50 sets master volume. Pulse 1 uses NR10-NR14:
  NR11 bits 6-7 duty, NR12 volume/envelope (upper nibble volume, low 3 bits pace, 0 = no envelope),
  NR14 bit 7 triggers, bit 6 enables the length timer.

## GBDK-2020 C API (include <gb/gb.h> and <gb/cgb.h>)
- `RGB(r, g, b)` builds a palette_color_t from 5-bit channels.
- `set_bkg_palette(first, count, colours)`, `set_sprite_palette(first, count, colours)`.
- `set_bkg_data(first_tile, count, data)`, `set_sprite_data(first_tile, count, data)` write tile data
  into the VRAM bank currently selected by `VBK_REG` (`VBK_BANK_0`/`VBK_TILES`, `VBK_BANK_1`/`VBK_ATTRIBUTES`).
- `set_bkg_tiles(x, y, w, h, tiles)`, `fill_bkg_rect(x, y, w, h, tile)`, `set_win_tiles`, `fill_win_rect`.
  With `VBK_REG = VBK_ATTRIBUTES` the same calls write attribute bytes; `set_bkg_attributes` also exists.
- `move_bkg(x, y)`, `scroll_bkg(dx, dy)`, `move_win(wx, wy)`.
- `set_sprite_tile(n, tile)`, `set_sprite_prop(n, flags)`, `move_sprite(n, oam_x, oam_y)`.
  Flags: `S_FLIPX`, `S_FLIPY`, `S_PRIORITY`, `S_BANK`, CGB palette number in bits 0-2.
- `SHOW_BKG`, `SHOW_SPRITES`, `SHOW_WIN`, `DISPLAY_ON`, `DISPLAY_OFF`, `SPRITES_8x8`, `SPRITES_8x16`.
- `joypad()` returns a bitmask: `J_RIGHT J_LEFT J_UP J_DOWN J_A J_B J_SELECT J_START`.
- `vsync()` waits for the next V-blank. `add_VBL(handler)` inside `CRITICAL { }`, then
  `set_interrupts(VBL_IFLAG)`. Variables shared with a handler should be `volatile`.
- Registers are exposed as `NR52_REG`, `LCDC_REG`, `SCX_REG`, `WX_REG`, `VBK_REG` and so on (<gb/hardware.h>).
- Banking: put `#pragma bank N` at the top of a .c file and `BANKREF(symbol)` after the data.
  In the user: `BANKREF_EXTERN(symbol)`, then `SWITCH_ROM(BANK(symbol))`; save and restore
  `CURRENT_BANK` around the access. MBC and bank count come from linker flags such as
  `-Wl-yt0x19 -Wl-yo4`.

## RGBDS
- Entry point: `SECTION "Header", ROM0[$100]`, then `nop`, `jp Main`, `ds $150 - @, 0`; rgbfix fills the header.
- `ldh` for $FF00-$FFFF. `ld a, [hl+]` reads and increments HL.
- `hardware.inc` v6 names: rLCDC, rSTAT, rLY, rBCPS, rBCPD, rVBK, rIE, rNR52; flags LCDC_ON, LCDC_BG_ON, IE_VBLANK.
- Export a label to the symbol file with `::` (for example `wResult:: db` in a WRAM0 section).
