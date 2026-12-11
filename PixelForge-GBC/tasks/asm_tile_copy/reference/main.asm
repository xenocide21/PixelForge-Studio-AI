INCLUDE "hardware.inc"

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
    ldh [rLCDC], a

    ld hl, TileData
    ld de, $8010            ; tile 1 in VRAM bank 0
    ld b, TileData.end - TileData
.copy:
    ld a, [hl+]
    ld [de], a
    inc de
    dec b
    jr nz, .copy

    ld a, LCDC_ON | LCDC_BG_ON
    ldh [rLCDC], a
.loop:
    halt
    nop
    jr .loop

TileData:
    REPT 8
    db $FF, $00             ; every pixel colour 1
    ENDR
.end:
