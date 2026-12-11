; PixelForge GBC starter template: RGBDS, Game Boy Color. Assembles as is.
INCLUDE "hardware.inc"

SECTION "Header", ROM0[$100]
    nop
    jp Main
    ds $150 - @, 0              ; rgbfix fills in the header

SECTION "Main", ROM0
Main:
    di
.waitVBlank:                    ; only turn the LCD off during V-blank
    ldh a, [rLY]
    cp 144
    jr c, .waitVBlank
    xor a
    ldh [rLCDC], a

    ; Set up palettes, tiles and maps here, while the LCD is off.

    ld a, LCDC_ON | LCDC_BG_ON
    ldh [rLCDC], a
.loop:
    halt
    nop
    jr .loop

; Copy BC bytes from [HL] to [DE]. Only call it with the LCD off or during V-blank
; when the destination is VRAM.
Memcopy::
    ld a, [hl+]
    ld [de], a
    inc de
    dec bc
    ld a, b
    or c
    jr nz, Memcopy
    ret

SECTION "Variables", WRAM0
; Export variables with a double colon, for example:  wCounter:: db
