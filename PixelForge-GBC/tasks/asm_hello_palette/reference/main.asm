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
    ldh [rLCDC], a          ; LCD off (safe: we are in V-blank)

    ld a, $80               ; palette index 0, auto-increment
    ldh [rBCPS], a
    ld a, $E0               ; RGB555 green = $03E0, low byte first
    ldh [rBCPD], a
    ld a, $03
    ldh [rBCPD], a

    ld a, $42
    ld [wResult], a

    ld a, LCDC_ON | LCDC_BG_ON
    ldh [rLCDC], a
.loop:
    halt
    nop
    jr .loop

SECTION "Vars", WRAM0
wResult:: db
