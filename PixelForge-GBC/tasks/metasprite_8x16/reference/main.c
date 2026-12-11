#include <gb/gb.h>
#include <gb/cgb.h>
#include <stdint.h>

static const palette_color_t opal[4] = { RGB(0, 0, 0), RGB(0, 0, 0), RGB(0, 0, 0), RGB(31, 0, 31) };
static uint8_t tiles[64];

void main(void) {
    for (uint8_t i = 0; i < 64; i++) tiles[i] = 0xFF;
    DISPLAY_OFF;
    SPRITES_8x16;
    set_sprite_palette(0, 1, opal);
    set_sprite_data(0, 4, tiles);
    set_sprite_tile(0, 0);
    set_sprite_tile(1, 2);
    move_sprite(0, 40 + 8, 40 + 16);
    move_sprite(1, 48 + 8, 40 + 16);
    SHOW_SPRITES;
    SHOW_BKG;
    DISPLAY_ON;
    while (1) vsync();
}
