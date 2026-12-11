#include <gb/gb.h>
#include <gb/cgb.h>
#include <stdint.h>

static const palette_color_t pal7[4] = { RGB(0, 0, 0), RGB(0, 0, 0), RGB(0, 0, 0), RGB(0, 31, 31) };
static const uint8_t solid[16] = { 0xFF,0xFF, 0xFF,0xFF, 0xFF,0xFF, 0xFF,0xFF, 0xFF,0xFF, 0xFF,0xFF, 0xFF,0xFF, 0xFF,0xFF };

void main(void) {
    DISPLAY_OFF;
    VBK_REG = VBK_BANK_1;
    set_sprite_data(5, 1, solid);
    VBK_REG = VBK_BANK_0;
    set_sprite_palette(7, 1, pal7);
    set_sprite_tile(0, 5);
    set_sprite_prop(0, S_BANK | 7);
    move_sprite(0, 120 + 8, 20 + 16);
    SHOW_SPRITES;
    SHOW_BKG;
    DISPLAY_ON;
    while (1) vsync();
}
