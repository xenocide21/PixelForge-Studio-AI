#include <gb/gb.h>
#include <gb/cgb.h>
#include <stdint.h>

static const palette_color_t bg_pal[4]  = { RGB(0, 0, 31), RGB(10, 10, 10), RGB(20, 20, 20), RGB(31, 31, 31) };
static const palette_color_t obj_pal[4] = { RGB(0, 0, 0), RGB(0, 0, 0), RGB(0, 0, 0), RGB(31, 0, 0) };
static const uint8_t solid_tile[16] = {
    0xFF,0xFF, 0xFF,0xFF, 0xFF,0xFF, 0xFF,0xFF, 0xFF,0xFF, 0xFF,0xFF, 0xFF,0xFF, 0xFF,0xFF
};

uint8_t player_x;

void main(void) {
    DISPLAY_OFF;
    set_bkg_palette(0, 1, bg_pal);
    set_sprite_palette(0, 1, obj_pal);
    set_sprite_data(0, 1, solid_tile);
    set_sprite_tile(0, 0);
    set_sprite_prop(0, 0);
    player_x = 80;
    move_sprite(0, player_x + 8, 72 + 16);
    SHOW_BKG;
    SHOW_SPRITES;
    DISPLAY_ON;
    while (1) {
        if (joypad() & J_RIGHT) {
            player_x++;
            move_sprite(0, player_x + 8, 72 + 16);
        }
        vsync();
    }
}
