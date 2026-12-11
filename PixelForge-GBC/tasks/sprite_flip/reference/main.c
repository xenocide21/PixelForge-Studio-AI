#include <gb/gb.h>
#include <stdint.h>

static const uint8_t tile[16] = { 0xFF,0xFF, 0xFF,0xFF, 0xFF,0xFF, 0xFF,0xFF, 0xFF,0xFF, 0xFF,0xFF, 0xFF,0xFF, 0xFF,0xFF };
uint8_t player_x = 80;

void main(void) {
    uint8_t flags = 0;
    set_sprite_data(0, 1, tile);
    set_sprite_tile(0, 0);
    move_sprite(0, player_x + 8, 64 + 16);
    SHOW_SPRITES;
    DISPLAY_ON;
    while (1) {
        uint8_t keys = joypad();
        if (keys & J_LEFT)  { player_x--; flags = S_FLIPX; }
        if (keys & J_RIGHT) { player_x++; flags = 0; }
        set_sprite_prop(0, flags);
        move_sprite(0, player_x + 8, 64 + 16);
        vsync();
    }
}
