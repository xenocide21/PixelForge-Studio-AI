#include <gb/gb.h>
#include <gb/cgb.h>
#include <stdint.h>

static const palette_color_t pal[4] = { RGB(0, 0, 31), RGB(0, 0, 0), RGB(0, 0, 0), RGB(31, 31, 0) };
static const uint8_t blank[16] = { 0 };
static const uint8_t solid[16] = { 0xFF,0xFF, 0xFF,0xFF, 0xFF,0xFF, 0xFF,0xFF, 0xFF,0xFF, 0xFF,0xFF, 0xFF,0xFF, 0xFF,0xFF };

void main(void) {
    DISPLAY_OFF;
    set_bkg_palette(0, 1, pal);
    set_bkg_data(0, 1, blank);
    set_bkg_data(1, 1, solid);
    fill_bkg_rect(0, 0, 32, 32, 0);
    fill_win_rect(0, 0, 20, 1, 1);
    move_win(7, 136);
    SHOW_BKG;
    SHOW_WIN;
    DISPLAY_ON;
    while (1) vsync();
}
