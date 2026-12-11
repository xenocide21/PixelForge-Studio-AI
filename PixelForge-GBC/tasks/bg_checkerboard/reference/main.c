#include <gb/gb.h>
#include <gb/cgb.h>
#include <stdint.h>

static const palette_color_t pal[4] = { RGB(31, 31, 31), RGB(0, 0, 0), RGB(0, 0, 0), RGB(0, 0, 0) };
static const uint8_t tiles[32] = {
    0x00,0x00, 0x00,0x00, 0x00,0x00, 0x00,0x00, 0x00,0x00, 0x00,0x00, 0x00,0x00, 0x00,0x00,
    0xFF,0x00, 0xFF,0x00, 0xFF,0x00, 0xFF,0x00, 0xFF,0x00, 0xFF,0x00, 0xFF,0x00, 0xFF,0x00
};

void main(void) {
    uint8_t row[20];
    DISPLAY_OFF;
    set_bkg_palette(0, 1, pal);
    set_bkg_data(0, 2, tiles);
    for (uint8_t y = 0; y < 18; y++) {
        for (uint8_t x = 0; x < 20; x++) row[x] = (x + y) & 1;
        set_bkg_tiles(0, y, 20, 1, row);
    }
    SHOW_BKG;
    DISPLAY_ON;
    while (1) vsync();
}
