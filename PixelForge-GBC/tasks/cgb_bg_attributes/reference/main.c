#include <gb/gb.h>
#include <gb/cgb.h>
#include <stdint.h>

static const palette_color_t pals[12] = {
    RGB(0, 0, 0), RGB(0, 0, 0), RGB(0, 0, 0), RGB(0, 0, 0),
    RGB(0, 0, 0), RGB(0, 0, 0), RGB(0, 0, 0), RGB(31, 0, 0),
    RGB(0, 0, 0), RGB(0, 0, 0), RGB(0, 0, 0), RGB(0, 31, 0)
};
static const uint8_t solid[16] = { 0xFF,0xFF, 0xFF,0xFF, 0xFF,0xFF, 0xFF,0xFF, 0xFF,0xFF, 0xFF,0xFF, 0xFF,0xFF, 0xFF,0xFF };

void main(void) {
    uint8_t row[20];
    DISPLAY_OFF;
    set_bkg_palette(0, 3, pals);
    set_bkg_data(0, 1, solid);
    for (uint8_t x = 0; x < 20; x++) row[x] = (x < 10) ? 1 : 2;
    VBK_REG = VBK_ATTRIBUTES;
    for (uint8_t y = 0; y < 18; y++) set_bkg_tiles(0, y, 20, 1, row);
    VBK_REG = VBK_TILES;
    fill_bkg_rect(0, 0, 20, 18, 0);
    SHOW_BKG;
    DISPLAY_ON;
    while (1) vsync();
}
