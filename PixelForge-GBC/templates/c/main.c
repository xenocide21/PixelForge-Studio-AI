/* PixelForge GBC starter template: GBDK-2020, Game Boy Color. Compiles as is. */
#include <gb/gb.h>
#include <gb/cgb.h>
#include <stdint.h>
#include <stdbool.h>

void main(void) {
    DISPLAY_OFF;
    /* Load palettes, tiles and maps here, while the LCD is off. */

    SHOW_BKG;
    DISPLAY_ON;
    while (1) {
        /* Per-frame logic here: read joypad(), update state, move sprites. */
        vsync();
    }
}
