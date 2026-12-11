#include <gb/gb.h>
#include <stdint.h>

void main(void) {
    SHOW_BKG;
    DISPLAY_ON;
    while (1) {
        scroll_bkg(1, 0);
        vsync();
    }
}
