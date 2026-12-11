#include <gb/gb.h>
#include <stdint.h>

uint8_t press_count;

void main(void) {
    uint8_t prev = 0;
    DISPLAY_ON;
    while (1) {
        uint8_t keys = joypad();
        if ((keys & J_A) && !(prev & J_A)) press_count++;
        prev = keys;
        vsync();
    }
}
