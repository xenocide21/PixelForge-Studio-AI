#include <gb/gb.h>
#include <stdint.h>

BANKREF_EXTERN(level_data)
extern const uint8_t level_data[4];

uint8_t result[4];

void main(void) {
    uint8_t saved = CURRENT_BANK;
    SWITCH_ROM(BANK(level_data));
    for (uint8_t i = 0; i < 4; i++) result[i] = level_data[i];
    SWITCH_ROM(saved);
    DISPLAY_ON;
    while (1) vsync();
}
