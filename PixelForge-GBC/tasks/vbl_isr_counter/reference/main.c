#include <gb/gb.h>
#include <stdint.h>

volatile uint16_t vbl_count;

static void on_vbl(void) { vbl_count++; }

void main(void) {
    CRITICAL {
        add_VBL(on_vbl);
    }
    set_interrupts(VBL_IFLAG);
    DISPLAY_ON;
    while (1) {
        /* busy main loop: the counter must come from the interrupt */
    }
}
