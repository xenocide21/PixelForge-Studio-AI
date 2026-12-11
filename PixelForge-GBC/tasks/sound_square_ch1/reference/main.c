#include <gb/gb.h>
#include <gb/hardware.h>
#include <stdint.h>

void main(void) {
    NR52_REG = 0x80;   /* APU on */
    NR50_REG = 0x77;   /* full volume both sides */
    NR51_REG = 0x11;   /* channel 1 to left and right */
    NR10_REG = 0x00;   /* no sweep */
    NR11_REG = 0x80;   /* 50% duty */
    NR12_REG = 0xF0;   /* volume 15, no envelope */
    NR13_REG = 0xD6;   /* period low */
    NR14_REG = 0x86;   /* trigger, length off, period high */
    DISPLAY_ON;
    while (1) vsync();
}
