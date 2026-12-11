"""Deterministic fixes for mistakes small models make over and over.

These are not a substitute for a model that knows GBDK. They are cheap guards that let
the bake-off measure what is left once the most common slips are corrected, and they
record every change so the fix rate itself is a metric.
"""
from __future__ import annotations

import re

HEADER_FIXES = {
    "gbdk/gb.h": "gb/gb.h", "gbdk/cgb.h": "gb/cgb.h", "gbdk/gbc.h": "gb/cgb.h", "gbdk-cgb.h": "gb/cgb.h",
    "gbdk.h": "gb/gb.h", "gb.h": "gb/gb.h", "cgb.h": "gb/cgb.h", "gbdk/rgb.h": "gb/cgb.h",
    "gbdk/hardware.h": "gb/hardware.h", "hardware.h": "gb/hardware.h", "gbc.h": "gb/cgb.h",
}
TYPE_SHIMS = {"u8": "uint8_t", "u16": "uint16_t", "u32": "uint32_t", "s8": "int8_t", "s16": "int16_t",
              "i8": "int8_t", "i16": "int16_t", "UINT8": "uint8_t", "UINT16": "uint16_t"}


def fix_c(source: str) -> tuple[str, list[str]]:
    applied = []

    def header(m: re.Match) -> str:
        name = m.group(2)
        if name in HEADER_FIXES:
            applied.append(f"#include <{name}> -> <{HEADER_FIXES[name]}>")
            return f"{m.group(1)}<{HEADER_FIXES[name]}>"
        return m.group(0)

    source = re.sub(r'(#include\s*)[<"]([\w./-]+\.h)[>"]', header, source)
    needed = [t for t in TYPE_SHIMS if re.search(rf"\b{t}\b", source)
              and not re.search(rf"typedef[^;]*\b{t}\s*;", source)]
    shim = []
    if needed or re.search(r"\b(uint8_t|uint16_t|int8_t|int16_t)\b", source):
        if not re.search(r"#include\s*<stdint.h>", source):
            shim.append("#include <stdint.h>")
            applied.append("added #include <stdint.h>")
    if re.search(r"\b(bool|true|false)\b", source) and not re.search(r"#include\s*<stdbool.h>", source):
        shim.append("#include <stdbool.h>")
        applied.append("added #include <stdbool.h>")
    for t in needed:
        shim.append(f"typedef {TYPE_SHIMS[t]} {t};")
        applied.append(f"typedef for {t}")
    if shim:
        includes = list(re.finditer(r"^#include[^\n]*\n", source, re.M))
        at = includes[-1].end() if includes else 0
        source = source[:at] + "\n".join(shim) + "\n" + source[at:]
    return source, applied


def fix_files(files: dict[str, str]) -> tuple[dict[str, str], list[str]]:
    out, applied = {}, []
    for name, text in files.items():
        if name.endswith((".c", ".h")):
            text, a = fix_c(text)
            applied += [f"{name}: {x}" for x in a]
        out[name] = text
    return out, applied
