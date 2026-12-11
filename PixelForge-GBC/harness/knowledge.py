"""Retrieval over the real toolchain headers, and repair hints for build errors.

The index is built from the GBDK-2020 headers and RGBDS hardware.inc that are actually
installed, so every name it suggests exists. No embeddings: a keyword score is enough to
pick a few dozen relevant signatures for a task, and it runs anywhere.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .toolchain import GBDK, INCLUDE_DIR

C_HEADERS = ["gb/gb.h", "gb/cgb.h", "gb/hardware.h", "gb/metasprites.h", "gbdk/platform.h"]
REAL_C_INCLUDES = ["gb/gb.h", "gb/cgb.h", "gb/hardware.h", "gb/metasprites.h", "stdint.h", "stdbool.h", "string.h", "rand.h"]

STOP = set("a an the and or of to in on for with is are be it this that as by at from into its use using set get "
           "write program file single each every one two must when then while only not no".split())


@dataclass(frozen=True)
class Entry:
    name: str
    kind: str      # "function", "macro" or "asm"
    header: str
    signature: str
    doc: str

    def render(self) -> str:
        doc = f"  // {self.doc}" if self.doc else ""
        return f"{self.signature}{doc}"


def _words(text: str) -> set[str]:
    parts = re.findall(r"[A-Za-z][A-Za-z0-9]+", text)
    out = set()
    for p in parts:
        for w in re.split(r"_|(?<=[a-z])(?=[A-Z])", p):
            w = w.lower()
            if len(w) > 1 and w not in STOP:
                out.add(w)
    return out


def _first_sentence(doc: str) -> str:
    doc = re.sub(r"@\w+.*", "", doc, flags=re.S)
    doc = re.sub(r"\s+", " ", doc).strip(" */")
    return doc.split(". ")[0][:140]


def _parse_c_header(path: Path, header: str) -> list[Entry]:
    text = path.read_text(encoding="utf-8", errors="replace")
    entries: list[Entry] = []
    doc = ""
    for m in re.finditer(r"/\*\*(.*?)\*/|^[ \t]*#define[ \t]+(\w+)(\([^)]*\))?[^\n]*|^[ \t]*((?:inline|static|extern|\w+)[\w \t\*]*?\b(\w+)[ \t]*\(([^;{)]*)\))", text, re.S | re.M):
        if m.group(1) is not None:
            doc = _first_sentence(m.group(1))
            continue
        if m.group(2):
            name = m.group(2)
            if name.startswith("_") or name.endswith("_INCLUDE") or name.endswith("_H"):
                doc = ""
                continue
            entries.append(Entry(name, "macro", header, f"#define {name}{m.group(3) or ''}", doc))
        elif m.group(5):
            name = m.group(5)
            if name in ("if", "while", "for", "switch", "return", "sizeof") or name.startswith("_"):
                continue
            sig = re.sub(r"\s+", " ", m.group(4)).replace("inline ", "").strip() + ";"
            entries.append(Entry(name, "function", header, sig, doc))
        doc = ""
    for m in re.finditer(r"^__REG\s+(\w+);\s*(?:/\*\*<\s*(.*?)\*/)?", text, re.M):
        entries.append(Entry(m.group(1), "macro", header, f"volatile uint8_t {m.group(1)};  /* register */",
                             _first_sentence(m.group(2) or "")))
    return entries


def _parse_hardware_inc(path: Path) -> list[Entry]:
    entries = []
    for m in re.finditer(r"^\s*def\s+(\w+)\s+equ\s+([^\n;]+)(?:;\s*(.*))?$", path.read_text(encoding="utf-8"), re.M | re.I):
        name, value, comment = m.group(1), m.group(2).strip(), (m.group(3) or "").strip()
        if name.startswith("B_") or name == "HARDWARE_INC":
            continue
        entries.append(Entry(name, "asm", "hardware.inc", f"def {name} equ {value}", comment[:140]))
    return entries


@lru_cache(maxsize=1)
def index() -> tuple[Entry, ...]:
    entries: list[Entry] = []
    inc = GBDK / "include"
    for h in C_HEADERS:
        p = inc / h
        if p.exists():
            entries += _parse_c_header(p, h)
    hw = INCLUDE_DIR / "hardware.inc"
    if hw.exists():
        entries += _parse_hardware_inc(hw)
    seen, unique = set(), []
    for e in entries:
        if (e.name, e.kind) not in seen:
            seen.add((e.name, e.kind))
            unique.append(e)
    return tuple(unique)


def retrieve(query: str, language: str, k: int = 30) -> list[Entry]:
    q = _words(query)
    kinds = ("asm",) if language == "asm" else ("function", "macro")
    scored = []
    for e in index():
        if e.kind not in kinds:
            continue
        name_words = _words(e.name)
        score = 3 * len(q & name_words) + len(q & _words(e.doc))
        if e.kind == "function":
            score += 0.5  # prefer callable API over raw constants on ties
        if score >= 1:
            scored.append((score, e.name, e))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [e for _s, _n, e in scored[:k]]


def context_for(query: str, language: str, k: int = 30) -> str:
    """Retrieved reference text for a prompt: the real include lines plus relevant signatures."""
    hits = retrieve(query, language, k)
    if language == "asm":
        head = ['Assemble with RGBDS. INCLUDE "hardware.inc" (gbdev hardware.inc v6) provides these names:']
    else:
        head = ["GBDK-2020 headers that exist: " + ", ".join(f"<{h}>" for h in REAL_C_INCLUDES) + ".",
                "Fixed-width types come from <stdint.h> (uint8_t, int16_t, ...); GBDK has no u8 or s8.",
                "Relevant declarations from the installed headers:"]
    if language != "asm":
        regs = [e.name for e in index() if e.name.endswith("_REG")]
        if regs:
            head.append("Hardware registers are uint8_t variables with a _REG suffix: " + ", ".join(regs) + ".")
    by_header: dict[str, list[str]] = {}
    for e in hits:
        by_header.setdefault(e.header, []).append(e.render())
    body = [f"// {h}\n" + "\n".join(lines) for h, lines in by_header.items()]
    return "\n".join(head) + "\n" + "\n\n".join(body)


def repair_hints(build_log: str, language: str, sources: dict[str, str] | None = None) -> str:
    """Turn common build errors into concrete suggestions using names that really exist."""
    hints = []
    names = [e.name for e in index()]
    code = "\n".join((sources or {}).values())
    for bad in sorted(set(re.findall(r"fatal error: ([\w./-]+\.h): No such file", build_log))):
        close = difflib.get_close_matches(bad, REAL_C_INCLUDES, n=2, cutoff=0.3)
        hints.append(f"Header <{bad}> does not exist. Use " + (" or ".join(f"<{c}>" for c in close) or "<gb/gb.h>") + ".")
    for t in sorted(set(re.findall(r"\b(u8|u16|u32|s8|s16|i8|i16)\b", code))):
        hints.append(f"`{t}` is not a GBDK type: use uint8_t, uint16_t, int8_t or int16_t from <stdint.h>.")
    idents = set(re.findall(r"function '(\w+)' implicit declaration", build_log))
    idents |= set(re.findall(r"[Uu]ndefined identifier '(\w+)'", build_log))
    idents |= {n.lstrip("_") for n in re.findall(r"Undefined Global '(\w+)'", build_log)}
    lines = code.splitlines()
    by_name = {e.name: e for e in index()}
    for ident in sorted(idents):
        if f"{ident}_REG" in by_name:
            hints.append(f"`{ident}` is not defined in C. GBDK names this register `{ident}_REG` (from <gb/hardware.h>).")
            continue
        close = difflib.get_close_matches(ident, names, n=3, cutoff=0.6)
        if close and ident not in close:
            hints.append(f"`{ident}` does not exist. Closest real names: " + ", ".join(close) + ".")
        elif not close:
            hints.append(f"`{ident}` does not exist in GBDK-2020 or your code; define it or use a real API.")
    for lineno in sorted({int(n) for n in re.findall(r":(\d+): error 10[12]: too (?:many|few) parameters", build_log)}):
        src = lines[lineno - 1] if 0 < lineno <= len(lines) else ""
        for call in dict.fromkeys(re.findall(r"\b(\w+)\s*\(", src)):
            e = by_name.get(call)
            if e and e.kind == "function":
                hints.append(f"Line {lineno}: wrong number of arguments. The real signature is `{e.signature}`")
            elif call not in ("if", "while", "for", "switch", "sizeof") and not e:
                close = difflib.get_close_matches(call, [n for n, x in by_name.items() if x.kind == "function"], n=2, cutoff=0.5)
                hints.append(f"Line {lineno}: `{call}` is not a GBDK function." + (f" Did you mean {', '.join(close)}?" if close else ""))
    if language == "asm":
        if re.search(r"Undefined macro `(?:ORG|org)`|\b[Oo][Rr][Gg]\b", build_log):
            hints.append("RGBDS has no ORG: place code in `SECTION \"Name\", ROM0[$addr]` blocks.")
        if re.search(r"Constant must not be negative", build_log):
            hints.append("The header padding went negative: code placed before $150 overlaps the header. Put only "
                         "`nop` and `jp Main` at $100, then `ds $150 - @, 0`, and code in a separate SECTION.")
        if re.search(r"unexpected (hl|de|bc|\()", build_log, re.I):
            hints.append("RGBDS uses square brackets for memory: `ld a, [hl+]`, `ld [de], a`, `ldh a, [rLY]`.")
        if "Invalid character '#'" in build_log:
            hints.append("RGBDS immediates have no #: write `ld a, $80`.")
    return "\n".join(dict.fromkeys(hints))
