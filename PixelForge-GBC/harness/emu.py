"""Run a ROM headless in PyBoy (CGB mode), drive input, and evaluate checks.

A test is a list of steps. Frame counts start when the boot ROM hands over to
the cartridge at $0100, so tests do not depend on boot animation length.
"""
from __future__ import annotations

import io
import os
import warnings
from dataclasses import dataclass, field
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("PYSDL2_DLL_PATH", "")
from pyboy import PyBoy  # noqa: E402

REGISTERS = {
    "P1": 0xFF00, "DIV": 0xFF04, "TIMA": 0xFF05, "TMA": 0xFF06, "TAC": 0xFF07, "IF": 0xFF0F,
    "NR10": 0xFF10, "NR11": 0xFF11, "NR12": 0xFF12, "NR13": 0xFF13, "NR14": 0xFF14,
    "NR21": 0xFF16, "NR22": 0xFF17, "NR23": 0xFF18, "NR24": 0xFF19,
    "NR30": 0xFF1A, "NR32": 0xFF1C, "NR41": 0xFF20, "NR42": 0xFF21, "NR43": 0xFF22, "NR44": 0xFF23,
    "NR50": 0xFF24, "NR51": 0xFF25, "NR52": 0xFF26,
    "LCDC": 0xFF40, "STAT": 0xFF41, "SCY": 0xFF42, "SCX": 0xFF43, "LY": 0xFF44, "LYC": 0xFF45,
    "WY": 0xFF4A, "WX": 0xFF4B, "KEY1": 0xFF4D, "VBK": 0xFF4F, "SVBK": 0xFF70, "IE": 0xFFFF,
}

BOOT_HANDOFF_TIMEOUT = 600  # frames


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str


@dataclass
class RunResult:
    ok: bool  # emulator ran all steps without crashing
    checks: list[CheckResult] = field(default_factory=list)
    error: str = ""
    frames: int = 0

    @property
    def passed(self) -> int:
        return sum(c.passed for c in self.checks)

    @property
    def total(self) -> int:
        return len(self.checks)


def _rgb555_to_888(c: list[int]) -> tuple[int, int, int]:
    return tuple(int(v) * 8 for v in c)  # PyBoy maps 5-bit channels as c * 8


def _close(a, b, tol) -> bool:
    return abs(int(a) - int(b)) <= tol


class Runner:
    def __init__(self, rom: Path, sym: Path | None = None):
        kwargs = dict(window="null", cgb=True, sound_emulated=True, sound_volume=0)
        if sym and Path(sym).exists():
            kwargs["symbols"] = str(sym)
        self.rom = Path(rom)
        self.pb = PyBoy(str(rom), ram_file=io.BytesIO(), **kwargs)
        self.snapshots: dict[str, dict[str, tuple[dict, int]]] = {}
        self.frames = 0

    # ---- lifecycle -------------------------------------------------------
    def boot(self) -> None:
        hit: list[int] = []
        self.pb.hook_register(0, 0x0100, lambda _ctx: hit.append(1), None)
        for _ in range(BOOT_HANDOFF_TIMEOUT):
            self.pb.tick(1, False)
            if hit:
                break
        self.pb.hook_deregister(0, 0x0100)
        if not hit:
            raise RuntimeError("boot ROM never handed over to the cartridge")

    def tick(self, n: int) -> None:
        if n > 0:
            self.pb.tick(n, True)
            self.frames += n

    def stop(self) -> None:
        self.pb.stop(save=False)

    # ---- helpers ---------------------------------------------------------
    def addr_of(self, name: str) -> int:
        for candidate in (name, "_" + name):
            try:
                _bank, addr = self.pb.symbol_lookup(candidate)
                return addr
            except ValueError:
                continue
        raise KeyError(f"symbol {name!r} not found (is it a global, non-static variable?)")

    def read(self, addr: int, size: int = 1) -> int:
        return sum(self.pb.memory[addr + i] << (8 * i) for i in range(size))

    def value_of(self, spec: dict) -> int:
        size = int(spec.get("size", 1))
        if "symbol" in spec:
            return self.read(self.addr_of(spec["symbol"]), size)
        if "register" in spec:
            return self.read(REGISTERS[spec["register"].upper()])
        return self.read(int(spec["addr"]), size)

    # ---- steps -----------------------------------------------------------
    def step(self, s: dict) -> CheckResult | None:
        op = s["op"]
        if op == "wait":
            self.tick(int(s["frames"]))
        elif op == "press":  # hold a button for N frames, then release
            self.pb.button_press(s["button"])
            self.tick(int(s.get("frames", 1)))
            self.pb.button_release(s["button"])
            self.tick(int(s.get("after", 1)))
        elif op == "tap":  # press and release several times
            for _ in range(int(s.get("times", 1))):
                self.pb.button_press(s["button"])
                self.tick(int(s.get("hold", 4)))
                self.pb.button_release(s["button"])
                self.tick(int(s.get("gap", 4)))
        elif op == "snapshot":
            self.snapshots[s["name"]] = {k: (v, self.value_of(v)) for k, v in s["values"].items()}
        elif op == "check":
            return self.check(s)
        else:
            raise ValueError(f"unknown step op {op!r}")
        return None

    # ---- checks ----------------------------------------------------------
    def check(self, c: dict) -> CheckResult:
        kind = c["kind"]
        label = c.get("label", kind)
        try:
            ok, detail = getattr(self, f"_check_{kind}")(c)
        except Exception as e:  # a broken ROM should fail the check, not the harness
            ok, detail = False, f"{type(e).__name__}: {e}"
        return CheckResult(label, ok, detail)

    def _check_header(self, c):
        rom = self.rom.read_bytes()
        cgb, cart, rom_size, ram_size = rom[0x143], rom[0x147], rom[0x148], rom[0x149]
        problems = []
        if c.get("cgb") == "compatible" and cgb not in (0x80, 0xC0):
            problems.append(f"CGB flag ${cgb:02X} is not $80/$C0")
        if c.get("cgb") == "only" and cgb != 0xC0:
            problems.append(f"CGB flag ${cgb:02X} is not $C0")
        if "cart_types" in c and cart not in c["cart_types"]:
            problems.append(f"cartridge type ${cart:02X} not in {[hex(x) for x in c['cart_types']]}")
        if "min_rom_kb" in c and (32 << rom_size) < c["min_rom_kb"]:
            problems.append(f"ROM size {32 << rom_size} KiB < {c['min_rom_kb']} KiB")
        if c.get("needs_ram") and ram_size == 0:
            problems.append("header declares no cartridge RAM")
        return not problems, "; ".join(problems) or f"cgb=${cgb:02X} cart=${cart:02X} rom={32 << rom_size}KiB ram_code={ram_size}"

    def _check_rom_bytes(self, c):
        rom, bank, needle = self.rom.read_bytes(), int(c["bank"]), bytes(c["bytes"])
        start = bank * 0x4000
        found = rom.find(needle, start, start + 0x4000) != -1
        where = [i // 0x4000 for i in range(len(rom)) if rom.startswith(needle, i)]
        return found, f"byte pattern found in banks {sorted(set(where))}, expected bank {bank}"

    def _check_value(self, c):
        v = self.value_of(c)
        if "mask" in c:
            v &= int(c["mask"])
        if "equals" in c:
            ok = _close(v, c["equals"], int(c.get("tol", 0)))
            return ok, f"value={v} expected={c['equals']}±{c.get('tol', 0)}"
        lo, hi = c.get("min", -1 << 31), c.get("max", 1 << 31)
        return lo <= v <= hi, f"value={v} expected in [{lo}, {hi}]"

    def _check_delta(self, c):
        spec, before = self.snapshots[c["since"]][c["key"]]
        now = self.value_of(spec)
        d = now - before
        if c.get("wrap8"):
            d = (d + 256) % 256
        lo, hi = c.get("min", -1 << 31), c.get("max", 1 << 31)
        return lo <= d <= hi, f"delta={d} (from {before} to {now}) expected in [{lo}, {hi}]"

    def _check_sprite(self, c):
        s = self.pb.get_sprite(int(c["index"]))
        tol = int(c.get("tol", 0))
        fields = {
            "x": s.x, "y": s.y, "tile": s.tile_identifier % 384,  # PyBoy adds 384 for VRAM bank 1
            "on_screen": s.on_screen,
            "x_flip": s.attr_x_flip, "y_flip": s.attr_y_flip,
            "cgb_palette": s.attr_palette_number, "cgb_bank": s.attr_cgb_bank_number,
        }
        bad = []
        for k, v in fields.items():
            if k not in c:
                continue
            exp = c[k]
            ok = _close(v, exp, tol) if k in ("x", "y") else v == exp
            if not ok:
                bad.append(f"{k}={v} expected {exp}")
        got = ", ".join(f"{k}={v}" for k, v in fields.items() if k in c)
        return not bad, "; ".join(bad) or got

    def _check_sprites_visible(self, c):
        n = sum(self.pb.get_sprite(i).on_screen for i in range(40))
        lo, hi = c.get("min", 0), c.get("max", 40)
        return lo <= n <= hi, f"{n} sprites on screen, expected in [{lo}, {hi}]"

    def _check_pixel(self, c):
        img = self.pb.screen.ndarray
        r, g, b = (int(v) for v in img[int(c["y"]), int(c["x"])][:3])
        er, eg, eb = _rgb555_to_888(c["rgb555"])
        tol = int(c.get("tol", 8))
        ok = _close(r, er, tol) and _close(g, eg, tol) and _close(b, eb, tol)
        return ok, f"pixel ({c['x']},{c['y']}) = rgb({r},{g},{b}) expected rgb({er},{eg},{eb})"

    def _check_region(self, c):
        img = self.pb.screen.ndarray
        x0, y0, x1, y1 = c["box"]
        er, eg, eb = _rgb555_to_888(c["rgb555"])
        tol = int(c.get("tol", 8))
        region = img[y0:y1, x0:x1, :3].astype(int)
        match = ((abs(region[..., 0] - er) <= tol) & (abs(region[..., 1] - eg) <= tol) & (abs(region[..., 2] - eb) <= tol))
        frac = float(match.mean())
        need = float(c.get("fraction", 1.0))
        return frac >= need, f"{frac:.0%} of box {c['box']} matches rgb555{tuple(c['rgb555'])}, need {need:.0%}"

    def _check_screen_colors(self, c):
        img = self.pb.screen.ndarray[..., :3].reshape(-1, 3)
        n = len({tuple(p) for p in img.tolist()})
        lo, hi = c.get("min", 1), c.get("max", 1 << 15)
        return lo <= n <= hi, f"{n} distinct colours on screen, expected in [{lo}, {hi}]"

    def _check_tile_bytes(self, c):
        bank, idx = int(c.get("bank", 0)), int(c["index"])
        base = 0x8000 + 16 * idx
        got = self.pb.memory[bank, base:base + 16]
        if "bytes" in c:
            return got == list(c["bytes"]), f"tile {idx} bank {bank} = {got}"
        return any(got), f"tile {idx} bank {bank} = {got} (expected non-empty)"

    def _check_bg_map(self, c):
        lcdc = self.pb.memory[0xFF40]
        base = 0x9C00 if (c.get("map") == "window" and lcdc & 0x40) or (c.get("map", "bg") == "bg" and lcdc & 0x08) else 0x9800
        addr = base + 32 * int(c["y"]) + int(c["x"])
        bad = []
        if "tile" in c and self.pb.memory[0, addr] != c["tile"]:
            bad.append(f"tile={self.pb.memory[0, addr]} expected {c['tile']}")
        attr = self.pb.memory[1, addr]
        if "palette" in c and (attr & 7) != c["palette"]:
            bad.append(f"palette={attr & 7} expected {c['palette']}")
        return not bad, "; ".join(bad) or f"map ${addr:04X}: tile={self.pb.memory[0, addr]} attr=${attr:02X}"


def run_steps(rom: Path, sym: Path | None, steps: list[dict]) -> RunResult:
    try:
        runner = Runner(rom, sym)
    except Exception as e:
        return RunResult(False, error=f"could not load ROM: {e}")
    result = RunResult(True)
    try:
        runner.boot()
        for s in steps:
            r = runner.step(s)
            if r is not None:
                result.checks.append(r)
    except Exception as e:
        result.ok = False
        result.error = f"{type(e).__name__}: {e}"
    finally:
        result.frames = runner.frames
        try:
            runner.stop()
        except Exception:
            pass
    return result
