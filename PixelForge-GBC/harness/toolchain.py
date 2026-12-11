"""Build a task workspace into a ROM with GBDK-2020 (C) or RGBDS (assembly)."""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

INCLUDE_DIR = Path(__file__).parent / "include"


_CONFIG = Path(__file__).parent / "tools.json"  # written by setup.ps1 / setup.sh


def _tool_root(env: str, default: str) -> Path:
    """Tool location: environment variable, then harness/tools.json, then a default."""
    if os.environ.get(env):
        return Path(os.environ[env]).expanduser()
    if _CONFIG.exists():
        import json

        value = json.loads(_CONFIG.read_text(encoding="utf-8-sig")).get(env)
        if value:
            return Path(value).expanduser()
    return Path(default).expanduser()


GBDK = _tool_root("GBDK_HOME", "~/tools/gbdk")
RGBDS = _tool_root("RGBDS_HOME", "~/tools/rgbds")


@dataclass
class BuildResult:
    ok: bool
    log: str
    rom: Path | None = None
    sym: Path | None = None
    stats: dict = field(default_factory=dict)


def _run(cmd: list[str], cwd: Path, timeout: int = 120) -> tuple[int, str]:
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout + p.stderr)


def build_c(work: Path, cflags: list[str] | None = None) -> BuildResult:
    """Compile every .c file in `work` with lcc into game.gbc (CGB-compatible by default)."""
    sources = sorted(str(p.name) for p in work.glob("*.c"))
    if not sources:
        return BuildResult(False, "no .c files found")
    flags = cflags if cflags is not None else ["-Wm-yc"]
    cmd = [str(GBDK / "bin" / "lcc"), *flags, "-Wm-yS", "-Wl-j", "-o", "game.gbc", *sources]
    code, log = _run(cmd, work)
    rom, sym = work / "game.gbc", work / "game.sym"
    ok = code == 0 and rom.exists()
    return BuildResult(ok, f"$ {' '.join(cmd)}\n{log}", rom if ok else None, sym if sym.exists() else None)


def build_asm(work: Path, fix_flags: list[str] | None = None) -> BuildResult:
    """Assemble every .asm file, link, and fix the header (CGB-compatible by default)."""
    sources = sorted(p.name for p in work.glob("*.asm"))
    if not sources:
        return BuildResult(False, "no .asm files found")
    shutil.copy(INCLUDE_DIR / "hardware.inc", work / "hardware.inc")
    logs, objs = [], []
    for src in sources:
        obj = src[:-4] + ".o"
        cmd = [str(RGBDS / "rgbasm"), "-I", ".", "-o", obj, src]
        code, log = _run(cmd, work)
        logs.append(f"$ {' '.join(cmd)}\n{log}")
        if code != 0:
            return BuildResult(False, "\n".join(logs))
        objs.append(obj)
    cmd = [str(RGBDS / "rgblink"), "-n", "game.sym", "-m", "game.map", "-o", "game.gbc", *objs]
    code, log = _run(cmd, work)
    logs.append(f"$ {' '.join(cmd)}\n{log}")
    if code != 0:
        return BuildResult(False, "\n".join(logs))
    flags = fix_flags if fix_flags is not None else ["-v", "-C", "-p", "0xFF"]
    cmd = [str(RGBDS / "rgbfix"), *flags, "game.gbc"]
    code, log = _run(cmd, work)
    logs.append(f"$ {' '.join(cmd)}\n{log}")
    rom = work / "game.gbc"
    ok = code == 0 and rom.exists()
    return BuildResult(ok, "\n".join(logs), rom if ok else None, work / "game.sym")


def build(work: Path, language: str, flags: list[str] | None = None) -> BuildResult:
    if language == "c":
        return build_c(work, flags)
    if language == "asm":
        return build_asm(work, flags)
    raise ValueError(f"unknown language {language!r}")
