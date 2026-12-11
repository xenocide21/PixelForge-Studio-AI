#!/usr/bin/env bash
# PixelForge GBC Stage 0 setup for Linux (x86_64). Usage: ./setup.sh [tools_dir]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
tools="${1:-$HOME/.local/share/pixelforge/tools}"
mkdir -p "$tools/gbdk" "$tools/rgbds"
[ -x "$tools/gbdk/bin/lcc" ] || curl -sSL https://github.com/gbdk-2020/gbdk-2020/releases/latest/download/gbdk-linux64.tar.gz | tar -xz -C "$tools/gbdk" --strip-components=1
[ -x "$tools/rgbds/rgbasm" ] || curl -sSL https://github.com/gbdev/rgbds/releases/latest/download/rgbds-linux-x86_64.tar.xz | tar -xJ -C "$tools/rgbds"
printf '{"GBDK_HOME": "%s", "RGBDS_HOME": "%s"}\n' "$tools/gbdk" "$tools/rgbds" > "$here/harness/tools.json"
[ -d "$here/.venv" ] || python3 -m venv "$here/.venv"
"$here/.venv/bin/pip" install -q -r "$here/requirements.txt"
cd "$here" && "$here/.venv/bin/python" -m harness.evaluate tasks
