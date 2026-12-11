#!/usr/bin/env bash
# Set up the RX 6950 XT training box: Linux + ROCm, PyTorch (ROCm), bitsandbytes, PEFT, llama.cpp.
#
#   cd PixelForge-GBC
#   ./setup.sh                      # GBDK, RGBDS, PyBoy: the harness, needed by distill.py
#   ./training/setup_rocm.sh        # this script
#   source training/env.sh          # every new shell, before training
#
# Needs: Ubuntu 22.04/24.04 (or similar) with the amdgpu driver and ROCm installed
# (https://rocm.docs.amd.com, "Install AMD ROCm"), the user in the render and video groups,
# Python 3.10-3.13, git, cmake, a C++ compiler. About 60 GB free disk for the 9B base model,
# the merged model and the GGUF files.
#
# Options (environment variables):
#   TORCH_INDEX=https://download.pytorch.org/whl/rocm7.2   PyTorch ROCm wheel index to use
#   BNB_FROM_SOURCE=1    build bitsandbytes for gfx1030 from source instead of trying wheels first
#   LLAMA_HIP=1          also build llama.cpp's GPU (HIP) server, to run the teacher model with llama-server
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
VENV="$HERE/.venv"
TOOLS="$HERE/.tools"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/rocm7.2}"
ARCH="gfx1030"   # RX 6950 XT (Navi 21, RDNA2)

say() { printf '\n== %s\n' "$*"; }
die() { printf '\nERROR: %s\n' "$*" >&2; exit 1; }

say "Checking the system"
[[ "$(uname -s)" == Linux ]] || die "ROCm training needs Linux (native or a dual-boot). On Windows, use WSL2 only if AMD lists your driver as supported."
command -v rocminfo >/dev/null || die "rocminfo not found: install ROCm first (https://rocm.docs.amd.com)"
if ! rocminfo 2>/dev/null | grep -q "$ARCH"; then
  rocminfo 2>/dev/null | grep -E "^\s+Name:\s+gfx" || true
  die "no $ARCH GPU visible to ROCm. Check the driver, and that $USER is in the 'render' and 'video' groups (then log out and in)."
fi
ROCM_VER="$(cat /opt/rocm/.info/version 2>/dev/null || amd-smi version 2>/dev/null | grep -oE 'ROCm version: [0-9.]+' | cut -d' ' -f3 || echo unknown)"
echo "GPU $ARCH found, ROCm $ROCM_VER"
PY="$(command -v python3.12 || command -v python3.11 || command -v python3.13 || command -v python3.10 || true)"
[[ -n "$PY" ]] || die "need Python 3.10-3.13"
for t in git cmake g++; do command -v $t >/dev/null || die "$t not found (sudo apt install git cmake build-essential)"; done

say "Python environment ($VENV)"
[[ -d "$VENV" ]] || "$PY" -m venv "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install -q --upgrade pip uv

say "PyTorch for ROCm from $TORCH_INDEX"
uv pip install -q --upgrade "torch<2.15" --index-url "$TORCH_INDEX"
python - <<'EOF'
import torch
assert torch.version.hip, f"torch {torch.__version__} is not a ROCm build"
assert torch.cuda.is_available(), "torch cannot see the GPU"
print(f"torch {torch.__version__}, HIP {torch.version.hip}, {torch.cuda.get_device_name(0)}")
EOF
uv pip freeze | grep -E '^(torch|torchvision|torchaudio|triton|pytorch-triton-rocm)==' > "$HERE/.torch-pins.txt" || true

say "Training libraries"
uv pip install -q --overrides "$HERE/.torch-pins.txt" -r "$HERE/requirements-train.txt"
uv pip install -q --overrides "$HERE/.torch-pins.txt" -r "$ROOT/requirements.txt"

bnb_ok() { python "$HERE/check_gpu.py" --bnb-only >/dev/null 2>&1; }
build_bnb() {
  say "Building bitsandbytes for $ARCH from source"
  rm -rf "$TOOLS/bitsandbytes"
  git clone -q --depth 1 https://github.com/bitsandbytes-foundation/bitsandbytes.git "$TOOLS/bitsandbytes"
  ( cd "$TOOLS/bitsandbytes" && cmake -DCOMPUTE_BACKEND=hip -DBNB_ROCM_ARCH="$ARCH" -S . >/dev/null && make -j"$(nproc)" >/dev/null )
  uv pip install -q --overrides "$HERE/.torch-pins.txt" "$TOOLS/bitsandbytes"
  # The library is named after the system ROCm version; point bitsandbytes at it if torch's HIP differs.
  local lib; lib="$(ls "$TOOLS"/bitsandbytes/bitsandbytes/libbitsandbytes_rocm*.so 2>/dev/null | head -1 || true)"
  if [[ -n "$lib" ]]; then
    BNB_ROCM_VERSION="$(basename "$lib" .so | sed 's/libbitsandbytes_rocm//')"
    export BNB_ROCM_VERSION
  fi
}

mkdir -p "$TOOLS"
BNB_ROCM_VERSION=""
if [[ "${BNB_FROM_SOURCE:-0}" != 1 ]]; then
  say "bitsandbytes (PyPI wheel)"
  uv pip install -q --overrides "$HERE/.torch-pins.txt" "bitsandbytes>=0.49"
  if ! bnb_ok; then
    echo "The PyPI wheel has no $ARCH kernels for this ROCm/torch combination (gfx1030 is only in the ROCm 7.14 builds)."
    build_bnb
  fi
else
  build_bnb
fi
bnb_ok || die "bitsandbytes 4-bit still fails on $ARCH. Run: python training/check_gpu.py  (full error). Fallback: train the 4B with --quant none (fits 16 GB in bf16)."

say "llama.cpp (GGUF convert + quantize)"
if [[ ! -d "$TOOLS/llama.cpp" ]]; then
  git clone -q --depth 1 https://github.com/ggml-org/llama.cpp "$TOOLS/llama.cpp"
fi
uv pip install -q --overrides "$HERE/.torch-pins.txt" -r "$TOOLS/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt" || \
  uv pip install -q --overrides "$HERE/.torch-pins.txt" gguf sentencepiece protobuf
LLAMA_FLAGS=(-DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF)
TARGETS=(llama-quantize)
if [[ "${LLAMA_HIP:-0}" == 1 ]]; then
  LLAMA_FLAGS+=(-DGGML_HIP=ON -DAMDGPU_TARGETS="$ARCH")
  TARGETS+=(llama-server)
fi
( cd "$TOOLS/llama.cpp" && cmake -B build "${LLAMA_FLAGS[@]}" >/dev/null && cmake --build build -j"$(nproc)" --target "${TARGETS[@]}" >/dev/null )

say "Writing $HERE/env.sh"
cat > "$HERE/env.sh" <<EOF
# source this before training: source training/env.sh
source "$VENV/bin/activate"
export LLAMA_CPP="$TOOLS/llama.cpp"
export HF_HUB_DISABLE_XET=1            # avoids Hugging Face download stalls seen on AMD setups
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
${BNB_ROCM_VERSION:+export BNB_ROCM_VERSION=$BNB_ROCM_VERSION}
cd "$ROOT"
EOF

say "Final check"
# shellcheck disable=SC1091
source "$HERE/env.sh"
python "$HERE/check_gpu.py"
echo
echo "Done. Next:  source training/env.sh  then follow training/README.md"
