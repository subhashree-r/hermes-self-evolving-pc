#!/usr/bin/env bash
# One-time setup: install deps, download TBLite tasks, build frontend
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"
cd "$ROOT"

echo "=== Hermis Local Agent — Setup ==="

# 1. Python environment
if ! command -v uv &>/dev/null; then
  echo "[1/4] Installing uv..."
  pip install uv -q
fi

echo "[1/4] Installing Python dependencies..."
uv pip install -e ".[dev]" --quiet || pip install -e . -q

# 2. Docker check + aarch64 QEMU setup
echo "[2/4] Checking Docker..."
if ! docker info &>/dev/null; then
  echo "ERROR: Docker daemon not running. Please start Docker."
  exit 1
fi

ARCH="$(uname -m)"
if [[ "$ARCH" == "aarch64" || "$ARCH" == "arm64" ]]; then
  echo "      Detected aarch64 host (DGX Spark / Grace CPU)"
  echo "      TBLite images are linux/amd64 — installing QEMU binfmt for x86 emulation..."
  # This registers QEMU as the handler for amd64 ELF binaries in the kernel.
  # Requires privileged Docker; harmless if already installed.
  docker run --privileged --rm tonistiigi/binfmt --install amd64 2>/dev/null || true
  # Verify QEMU can actually run an x86 image
  if docker run --rm --platform linux/amd64 busybox uname -m 2>/dev/null | grep -q x86_64; then
    echo "      QEMU amd64 emulation: OK"
  else
    echo "WARNING: QEMU x86 emulation test failed. TBLite tasks may not run correctly."
    echo "         Try: docker run --privileged --rm tonistiigi/binfmt --install all"
  fi
else
  echo "      Host arch: $ARCH (native x86 — no emulation needed)"
fi
docker pull ubuntu:22.04 -q
echo "      Docker OK"

# 3. Download TBLite tasks + create split
echo "[3/4] Downloading TBLite tasks from HuggingFace..."
python -m benchmark.tblite_loader

# 4. Build React frontend
echo "[4/4] Building dashboard frontend..."
cd dashboard/frontend
if ! command -v node &>/dev/null; then
  echo "WARNING: node not found — skipping frontend build"
else
  npm install --silent
  npm run build --silent
  echo "      Frontend built → dashboard/frontend/dist/"
fi
cd "$ROOT"

echo ""
echo "=== Setup complete! ==="
echo ""
echo "Next steps:"
echo "  1. Start vLLM:     python -m training.vllm_manager  (or it auto-starts)"
echo "  2. Run baseline:   python orchestrator.py baseline"
echo "  3. Run dashboard:  python -m dashboard.server"
echo "  4. Run training:   python orchestrator.py run"
echo ""
echo "Or use the demo script:"
echo "  bash scripts/run_demo.sh"
