#!/usr/bin/env bash
# SAC training / MuJoCo simulation environment, managed by uv (Linux, macOS, Jetson).
# Installs uv if missing; uv downloads Python 3.10 and every package into <repository>/.venv
# (uv.lock pins the versions when present). Nothing is installed into the system Python.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

if ! command -v uv >/dev/null 2>&1; then
  echo "[setup] installing uv"
  if command -v curl >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
  elif command -v wget >/dev/null 2>&1; then
    wget -qO- https://astral.sh/uv/install.sh | sh
  else
    echo "curl or wget is required to install uv (Ubuntu: sudo apt-get install -y curl)" >&2
    exit 1
  fi
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi
uv --version

# OpenCV and MuJoCo offscreen rendering need the system GL/EGL libraries.
# Desktop Linux already has them; minimal servers and containers may not.
if [[ "$(uname -s)" == Linux ]] && command -v ldconfig >/dev/null 2>&1; then
  missing=()
  ldconfig -p | grep -q 'libGL.so.1'          || missing+=(libgl1)
  ldconfig -p | grep -q 'libEGL.so.1'         || missing+=(libegl1)
  ldconfig -p | grep -q 'libgthread-2.0.so.0' || missing+=(libglib2.0-0)
  # EGL needs a vendor driver: NVIDIA (Jetson, NVIDIA PCs) or Mesa (software/Intel/AMD)
  ldconfig -p | grep -q 'libEGL_nvidia\|libEGL_mesa' || missing+=(libegl-mesa0 libgl1-mesa-dri)
  if (( ${#missing[@]} )); then
    if command -v apt-get >/dev/null 2>&1; then
      echo "[setup] installing system libraries: ${missing[*]}"
      SUDO=""; [[ "$(id -u)" == 0 ]] || SUDO="sudo"
      $SUDO apt-get update -qq && $SUDO apt-get install -y -qq "${missing[@]}"
    else
      echo "[setup] warning: missing ${missing[*]} (install them with your package manager)" >&2
    fi
  fi
fi

cd "$ROOT"
echo "[setup] uv sync (Python 3.10 + packages -> $ROOT/.venv)"
if [[ -f uv.lock ]]; then uv sync --locked; else uv sync; fi
uv run python scripts/check_sac_env.py
echo
echo "Done. From the repository root: uv run python -m week12_sac.<module> ..."
