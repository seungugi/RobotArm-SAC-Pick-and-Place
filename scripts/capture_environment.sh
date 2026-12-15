#!/usr/bin/env bash
# Read-only environment inventory; run inside the intended activated venv and ROS setup.
set -eo pipefail
if [[ $# != 1 ]]; then echo 'Usage: bash scripts/capture_environment.sh OUTPUT_DIR' >&2; exit 2; fi
OUT="$1"
mkdir -p "$OUT"
PY="$(command -v python3)"
{
  "$PY" -VV
  "$PY" -c 'import sys, platform; print(sys.executable); print(platform.platform()); print(sys.prefix); print(sys.base_prefix)'
  uname -m
  cat /etc/os-release
  echo "ROS_DISTRO=${ROS_DISTRO:-unset}"
  echo "RMW_IMPLEMENTATION=${RMW_IMPLEMENTATION:-default}"
  if command -v uv >/dev/null; then uv --version; fi
  if [[ -r /etc/nv_tegra_release ]]; then cat /etc/nv_tegra_release; fi
  if command -v nvcc >/dev/null; then nvcc --version; fi
} > "$OUT/system.txt"
if command -v dpkg-query >/dev/null; then dpkg-query -W -f='${Package}\t${Version}\t${Architecture}\n' > "$OUT/apt-packages.tsv"; fi
# Use importlib metadata as ROS/Jetson venvs may not have pip. Keep source locations for system provenance.
"$PY" - "$OUT" <<'PY'
import importlib.metadata as md
import json, sys
from pathlib import Path
out=Path(sys.argv[1]); rows=[]
for d in md.distributions():
    name=d.metadata.get('Name')
    if name:
        rows.append({'name':name,'version':d.version,'location':str(d.locate_file(''))})
rows.sort(key=lambda r:(r['name'].lower(),r['location']))
(out/'python-packages.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
PY
if command -v uv >/dev/null; then uv pip freeze --python "$PY" > "$OUT/python-freeze.txt"; elif "$PY" -m pip --version >/dev/null 2>&1; then "$PY" -m pip freeze > "$OUT/python-freeze.txt"; fi
# Inventory is not an installable lock: never pip-install Jetson's system packages from it.
echo "Inventory saved: $OUT (not an installable lock)"
