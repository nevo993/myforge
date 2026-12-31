#!/usr/bin/env bash
set -e

APP="/notebooks/sd-webui-forge-neo"

# Stop only the old AWQ-specific Tailscale process if an earlier package left
# it running. Tailscale is no longer installed, started or used by this script.
AWQ_OLD_TS_PID="/notebooks/.tailscale-awq/tailscaled.pid"
if [[ -f "$AWQ_OLD_TS_PID" ]]; then
    AWQ_OLD_TS_PROCESS="$(<"$AWQ_OLD_TS_PID")"
    if [[ "$AWQ_OLD_TS_PROCESS" =~ ^[0-9]+$ ]] && kill -0 "$AWQ_OLD_TS_PROCESS" 2>/dev/null; then
        kill "$AWQ_OLD_TS_PROCESS" 2>/dev/null || true
    fi
fi

export PATH="/notebooks/.local/bin:$APP/venv/bin:$PATH"
export UV_PYTHON_INSTALL_DIR="/notebooks/.uv-python"
export UV_CACHE_DIR="/notebooks/.uv-cache"
export UV_LINK_MODE=copy
export MPLBACKEND=Agg

cd "$APP"

source "$APP/venv/bin/activate"

echo "=== UV ==="
command -v uv
uv --version

echo "=== PYTHON ==="
command -v python
python --version

echo "=== TORCH / CUDA / SAGE ==="
python - <<'PY'
import torch
import sageattention

print("Torch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable")

print("GPU:", torch.cuda.get_device_name(0))
print("SageAttention:", sageattention.__file__)
PY

echo "=== STARTING FORGE NEO — Maszyna 1 ==="

exec "$APP/venv/bin/python" "$APP/launch.py" \
    --uv \
    --share \
    --skip-version-check \
    --cuda-malloc \
    --enable-insecure-extension-access
