#!/usr/bin/env bash
# MyForge Vast.ai launcher: GPU allocator, extension dependencies and Share.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
APP="$PWD"
export PATH="$HOME/.local/bin:$PATH"
export UV_LINK_MODE=copy
export MPLBACKEND=Agg
export VENV_DIR="$APP/venv"
export PYTHON="$VENV_DIR/bin/python"

# Configure both aliases before any Python process can import torch. Forge's
# --cuda-malloc must agree with the allocator PyTorch selects at import time.
export PYTORCH_ALLOC_CONF=backend:cudaMallocAsync
export PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync

if ! command -v uv >/dev/null 2>&1; then
    echo "[MyForge] Installing uv..."
    curl --fail --silent --show-error --location --retry 3 https://astral.sh/uv/install.sh | sh
fi
if ! command -v uv >/dev/null 2>&1; then
    echo "[MyForge] uv is unavailable after installation." >&2
    exit 1
fi
if [[ ! -x "$PYTHON" ]]; then
    echo "[MyForge] Creating Python 3.13 virtual environment..."
    uv venv --python 3.13 --seed "$VENV_DIR"
fi

# Keep the upstream Forge requirements.txt intact. Supplement it with the
# dependencies that were missing when Infinite Image Browsing loaded on Vast.
echo "[MyForge] Checking bundled extension dependencies..."
uv pip install --python "$PYTHON" -r "$APP/requirements-myforge.txt"

# Secure UI and API access. Set FORGE_AUTH privately on Vast to use a chosen
# username/password; otherwise generate random per-instance login credentials.
AUTH_FILE="$HOME/.config/myforge/forge-auth"
if [[ -n "${FORGE_AUTH:-}" ]]; then
    AUTH="$FORGE_AUTH"
else
    if [[ ! -s "$AUTH_FILE" ]]; then
        (umask 077; mkdir -p "$(dirname "$AUTH_FILE")"; "$PYTHON" -c 'import secrets; print("myforge:" + secrets.token_urlsafe(24))' > "$AUTH_FILE")
    fi
    AUTH="$(<"$AUTH_FILE")"
    echo "[MyForge] Instance credentials are stored in $AUTH_FILE"
fi
if [[ "$AUTH" != *:* || -z "${AUTH%%:*}" || -z "${AUTH#*:}" ]]; then
    echo "[MyForge] FORGE_AUTH must have the format username:password." >&2
    exit 1
fi

# PyTorch SDPA is the measured winner on the tested RTX 3090. Explicitly
# disable higher-priority installed alternatives so previous environments
# cannot silently select them. Optional overrides support controlled tests.
ATTENTION="${MYFORGE_ATTENTION:-pytorch}"
case "$ATTENTION" in
    pytorch) ATTENTION_ARGS=(--disable-xformers --disable-sage --disable-flash) ;;
    xformers) ATTENTION_ARGS=(--xformers --disable-sage --disable-flash) ;;
    flash) ATTENTION_ARGS=(--flash --disable-sage --disable-xformers) ;;
    sage) ATTENTION_ARGS=(--sage --disable-flash --disable-xformers) ;;
    *) echo "[MyForge] Invalid MYFORGE_ATTENTION: $ATTENTION (pytorch, xformers, flash, sage)." >&2; exit 1 ;;
esac

# Share is enabled by default because the user wants a Gradio URL after every
# deploy. FORGE_SHARE=0 keeps only the authenticated local/Vast Portal endpoint.
SHARE_ARGS=()
case "${FORGE_SHARE:-1}" in
    1|true|yes) SHARE_ARGS=(--share) ;;
    0|false|no) ;;
    *) echo "[MyForge] FORGE_SHARE must be 1 or 0." >&2; exit 1 ;;
esac

echo "[MyForge] Starting Forge on port ${FORGE_PORT:-7860}; attention=$ATTENTION; share=${FORGE_SHARE:-1}"

# The upstream launcher prints its full CLI, including Gradio and API passwords.
# Hide that one known line without filtering the public URL or other diagnostics.
# This protects the observed log leak without overwriting upstream launch_utils.py.
exec > >(sed -u '/Launching Web UI with arguments:/c\[MyForge] Launching Web UI (arguments hidden to protect credentials).') 2>&1

exec bash webui.sh \
    --uv \
    --listen \
    --port "${FORGE_PORT:-7860}" \
    --api \
    --gradio-auth "$AUTH" \
    --api-auth "$AUTH" \
    --cuda-malloc \
    "${SHARE_ARGS[@]}" \
    "${ATTENTION_ARGS[@]}" \
    "$@"
