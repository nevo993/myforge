#!/usr/bin/env bash
# Run inside the Vast.ai container after cloning MyForge.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
APP="$PWD"
export PATH="$HOME/.local/bin:$PATH"
export UV_LINK_MODE=copy
export MPLBACKEND=Agg
export VENV_DIR="$APP/venv"
export PYTHON="$VENV_DIR/bin/python"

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

# The public-facing UI and API both require authentication.  If no private
# FORGE_AUTH variable was provided, generate a unique password for this instance.
AUTH_FILE="$HOME/.config/myforge/forge-auth"
if [[ -n "${FORGE_AUTH:-}" ]]; then
    AUTH="$FORGE_AUTH"
else
    if [[ ! -s "$AUTH_FILE" ]]; then
        (umask 077; mkdir -p "$(dirname "$AUTH_FILE")"; "$PYTHON" -c 'import secrets; print("myforge:" + secrets.token_urlsafe(24))' > "$AUTH_FILE")
    fi
    AUTH="$(<"$AUTH_FILE")"
    echo "[MyForge] Generated instance credentials are stored in $AUTH_FILE"
fi
if [[ "$AUTH" != *:* || -z "${AUTH%%:*}" || -z "${AUTH#*:}" ]]; then
    echo "[MyForge] FORGE_AUTH must have the format username:password." >&2
    exit 1
fi

echo "[MyForge] Starting Forge on port ${FORGE_PORT:-7860}"
exec bash webui.sh \
    --uv \
    --listen \
    --port "${FORGE_PORT:-7860}" \
    --api \
    --gradio-auth "$AUTH" \
    --api-auth "$AUTH" \
    --cuda-malloc \
    "$@"
