#!/usr/bin/env bash
# Paste this entire script into the Vast.ai template On-start Script field.
set -euo pipefail

APP="${FORGE_APP_DIR:-/workspace/myforge}"
LOG_DIR="${FORGE_LOG_DIR:-/var/log/portal}"
mkdir -p "$(dirname "$APP")" "$LOG_DIR"
exec >> "$LOG_DIR/myforge-bootstrap.log" 2>&1

echo "[MyForge] Bootstrap started: $(date -Is)"
if [[ -d "$APP/.git" ]]; then
    git -C "$APP" pull --ff-only origin main
else
    git clone --single-branch --branch main https://github.com/nevo993/myforge.git "$APP"
fi

cd "$APP"
if [[ ! -f vast-start.sh || ! -f requirements-myforge.txt ]]; then
    echo "[MyForge] The updated MyForge patch is missing. Push the ZIP changes first." >&2
    exit 1
fi

# The launcher owns the default flags, including allocator, Share and Attention.
# Do not append the previous --xformers/--sage/--flash flags here.
nohup bash "$APP/vast-start.sh" > "$LOG_DIR/myforge.log" 2>&1 </dev/null &
echo "[MyForge] Launch requested. PID: $!"
echo "[MyForge] Forge log: $LOG_DIR/myforge.log"
