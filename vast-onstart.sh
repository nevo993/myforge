#!/usr/bin/env bash
# Copy the contents of this file into Vast.ai's template On-start Script field.
set -euo pipefail

APP="${FORGE_APP_DIR:-/workspace/myforge}"
LOG_DIR="${FORGE_LOG_DIR:-/var/log/portal}"
mkdir -p "$(dirname "$APP")" "$LOG_DIR"

# Keep the bootstrap output separate from the Forge installation and launch log.
exec >> "$LOG_DIR/myforge-bootstrap.log" 2>&1

echo "[MyForge] Bootstrap started: $(date -Is)"
if [[ -d "$APP/.git" ]]; then
    git -C "$APP" pull --ff-only origin main
else
    git clone --single-branch --branch main https://github.com/nevo993/myforge.git "$APP"
fi

cd "$APP"
if [[ ! -f vast-start.sh ]]; then
    echo "[MyForge] vast-start.sh is missing. Push the ZIP changes to GitHub first." >&2
    exit 1
fi
nohup bash "$APP/vast-start.sh" > "$LOG_DIR/myforge.log" 2>&1 </dev/null &
echo "[MyForge] Launch requested. PID: $!"
echo "[MyForge] Forge log: $LOG_DIR/myforge.log"
