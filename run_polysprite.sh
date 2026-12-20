#!/usr/bin/env bash
# Starts the app this checkout last built (`cargo xtask build`, docs/SETUP.md): .work/host/current.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
APP="$ROOT/.work/host/current/polysprite"
if [ ! -x "$APP" ]; then
  echo "[Polysprite] No build yet: run \`cargo xtask build\` in $ROOT (docs/SETUP.md)." >&2
  exit 1
fi
exec "$APP" "$@"
