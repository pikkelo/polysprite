#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
# Chromium inserts the text itself, so Steam IM commits would duplicate it.
export GTK_IM_MODULE=simple
export XMODIFIERS=""
exec "$DIR/polysprite.bin" --ozone-platform=x11 "$@"
