#!/usr/bin/env bash
# Packages the SteamOS / Linux app (src-tauri/cef) with its Chromium runtime, UI, JS plugins and
# ONNX Runtime libraries. Run on Linux after building it; see docs/SETUP.md.
#
#   scripts/package_steamos.sh [output folder]
#
# Environment: POLYSPRITE_CEF_BIN (the built shell), CEF_PATH (folder with libcef.so),
# POLYSPRITE_ORT_DIR (folder with ONNX Runtime shared libraries, default runtime/ort).
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$REPO/dist/polysprite-steamos}"
BIN="${POLYSPRITE_CEF_BIN:-$REPO/src-tauri/cef/target/release/polysprite}"
ORT="${POLYSPRITE_ORT_DIR:-$REPO/runtime/ort}"

fail() { echo "[package] $*" >&2; exit 1; }

[ -f "$BIN" ] || fail "no app at $BIN (build src-tauri/cef first)"
CEF="${CEF_PATH:-}"
if [ -z "$CEF" ] || [ ! -f "$CEF/libcef.so" ]; then
  CEF="$(dirname "$(find "$(dirname "$BIN")/build" -name libcef.so -print -quit 2>/dev/null || true)")"
fi
[ -f "$CEF/libcef.so" ] || fail "libcef.so not found (set CEF_PATH)"
[ -d "$ORT" ] || fail "no ONNX Runtime folder at $ORT (set POLYSPRITE_ORT_DIR)"
[ ! -e "$OUT" ] || fail "$OUT already exists; remove it or name another folder"

mkdir -p "$OUT/docs" "$OUT/runtime"
cp "$BIN" "$OUT/polysprite.bin"
chmod +x "$OUT/polysprite.bin"
cat > "$OUT/polysprite" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
if [ -n "${GAMESCOPE_WAYLAND_DISPLAY:-}" ]; then
  export GTK_IM_MODULE=simple
  export XMODIFIERS=""
else
  export XMODIFIERS=""
fi
exec "$DIR/polysprite.bin" --ozone-platform=x11 "$@"
EOF
chmod +x "$OUT/polysprite"

git -C "$REPO" ls-files -z -- app plugins LICENSES |
  tar -C "$REPO" --null -T - -cf - | tar -C "$OUT" -xf -
rm -f "$OUT/app/requirements-tests.lock" "$OUT/app/requirements-ort.lock"
python3 "$REPO/scripts/crate_licenses.py" "$OUT/LICENSES/rust-crates.txt" \
  --manifest "$REPO/src-tauri/cef/Cargo.toml" --target x86_64-unknown-linux-gnu
for f in LICENSE THIRD_PARTY_NOTICES.md README.md INSTALL.txt; do cp "$REPO/$f" "$OUT/$f"; done
cp "$REPO/docs/API.md" "$OUT/docs/API.md"
cp -a "$ORT" "$OUT/runtime/ort"

# CEF runtime. Its SwiftShader and libvulkan.so.1 are left out, so the system's Vulkan driver
# (RADV on a Steam Deck) is the one used.
cp "$CEF/libcef.so" "$OUT/libcef.so"
if command -v strip >/dev/null 2>&1; then strip --strip-debug "$OUT/libcef.so" || true; fi
for f in icudtl.dat resources.pak chrome_100_percent.pak chrome_200_percent.pak v8_context_snapshot.bin chrome-sandbox; do
  if [ -e "$CEF/$f" ]; then cp "$CEF/$f" "$OUT/$f"; fi
done
if [ -d "$CEF/locales" ]; then cp -a "$CEF/locales" "$OUT/locales"; fi

python3 "$REPO/scripts/scan_release.py" "$OUT"

echo "[package] $OUT"
du -sh "$OUT"
