#!/usr/bin/env bash
# Build "Manty Creator Studio.app" from the Swift package.
#   app/scripts/build_app.sh            -> app/build/Manty Creator Studio.app, using this checkout's engine/
#                                          (records its absolute path as MBEngineDir)
#   app/scripts/build_app.sh --embed    -> app/build/Manty Creator Studio.app with the engine inside
#                                          (standalone Python + packages in Contents/Resources/engine;
#                                          works without the checkout; ~1 GB)
# Either way the engine must be set up first:  cd engine && SAM2_BUILD_CUDA=0 uv sync
# Not bundled in either mode: ffmpeg/ffprobe (Homebrew) and the model weights
# (~/.cache/mantyblur/checkpoints).
set -euo pipefail
EMBED=0
case "${1:-}" in
  --embed) EMBED=1 ;;
  "") ;;
  *) echo "usage: $0 [--embed]" >&2; exit 2 ;;
esac
APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
ENGINE_DIR="$(cd "$APP_DIR/../engine" && pwd)"
VENV_PY="$ENGINE_DIR/.venv/bin/python"
[[ -x "$VENV_PY" ]] || { echo "engine venv missing: run 'cd engine && SAM2_BUILD_CUDA=0 uv sync'" >&2; exit 1; }

cd "$APP_DIR"
EXE=MantyCreatorStudio
swift build -c release --product "$EXE"
BIN="$(swift build -c release --show-bin-path)/$EXE"

OUT="$APP_DIR/build/Manty Creator Studio.app"
rm -rf "$OUT" "$APP_DIR/build/MantyBlur.app"   # also the bundle from before the rename
mkdir -p "$OUT/Contents/MacOS" "$OUT/Contents/Resources"
cp "$BIN" "$OUT/Contents/MacOS/$EXE"
cp "$APP_DIR/Resources/AppIcon.icns" "$OUT/Contents/Resources/AppIcon.icns"   # regenerate: app/scripts/make-icon.sh

ENGINE_KEY="  <key>MBEngineDir</key><string>${ENGINE_DIR}</string>"
if (( EMBED )); then
  ENGINE_KEY=""
  RES="$OUT/Contents/Resources/engine"
  PY="$RES/python/bin/python3"
  # The venv's base interpreter is a relocatable python-build-standalone install (uv-managed).
  BASE="$("$VENV_PY" -c 'import sys; print(sys.base_prefix)')"
  echo "embedding Python from $BASE"
  # Only a uv-managed (relocatable) interpreter can be moved into the bundle.
  case "$BASE" in
    "$(uv python dir)"/*) ;;
    *) echo "engine venv must use a uv-managed Python (found $BASE): uv venv --managed-python" >&2; exit 1 ;;
  esac
  mkdir -p "$RES/bin"
  ditto "$BASE" "$RES/python"
  STDLIB="$("$PY" -I -c 'import sysconfig; print(sysconfig.get_path("stdlib"))')"
  rm -f "$STDLIB/EXTERNALLY-MANAGED"
  # Same pinned versions as the dev venv (uv.lock); the engine itself installed as a regular package.
  REQ="$(mktemp -t mantyblur-req)"
  trap 'rm -f "$REQ"' EXIT
  (cd "$ENGINE_DIR" && uv export --frozen --no-dev --no-emit-project --no-hashes --quiet -o "$REQ")
  SAM2_BUILD_CUDA=0 uv pip install --quiet --python "$PY" --break-system-packages -r "$REQ"
  uv pip install --quiet --python "$PY" --break-system-packages --no-deps --reinstall "$ENGINE_DIR"
  # Console scripts carry a shebang to this build path; the app runs `python -m` only.
  find "$RES/python/bin" ! -type d ! -name 'python*' -exec rm -f {} +
  # Prebuilt face detector (the engine would otherwise compile it with swiftc at first use).
  swiftc -O "$ENGINE_DIR/scripts/detect_faces.swift" -o "$RES/bin/detect_faces"
  # Bytecode now, so nothing is ever written into the signed bundle.
  # (exit status ignored: a few test/template files in third-party packages are not valid Python)
  "$PY" -I -m compileall -q -j 0 "$STDLIB" >/dev/null || true
  [[ -n "$(find "$STDLIB/site-packages/torch/__pycache__" -name '__init__.*.pyc' 2>/dev/null)" ]] \
    || { echo "bytecode compilation failed" >&2; exit 1; }
  env -u PYTHONPATH -u PYTHONHOME "$PY" -I -c 'import torch, sam2, cv2, mantyblur_engine.server' \
    || { echo "embedded engine failed to import" >&2; exit 1; }
fi

cat > "$OUT/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>Manty Creator Studio</string>
  <key>CFBundleDisplayName</key><string>Manty Creator Studio</string>
  <key>CFBundleIdentifier</key><string>dev.manty.creatorstudio</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundleExecutable</key><string>${EXE}</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>0.1</string>
  <key>CFBundleVersion</key><string>1</string>
  <key>LSMinimumSystemVersion</key><string>14.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSPrincipalClass</key><string>NSApplication</string>
  <key>CFBundleDocumentTypes</key>
  <array><dict>
    <key>CFBundleTypeName</key><string>Movie</string>
    <key>CFBundleTypeRole</key><string>Viewer</string>
    <key>LSHandlerRank</key><string>Alternate</string>
    <key>LSItemContentTypes</key><array><string>public.movie</string><string>public.audio</string></array>
  </dict></array>
${ENGINE_KEY}
</dict>
</plist>
PLIST
codesign --force --sign - "$OUT" >/dev/null
echo "$OUT"
