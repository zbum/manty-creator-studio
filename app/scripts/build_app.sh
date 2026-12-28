#!/usr/bin/env bash
# Build MantyBlur.app (test app) from the Swift package.
#   app/scripts/build_app.sh            -> app/build/MantyBlur.app
# The bundle records the absolute path of this checkout's engine/ (MBEngineDir), so the engine
# must be set up first:  cd engine && SAM2_BUILD_CUDA=0 uv sync
set -euo pipefail
APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
ENGINE_DIR="$(cd "$APP_DIR/../engine" && pwd)"
[[ -x "$ENGINE_DIR/.venv/bin/python" ]] || { echo "engine venv missing: run 'cd engine && SAM2_BUILD_CUDA=0 uv sync'" >&2; exit 1; }

cd "$APP_DIR"
swift build -c release --product MantyBlur
BIN="$(swift build -c release --show-bin-path)/MantyBlur"

OUT="$APP_DIR/build/MantyBlur.app"
rm -rf "$OUT"
mkdir -p "$OUT/Contents/MacOS" "$OUT/Contents/Resources"
cp "$BIN" "$OUT/Contents/MacOS/MantyBlur"
cp "$APP_DIR/Resources/AppIcon.icns" "$OUT/Contents/Resources/AppIcon.icns"   # regenerate: app/scripts/make-icon.sh
cat > "$OUT/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>MantyBlur</string>
  <key>CFBundleDisplayName</key><string>MantyBlur</string>
  <key>CFBundleIdentifier</key><string>dev.mantyblur.testapp</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundleExecutable</key><string>MantyBlur</string>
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
    <key>LSItemContentTypes</key><array><string>public.movie</string></array>
  </dict></array>
  <key>MBEngineDir</key><string>${ENGINE_DIR}</string>
</dict>
</plist>
PLIST
codesign --force --sign - "$OUT" >/dev/null
echo "$OUT"
