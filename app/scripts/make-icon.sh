#!/usr/bin/env bash
# Renders the app icon and builds app/Resources/AppIcon.icns (all macOS sizes).
#   app/scripts/make-icon.sh
set -euo pipefail
APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
SET="$TMP/AppIcon.iconset"
mkdir -p "$SET" "$APP_DIR/Resources"
swift "$APP_DIR/scripts/make-icon.swift" "$TMP/icon_1024.png" >/dev/null
for pt in 16 32 128 256 512; do
  for scale in 1 2; do
    px=$((pt * scale))
    suffix=""; if [[ $scale == 2 ]]; then suffix="@2x"; fi
    name="icon_${pt}x${pt}${suffix}.png"
    sips -z "$px" "$px" "$TMP/icon_1024.png" --out "$SET/$name" >/dev/null
  done
done
iconutil -c icns "$SET" -o "$APP_DIR/Resources/AppIcon.icns"
cp "$TMP/icon_1024.png" "$APP_DIR/Resources/AppIcon-1024.png"
echo "$APP_DIR/Resources/AppIcon.icns"
