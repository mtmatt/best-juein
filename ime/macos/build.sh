#!/bin/bash
# Builds ime/macos/build/Shouma.app (首碼注音), ad-hoc signed. Installing is
# separate: copy the app into ~/Library/Input Methods/ (see ime/README.md).
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
APP="$HERE/build/Shouma.app"

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"

swiftc -O -swift-version 5 -target arm64-apple-macos13.0 \
  -framework Cocoa -framework InputMethodKit \
  "$HERE/main.swift" "$HERE/InputController.swift" \
  "$HERE/CandidatePanel.swift" "$HERE/EngineClient.swift" \
  -o "$APP/Contents/MacOS/Shouma"

sed -e "s|__PYTHON__|$ROOT/.venv/bin/python|" \
    -e "s|__SERVER__|$ROOT/ime/server.py|" \
    "$HERE/Info.plist" > "$APP/Contents/Info.plist"
# A new build number each build: macOS caches an input method's icon per
# version, and would otherwise keep showing the old one.
plutil -replace CFBundleVersion -string "$(date +%Y%m%d%H%M%S)" "$APP/Contents/Info.plist"
plutil -lint "$APP/Contents/Info.plist" >/dev/null

swift "$HERE/make_icon.swift" "$APP/Contents/Resources/icon.tiff"
codesign --force --sign - "$APP"
echo "built $APP"
