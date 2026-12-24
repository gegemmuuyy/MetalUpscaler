#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
BUILD="$HERE/build"
APP_OUT="${1:-/Applications/MetalUpscaler.app}"

# Guard against deleting arbitrary paths.
case "$APP_OUT" in
  *.app) ;;
  *)
    echo "Refusing destination '$APP_OUT': path must end in .app" >&2
    exit 1
    ;;
esac

if [ -e "$APP_OUT" ]; then
  EXISTING_ID="$(defaults read "$APP_OUT/Contents/Info.plist" CFBundleIdentifier 2>/dev/null || true)"
  if [ "$EXISTING_ID" != "org.metalupscaler.app" ]; then
    echo "Refusing to overwrite '$APP_OUT': CFBundleIdentifier is '${EXISTING_ID:-<missing>}', expected 'org.metalupscaler.app'" >&2
    exit 1
  fi
fi

mkdir -p "$BUILD"

echo "[1/4] Compiling metalupscaler_rrdb..."
clang++ -O3 -std=c++17 -fobjc-arc "$HERE/metalupscaler_rrdb.mm" -o "$BUILD/metalupscaler_rrdb" \
  -framework Metal -framework Foundation -framework AppKit -framework CoreGraphics \
  -framework ImageIO -framework UniformTypeIdentifiers

echo "[2/4] Compiling metalupscaler_lite..."
clang++ -O3 -std=c++17 -fobjc-arc "$HERE/metalupscaler_lite.mm" -o "$BUILD/metalupscaler_lite" \
  -framework Metal -framework Foundation -framework AppKit -framework CoreGraphics \
  -framework ImageIO -framework UniformTypeIdentifiers

echo "[3/4] Compiling MetalUpscaler SwiftUI app..."
swiftc -O -parse-as-library "$HERE/MetalUpscalerApp.swift" -o "$BUILD/MetalUpscaler"

echo "[4/4] Packaging and signing $APP_OUT..."
pkill -x MetalUpscaler 2>/dev/null || true
rm -rf "$APP_OUT"
mkdir -p "$APP_OUT/Contents/MacOS" "$APP_OUT/Contents/Resources"

cp "$BUILD/MetalUpscaler" "$APP_OUT/Contents/MacOS/MetalUpscaler"
cp "$BUILD/metalupscaler_rrdb" "$APP_OUT/Contents/Resources/metalupscaler_rrdb"
cp "$BUILD/metalupscaler_lite" "$APP_OUT/Contents/Resources/metalupscaler_lite"

cat > "$APP_OUT/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>MetalUpscaler</string>
  <key>CFBundleDisplayName</key><string>MetalUpscaler</string>
  <key>CFBundleIdentifier</key><string>org.metalupscaler.app</string>
  <key>CFBundleVersion</key><string>1.0.0</string>
  <key>CFBundleShortVersionString</key><string>1.0.0</string>
  <key>CFBundleExecutable</key><string>MetalUpscaler</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>LSMinimumSystemVersion</key><string>14.0</string>
  <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
PLIST

codesign --force --deep --sign - "$APP_OUT"
codesign --verify --deep --strict "$APP_OUT"
/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "$APP_OUT"

echo "Done: $APP_OUT"
