#!/usr/bin/env bash
# Packages the x86_64 iOS simulator slices that were stripped out of the npm
# tarballs, and points both manifests at the resulting GitHub Release assets.
#
#   node_modules/@react-native-nitro-onnx/runtime-ios   ships arm64-only sim slice
#   node_modules/@react-native-nitro-onnx/speech        ships arm64-only sim slice
#
# Intel Macs get the missing half from a Release asset through the packages'
# postinstall (`scripts/sim-x86_64.js`), which verifies the sha256 recorded here.
#
# Inputs: build/ios-split/x86_64/{onnxruntime,SherpaOnnxC}-simulator-x86_64.a
#         (produced by scripts/build-ios-split.sh)
# Outputs: build/npm-release/*.zip + manifest.json `simulatorX86_64` entries
#
# Usage: ./scripts/package-ios-x86_64.sh
# Then upload: gh release upload v<ver> build/npm-release/*.zip
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
X64_DIR="$ROOT/build/ios-split/x86_64"
OUT_DIR="$ROOT/build/npm-release"
ORT_VER="$(node -p "require('$ROOT/packages/runtime-ios/package.json').version")"
SPEECH_VER="$(node -p "require('$ROOT/packages/speech/package.json').version")"

WANT_ORT=1; WANT_SPEECH=1
[ -f "$X64_DIR/onnxruntime-simulator-x86_64.a" ] || { echo "skip: no $X64_DIR/onnxruntime-simulator-x86_64.a"; WANT_ORT=0; }
[ -f "$X64_DIR/SherpaOnnxC-simulator-x86_64.a" ] || { echo "skip: no $X64_DIR/SherpaOnnxC-simulator-x86_64.a"; WANT_SPEECH=0; }
[ $WANT_ORT -eq 1 ] || [ $WANT_SPEECH -eq 1 ] || { echo "nothing to package"; exit 1; }

mkdir -p "$OUT_DIR"

package() { # $1 archive $2 fileName $3 version $4 manifest
  local archive="$1" name="$2" ver="$3" manifest="$4"
  rm -f "$OUT_DIR/$name"
  ( cd "$X64_DIR" && zip -q -9 "$OUT_DIR/$name" "$(basename "$archive")" )

  local sha size
  sha="$(shasum -a 256 "$OUT_DIR/$name" | awk '{print $1}')"
  size="$(stat -f%z "$OUT_DIR/$name")"

  node -e '
    const fs = require("fs");
    const [manifest, name, ver, sha, size] = process.argv.slice(1);
    const json = JSON.parse(fs.readFileSync(manifest, "utf8"));
    json.simulatorX86_64 = {
      fileName: name,
      url: `https://github.com/zydbkqf/react-native-nitro-onnx/releases/download/v${ver}/${name}`,
      sha256: sha,
      size: Number(size),
    };
    fs.writeFileSync(manifest, `${JSON.stringify(json, null, 2)}\n`);
  ' "$manifest" "$name" "$ver" "$sha" "$size"

  printf '%s\n  sha256 %s\n  %s bytes\n' "$OUT_DIR/$name" "$sha" "$size"
}

[ $WANT_ORT -eq 1 ] && package "$X64_DIR/onnxruntime-simulator-x86_64.a" "onnxruntime-simulator-x86_64-$ORT_VER.zip" "$ORT_VER" "$ROOT/packages/runtime-ios/manifest.json"
[ $WANT_SPEECH -eq 1 ] && package "$X64_DIR/SherpaOnnxC-simulator-x86_64.a" "SherpaOnnxC-simulator-x86_64-$SPEECH_VER.zip" "$SPEECH_VER" "$ROOT/packages/speech/manifest.json"

echo
echo "manifests updated for the archives that were present; upload with:"
echo "  gh release upload v$ORT_VER $OUT_DIR/*.zip --clobber"
