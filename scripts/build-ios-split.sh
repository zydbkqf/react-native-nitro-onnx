#!/usr/bin/env bash
# Reassembles packages/speech/ios/SherpaOnnxC.xcframework from the static
# archives produced by sherpa-onnx's per-slice builds, and stashes the x86_64
# simulator half in build/ios-split/x86_64 for scripts/package-ios-x86_64.sh.
#
# Inputs (written by scripts/build-ios-libs.sh):
#   build/sherpa-onnx/build-ios/build/{os64,simulator_arm64,simulator_x86_64}/lib/*.a
#
# The ORT framework is no longer an input: microsoft/onnxruntime is gone, so
# packages/runtime-ios/ios/onnxruntime.xcframework is the frozen source of
# truth and is left untouched here. The sherpa archives only reference ORT
# symbols, which the app resolves against that framework when linking.
#
# Usage: ./scripts/build-ios-split.sh [--verify]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_IOS="$ROOT/build-sherpa/sherpa-onnx-2.0.4/build-ios"
ORT_XCFW="$ROOT/packages/runtime-ios/ios/onnxruntime.xcframework"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

[ -d "$BUILD_IOS/build/os64/lib" ] || { echo "missing sherpa iOS build output (run scripts/build-ios-libs.sh)"; exit 1; }
[ -d "$BUILD_IOS/build/simulator_arm64/lib" ] || { echo "missing simulator_arm64 build output"; exit 1; }

echo "== assembling sherpa-only archives"
for slice in arm64 sim-arm64 sim-x64; do mkdir -p "$WORK/$slice"; done
libtool -static -o "$WORK/arm64/SherpaOnnxC"     "$BUILD_IOS"/build/os64/lib/*.a
libtool -static -o "$WORK/sim-arm64/SherpaOnnxC" "$BUILD_IOS"/build/simulator_arm64/lib/*.a
if [ -d "$BUILD_IOS/build/simulator_x86_64/lib" ]; then
  libtool -static -o "$WORK/sim-x64/SherpaOnnxC" "$BUILD_IOS"/build/simulator_x86_64/lib/*.a
else
  echo "    note: no simulator_x86_64 output; the simulator slice stays arm64-only"
fi

echo "== assembling SherpaOnnxC.xcframework"
# Template for the framework headers/Modules/Info.plist comes from the current
# packaged framework so the module map and bundle id stay in sync.
SRC_FW="$ROOT/packages/speech/ios/SherpaOnnxC.xcframework"
OUT="$ROOT/build/ios-split/SherpaOnnxC.xcframework"
rm -rf "$OUT"
for slice in ios-arm64 ios-arm64_x86_64-simulator; do
  d="$OUT/$slice/SherpaOnnxC.framework"
  mkdir -p "$d/Headers/sherpa-onnx/c-api"
  cp "$SRC_FW/$slice/SherpaOnnxC.framework/Headers/sherpa-onnx/c-api/c-api.h" "$d/Headers/sherpa-onnx/c-api/"
  cp -R "$SRC_FW/$slice/SherpaOnnxC.framework/Modules" "$d/"
  cp "$SRC_FW/$slice/SherpaOnnxC.framework/Info.plist" "$d/"
done
cp "$WORK/arm64/SherpaOnnxC" "$OUT/ios-arm64/SherpaOnnxC.framework/SherpaOnnxC"
if [ -f "$WORK/sim-x64/SherpaOnnxC" ]; then
  lipo -create "$WORK/sim-arm64/SherpaOnnxC" "$WORK/sim-x64/SherpaOnnxC" \
    -output "$OUT/ios-arm64_x86_64-simulator/SherpaOnnxC.framework/SherpaOnnxC"
else
  cp "$WORK/sim-arm64/SherpaOnnxC" "$OUT/ios-arm64_x86_64-simulator/SherpaOnnxC.framework/SherpaOnnxC"
fi
cp "$SRC_FW/Info.plist" "$OUT/Info.plist"

echo "== staging SherpaOnnxC.xcframework into packages/speech/ios"
rm -rf "$SRC_FW"
cp -R "$OUT" "$SRC_FW"

# npm ships an arm64-only simulator slice (~70 MB smaller per install); the
# x86_64 half is packed by scripts/package-ios-x86_64.sh into a Release asset
# that the packages restore through their postinstall on Intel Macs.
echo "== splitting simulator slices (arm64 stays, x86_64 goes to build/ios-split/x86_64)"
X64_DIR="$ROOT/build/ios-split/x86_64"
mkdir -p "$X64_DIR"
SHERPA_SIM="$SRC_FW/ios-arm64_x86_64-simulator/SherpaOnnxC.framework/SherpaOnnxC"
if lipo -archs "$SHERPA_SIM" | grep -qw x86_64; then
  lipo "$SHERPA_SIM" -extract x86_64 -output "$X64_DIR/SherpaOnnxC-simulator-x86_64.a"
  lipo "$SHERPA_SIM" -thin arm64 -output "$SHERPA_SIM.arm64"
  mv "$SHERPA_SIM.arm64" "$SHERPA_SIM"
else
  echo "    note: simulator slice has no x86_64 half; nothing to split off"
fi
# The ORT simulator slice was split when it was frozen; re-extract it only if a
# fat framework ever shows up here.
ORT_SIM="$ORT_XCFW/ios-arm64_x86_64-simulator/onnxruntime.framework/onnxruntime"
if [ -f "$ORT_SIM" ] && lipo -archs "$ORT_SIM" | grep -qw x86_64; then
  lipo "$ORT_SIM" -extract x86_64 -output "$X64_DIR/onnxruntime-simulator-x86_64.a"
  lipo "$ORT_SIM" -thin arm64 -output "$ORT_SIM.arm64"
  mv "$ORT_SIM.arm64" "$ORT_SIM"
fi

if [ "${1:-}" = "--verify" ]; then
  echo "== linking the functional test against the split libs"
  clang++ -target arm64-apple-ios15.0-simulator \
    -isysroot "$(xcrun --sdk iphonesimulator --show-sdk-path)" \
    -std=c++20 -O1 \
    "$ROOT"/packages/speech/cpp/tests/test_functional.cpp "$ROOT"/packages/speech/cpp/*Engine.cpp \
    "$ROOT"/packages/speech/cpp/AudioFileReader.cpp "$ROOT"/packages/speech/cpp/AudioUtils.cpp \
    "$ROOT"/packages/speech/cpp/ProviderSupport.cpp "$ROOT"/packages/speech/cpp/ResourceDir.cpp \
    "$ROOT"/packages/speech/cpp/SpeakerRecord.cpp \
    -I "$ROOT/packages/speech/cpp" -I "$ROOT/packages/speech/cpp/tests/shims" -I "$ROOT/packages/speech/thirdparty/sherpa-onnx/include" \
    "$SRC_FW/ios-arm64_x86_64-simulator/SherpaOnnxC.framework/SherpaOnnxC" \
    "$ORT_SIM" \
    -framework Foundation -framework CoreML -framework Accelerate \
    -framework CoreFoundation -framework AudioToolbox \
    -o "$WORK/functional_test"
  echo "built $WORK/functional_test"
fi

echo "done"
