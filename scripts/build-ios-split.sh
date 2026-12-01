#!/usr/bin/env bash
# Builds the two iOS static libs as separate xcframeworks:
#
#   packages/runtime-ios/ios/onnxruntime.xcframework   ONNX Runtime only (CPU + CoreML)
#   build/ios-split/SherpaOnnxC.xcframework            sherpa-onnx only (audio side)
#
# Inputs are the artifacts left behind by sherpa-onnx's build-ios.sh:
#   build/sherpa-onnx/build-ios/ios-onnxruntime/1.28.2/onnxruntime.xcframework
#   build/sherpa-onnx/build-ios/build/{os64,simulator_arm64,simulator_x86_64}/lib/*.a
#
# The merged archive that ships today (`thirdparty/sherpa-onnx/ios`) is the concatenation of
# both; runtime-ios is a verbatim copy of the ORT xcframework, and the sherpa archive is
# reassembled with libtool from the per-slice static libs.
#
# Usage: ./scripts/build-ios-split.sh [--verify]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_IOS="$ROOT/build/sherpa-onnx/build-ios"
ORT_XCFW="$BUILD_IOS/ios-onnxruntime/1.28.2/onnxruntime.xcframework"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

[ -d "$ORT_XCFW" ] || { echo "missing $ORT_XCFW"; exit 1; }
[ -d "$BUILD_IOS/build/os64/lib" ] || { echo "missing sherpa iOS build output"; exit 1; }

echo "== assembling sherpa-only archives"
mkdir -p "$WORK"/{arm64,sim-arm64,sim-x64}
libtool -static -o "$WORK/arm64/SherpaOnnxC"     "$BUILD_IOS"/build/os64/lib/*.a
libtool -static -o "$WORK/sim-arm64/SherpaOnnxC" "$BUILD_IOS"/build/simulator_arm64/lib/*.a
libtool -static -o "$WORK/sim-x64/SherpaOnnxC"   "$BUILD_IOS"/build/simulator_x86_64/lib/*.a

echo "== assembling SherpaOnnxC.xcframework"
SRC_FW="$ROOT/thirdparty/sherpa-onnx/ios/SherpaOnnxC.xcframework"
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
lipo -create "$WORK/sim-arm64/SherpaOnnxC" "$WORK/sim-x64/SherpaOnnxC" \
  -output "$OUT/ios-arm64_x86_64-simulator/SherpaOnnxC.framework/SherpaOnnxC"
cp "$SRC_FW/Info.plist" "$OUT/Info.plist"

echo "== staging ORT xcframework for packages/runtime-ios"
mkdir -p "$ROOT/packages/runtime-ios/ios"
rm -rf "$ROOT/packages/runtime-ios/ios/onnxruntime.xcframework"
cp -R "$ORT_XCFW" "$ROOT/packages/runtime-ios/ios/"

if [ "${1:-}" = "--verify" ]; then
  echo "== linking the functional test against the split libs"
  clang++ -target arm64-apple-ios15.0-simulator \
    -isysroot "$(xcrun --sdk iphonesimulator --show-sdk-path)" \
    -std=c++20 -O1 \
    "$ROOT"/packages/speech/cpp/tests/test_functional.cpp "$ROOT"/packages/speech/cpp/*Engine.cpp \
    "$ROOT"/cpp/AudioFileReader.cpp "$ROOT"/cpp/AudioUtils.cpp \
    "$ROOT"/cpp/ProviderSupport.cpp "$ROOT"/cpp/ResourceDir.cpp "$ROOT"/cpp/SpeakerRecord.cpp \
    -I "$ROOT/packages/speech/cpp" -I "$ROOT/packages/speech/cpp/tests/shims" -I "$ROOT/packages/speech/thirdparty/sherpa-onnx/include" \
    "$OUT/ios-arm64_x86_64-simulator/SherpaOnnxC.framework/SherpaOnnxC" \
    "$ROOT/packages/runtime-ios/ios/onnxruntime.xcframework/ios-arm64_x86_64-simulator/onnxruntime.framework/onnxruntime" \
    -framework Foundation -framework CoreML -framework Accelerate \
    -framework CoreFoundation -framework AudioToolbox \
    -o "$WORK/functional_test"
  echo "built $WORK/functional_test (run it with SIMCTL_CHILD_SHERPA_TEST_DATA=<models dir>)"
fi

echo "done"
