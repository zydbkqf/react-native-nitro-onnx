#!/usr/bin/env bash
# Rebuilds the sherpa-onnx iOS static libs from build/sherpa-onnx and refreshes
# packages/speech/ios/SherpaOnnxC.xcframework.
#
# ONNX Runtime for iOS is NOT rebuilt here: microsoft/onnxruntime is gone and its
# release assets with it. The frozen 1.28.2 binaries live in
# packages/runtime-ios/ios/onnxruntime.xcframework, and only their headers are
# needed - the sherpa archives reference ORT symbols that the app resolves
# against that framework at link time, so nothing is linked during this build.
#
# Usage: ./scripts/build-ios-libs.sh [--verify]
#   --verify  also link packages/speech/cpp/tests/test_functional.cpp against
#             the refreshed xcframeworks (simulator arm64)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SHERPA_SRC="$ROOT/build-sherpa/sherpa-onnx-2.0.4"
IOS_BUILD="$SHERPA_SRC/build-ios"
DEP_CACHE="$ROOT/build-sherpa/sherpa-deps"
ORT_XCFW="$ROOT/packages/runtime-ios/ios/onnxruntime.xcframework"
ORT_DEVICE_DIR="$ORT_XCFW/ios-arm64"
ORT_SIM_DIR="$ORT_XCFW/ios-arm64_x86_64-simulator"
ORT_HDR="$ORT_DEVICE_DIR/onnxruntime.framework/Headers"
JOBS="${JOBS:-$(sysctl -n hw.ncpu)}"

[ -f "$SHERPA_SRC/CMakeLists.txt" ] || { echo "missing $SHERPA_SRC (run scripts/build-android-libs.sh once to unpack it)"; exit 1; }
[ -f "$ORT_HDR/onnxruntime_c_api.h" ] || { echo "missing ORT iOS headers at $ORT_HDR"; exit 1; }
[ -d "$DEP_CACHE" ] || { echo "missing dependency cache $DEP_CACHE"; exit 1; }

seed_deps() {
  local tree="$1"
  mkdir -p "$tree"
  cp "$DEP_CACHE"/* "$tree"/
  echo "  seeded $(ls "$DEP_CACHE" | wc -l | tr -d ' ') archives into ${tree#"$ROOT"/}"
}

build_slice() { # $1 build dir name, $2 ENABLE_PLATFORM, $3 ORT framework dir
  local dir="$1" platform="$2" ort_dir="$3" tree
  tree="$IOS_BUILD/build/$dir"
  echo
  echo "==> sherpa-onnx iOS slice: $dir ($platform)"
  # Each slice gets its own tree, so it needs its own copy of the dep archives
  # (cmake's find_library/ExternalProject lookup includes CMAKE_BINARY_DIR).
  rm -rf "$tree"
  seed_deps "$tree"
  ( cd "$IOS_BUILD" && \
    SHERPA_ONNXRUNTIME_INCLUDE_DIR="$ORT_HDR" \
    SHERPA_ONNXRUNTIME_LIB_DIR="$ort_dir" \
    cmake -S "$SHERPA_SRC" \
      -B "build/$dir" \
      -DCMAKE_TOOLCHAIN_FILE="$SHERPA_SRC/toolchains/ios.toolchain.cmake" \
      -DPLATFORM="$platform" \
      -DENABLE_BITCODE=0 \
      -DENABLE_ARC=1 \
      -DENABLE_VISIBILITY=0 \
      -DCMAKE_BUILD_TYPE=Release \
      -DBUILD_SHARED_LIBS=OFF \
      -DSHERPA_ONNX_ENABLE_PYTHON=OFF \
      -DSHERPA_ONNX_ENABLE_BINARY=OFF \
      -DSHERPA_ONNX_ENABLE_TESTS=OFF \
      -DSHERPA_ONNX_ENABLE_CHECK=OFF \
      -DSHERPA_ONNX_ENABLE_PORTAUDIO=OFF \
      -DSHERPA_ONNX_ENABLE_JNI=OFF \
      -DSHERPA_ONNX_ENABLE_C_API=ON \
      -DSHERPA_ONNX_ENABLE_WEBSOCKET=OFF \
      -DDEPLOYMENT_TARGET=13.0 && \
    cmake --build "build/$dir" -j "$JOBS" )
}

main() {
  mkdir -p "$IOS_BUILD"
  # sherpa's cmake only accepts a pre-installed onnxruntime for iOS, and it
  # rejects iOS in its own download branch, so both the header and the
  # framework dir have to be provided. The archives it produces only reference
  # ORT symbols; the app resolves them against runtime-ios when linking.
  build_slice os64 OS64 "$ORT_DEVICE_DIR"
  build_slice simulator_arm64 SIMULATORARM64 "$ORT_SIM_DIR"
  build_slice simulator_x86_64 SIMULATOR64 "$ORT_SIM_DIR"

  echo
  echo "==> assembling SherpaOnnxC.xcframework"
  "$ROOT/scripts/build-ios-split.sh" "${1:-}"
}

main "$@"
