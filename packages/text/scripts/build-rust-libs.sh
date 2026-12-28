#!/usr/bin/env bash
# Builds the precompiled Rust tokenizer libraries shipped with @react-native-nitro-onnx/text.
# Run from repo root: packages/text/scripts/build-rust-libs.sh
#
# Outputs (committed):
#   packages/text/ios/NitroTextTokenizers.xcframework            device + simulator slices
#   packages/text/android/rust/<abi>/libnitro_tokenizers.a       4 ABIs, linked into the module
#                                                                .so by CMake (not packaged as jniLibs)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CRATE="$ROOT/rust/nitro_tokenizers"
TARGET_DIR="$ROOT/.rust-build"
IOS_DEPLOYMENT_TARGET="${IOS_DEPLOYMENT_TARGET:-15.1}"

export PATH="$HOME/.cargo/bin:$PATH"

NDK="${ANDROID_NDK_HOME:-$HOME/Library/Android/sdk/ndk/28.2.13676358}"
# The NDK prebuilt toolchain dir is host-specific; detect the host tag instead
# of hardcoding darwin-x86_64 (Apple Silicon and Linux CI differ).
case "$(uname -s)-$(uname -m)" in
  Darwin-arm64|Darwin-aarch64) NDK_HOST_TAG=darwin-arm64 ;;
  Darwin-x86_64)               NDK_HOST_TAG=darwin-x86_64 ;;
  Linux-x86_64)                NDK_HOST_TAG=linux-x86_64 ;;
  Linux-aarch64)               NDK_HOST_TAG=linux-aarch64 ;;
  *)                           NDK_HOST_TAG=darwin-x86_64 ;;
esac
NDK_BIN="$NDK/toolchains/llvm/prebuilt/$NDK_HOST_TAG/bin"
ANDROID_API="${ANDROID_API:-24}"

cargo_build() {
  local target="$1"
  shift
  echo "==> cargo build --release --locked --target $target"
  env "$@" cargo build --release \
    --locked \
    --manifest-path "$CRATE/Cargo.toml" \
    --target-dir "$TARGET_DIR" \
    --target "$target"
}

build_android() {
  local target="$1" abi="$2" clang="$3"
  local upper
  upper="$(echo "$target" | tr 'a-z-' 'A-Z_')"
  cargo_build "$target" \
    "CC_${target//-/_}=$NDK_BIN/$clang" \
    "AR_${target//-/_}=$NDK_BIN/llvm-ar" \
    "CARGO_TARGET_${upper}_LINKER=$NDK_BIN/$clang"
  mkdir -p "$ROOT/android/rust/$abi"
  cp "$TARGET_DIR/$target/release/libnitro_tokenizers.a" \
     "$ROOT/android/rust/$abi/libnitro_tokenizers.a"
}

build_ios() {
  local target="$1" sdk="$2"
  cargo_build "$target" \
    "SDKROOT=$(xcrun --sdk "$sdk" --show-sdk-path)" \
    "IPHONEOS_DEPLOYMENT_TARGET=$IOS_DEPLOYMENT_TARGET"
}

mkdir -p "$ROOT/android/rust" "$ROOT/ios"

build_android aarch64-linux-android arm64-v8a "aarch64-linux-android${ANDROID_API}-clang"
build_android armv7-linux-androideabi armeabi-v7a "armv7a-linux-androideabi${ANDROID_API}-clang"
build_android x86_64-linux-android x86_64 "x86_64-linux-android${ANDROID_API}-clang"
build_android i686-linux-android x86 "i686-linux-android${ANDROID_API}-clang"

build_ios aarch64-apple-ios iphoneos
build_ios aarch64-apple-ios-sim iphonesimulator
build_ios x86_64-apple-ios iphonesimulator

mkdir -p "$ROOT/.rust-build/sim-fat" "$ROOT/.rust-build/device" "$ROOT/.rust-build/include"
lipo -create \
  "$TARGET_DIR/aarch64-apple-ios-sim/release/libnitro_tokenizers.a" \
  "$TARGET_DIR/x86_64-apple-ios/release/libnitro_tokenizers.a" \
  -output "$ROOT/.rust-build/sim-fat/libnitro_tokenizers.a"
cp "$TARGET_DIR/aarch64-apple-ios/release/libnitro_tokenizers.a" \
   "$ROOT/.rust-build/device/libnitro_tokenizers.a"
cp "$ROOT/cpp/tokenizer/nitro_tokenizers_abi.h" "$ROOT/.rust-build/include/"

rm -rf "$ROOT/ios/NitroTextTokenizers.xcframework"
xcodebuild -create-xcframework \
  -library "$ROOT/.rust-build/device/libnitro_tokenizers.a" \
  -headers "$ROOT/.rust-build/include" \
  -library "$ROOT/.rust-build/sim-fat/libnitro_tokenizers.a" \
  -headers "$ROOT/.rust-build/include" \
  -output "$ROOT/ios/NitroTextTokenizers.xcframework"

echo
echo "==> artifacts"
du -sh "$ROOT/ios/NitroTextTokenizers.xcframework"
du -sh "$ROOT"/android/rust/*
