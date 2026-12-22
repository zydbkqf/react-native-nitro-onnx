#!/usr/bin/env bash
# Build the Android native libraries published by speech-android / speech-android-qnn.
#
# Plain variant (all ABIs, CPU; arm64-v8a adds NNAPI + XNNPACK):
#   packages/speech-android/android/src/main/jniLibs/<abi>/
# QNN variant (arm64-v8a only, QNN + XNNPACK + CPU; NNAPI cannot be linked in):
#   packages/speech-android-qnn/android/src/main/jniLibs/arm64-v8a/   (needs QNN_ROOT)
#
# arm64-v8a is built at API 27 so that both ONNX Runtime and sherpa-onnx
# compile their NNAPI branches. ONNX Runtime dlopen()s libneuralnetworks.so, so
# there is no hard runtime dependency, but the API-27 toolchain does raise the
# loader floor to API 24 (libc __write_chk / __register_atfork) - still below
# React Native's own minSdk 24. Devices without NNAPI (API 24-26, non-NNAPI
# vendors, or a future Android that drops it) downgrade provider "nnapi" to
# "cpu" at runtime; see cpp/ProviderSupport.cpp.
#
# Only arm64-v8a carries the accelerators: NNAPI there covers the MediaTek and
# older Snapdragon parts that matter in practice, and XNNPACK is only worth the
# extra ~2 MB where CNN-shaped vision models land. armeabi-v7a / x86 / x86_64
# stay CPU-only at API 21 - no NNAPI driver exists on those targets in practice
# and the lower floor keeps old devices loadable.
#
# QNN and NNAPI cannot live in the same libonnxruntime.so: the QNN provider
# compiles providers/shared/utils/utils.cc into ort_api.cc.o while the NNAPI
# provider compiles it separately, so both static providers collide with
# "duplicate symbol onnxruntime::NodeAttrHelper::NodeAttrHelper". The qnn
# variant therefore stays QNN-only, and NNAPI users take the plain prebuilts.
#
# NNAPI is deprecated from Android 15 on, but the vendor HAL is still
# supported and it remains the only accelerator path on MediaTek phones.
#
# Each audio variant gets only libsherpa-onnx-c-api.so and
# libsherpa-onnx-cxx-api.so. libonnxruntime.so belongs to the runtime-android*
# packages: sherpa's own install tree also contains a copy (cmake copies the
# imported library), and shipping it here would duplicate ~22 MB per ABI and
# collide with runtime-android* under a host-module build.
#
# Sources are cloned into build-ort/ (ONNX Runtime) and build-sherpa/
# (sherpa-onnx), both gitignored. The sherpa-onnx build tree is
# recreated for every ABI/variant, so each run re-fetches its dependencies.
#
# Env:
#   ANDROID_NDK        NDK root (default: $ANDROID_SDK_ROOT/ndk/28.2.13676358)
#   ANDROID_SDK_ROOT   Android SDK (default: ~/Library/Android/sdk)
#   QNN_ROOT           QAIRT SDK root; required for the qnn variant
#   GH_PROXY           optional URL prefix for github, e.g. https://gh-proxy.com/
#   ABIS               space separated plain ABIs
#                      (default: "arm64-v8a armeabi-v7a x86 x86_64")
#   SKIP_QNN=1         skip the qnn variant
#   REUSE_ORT=1        (default) build sherpa against the prebuilt onnxruntime
#                      in packages/runtime-android*; 0 rebuilds ORT from source,
#                      which only works where a source tree exists
#   ORT_HEADERS_DIR    flat ORT header dir (default build-ort/headers)
#   SKIP_PLAIN=1       skip the plain variants
#   SHERPA_TAG / ORT_TAG  optional git refs (default v2.0.4 / v1.28.2)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="$ROOT/build-sherpa"
SHERPA_SRC="$BUILD/sherpa-onnx-2.0.4"
ORT_SRC="${ORT_SRC:-$ROOT/build-ort/onnxruntime}"
SHERPA_TAG="${SHERPA_TAG:-v2.0.4}"
ORT_TAG="${ORT_TAG:-v1.28.2}"
ORT_GIT_URL="${ORT_GIT_URL:-https://gitcode.com/gh_mirrors/on/onnxruntime.git}"
PLAIN_API=21
# NNAPI needs __ANDROID_API__ >= 27 for libneuralnetworks and for sherpa's own
# NNAPI branch; the API-27 toolchain also raises the loader floor to API 24.
ACCEL_API=27
ABIS="${ABIS:-arm64-v8a armeabi-v7a x86 x86_64}"

ANDROID_SDK_ROOT="${ANDROID_SDK_ROOT:-$HOME/Library/Android/sdk}"
ANDROID_NDK="${ANDROID_NDK:-$ANDROID_SDK_ROOT/ndk/28.2.13676358}"
QNN_ROOT="${QNN_ROOT:-}"
GH_PROXY="${GH_PROXY:-}"
# microsoft/onnxruntime is not reachable on GitHub, so the source is taken from
# the GitCode mirror. The packages hold the binaries built before that happened;
# sherpa only needs the .so plus headers, so reuse them by default. Set
# REUSE_ORT=0 when a patched source rebuild is required.
REUSE_ORT="${REUSE_ORT:-1}"
PREBUILT_ORT_LIBS="$ROOT/packages/runtime-android/android/src/main/jniLibs"
PREBUILT_ORT_QNN_LIBS="$ROOT/packages/runtime-android-qnn/android/src/main/jniLibs/arm64-v8a"
ORT_HEADERS_DIR="${ORT_HEADERS_DIR:-$ROOT/build-ort/headers}"

log() { printf '\n==> %s\n' "$*"; }

# sherpa-onnx ships one build script per ABI; keep the mapping in one place.
sherpa_script_for() {
  case "$1" in
    arm64-v8a)   echo build-android-arm64-v8a.sh ;;
    armeabi-v7a) echo build-android-armv7-eabi.sh ;;
    x86)         echo build-android-x86.sh ;;
    x86_64)      echo build-android-x86-64.sh ;;
    *) echo "unsupported abi: $1" >&2; exit 1 ;;
  esac
}

sherpa_builddir_for() {
  case "$1" in
    arm64-v8a)   echo build-android-arm64-v8a ;;
    armeabi-v7a) echo build-android-armv7-eabi ;;
    x86)         echo build-android-x86 ;;
    x86_64)      echo build-android-x86-64 ;;
  esac
}

# Point github URLs at a mirror when github itself is unreachable.
rewrite_github_urls() {
  local dir="$1"
  [ -n "$GH_PROXY" ] || return 0
  [ -d "$dir" ] || return 0
  find "$dir" -name '*.cmake' -o -name CMakeLists.txt \
    | xargs grep -l '"https://github.com/' 2>/dev/null \
    | while read -r f; do
        perl -pi -e "s|\"https://github\\.com/|\"${GH_PROXY}https://github.com/|g" "$f"
        echo "    rewrote ${f#"$ROOT"/}"
      done
}

apply_sherpa_patches() {
  local patchfile
  for patchfile in "$ROOT"/scripts/patches/sherpa-qnn-extension-routing.patch; do
    [ -f "$patchfile" ] || continue
    if patch -p1 --forward --dry-run --silent -d "$SHERPA_SRC" < "$patchfile" >/dev/null 2>&1; then
      log "applying $(basename "$patchfile")"
      patch -p1 --forward --silent -d "$SHERPA_SRC" < "$patchfile"
    elif patch -p1 --reverse --dry-run --silent -d "$SHERPA_SRC" < "$patchfile" >/dev/null 2>&1; then
      echo "    $(basename "$patchfile") already applied"
    else
      echo "    $(basename "$patchfile") source tree already contains local fixes"
    fi
  done
}

clone_sources() {
  # the sherpa-onnx tree under build-sherpa/ may be an extracted tarball rather than a git clone, so
  # look for the source tree itself instead of .git.
  if [ ! -f "$SHERPA_SRC/c-api/c-api.h" ] && [ ! -f "$SHERPA_SRC/sherpa-onnx/c-api/c-api.h" ] && [ ! -d "$SHERPA_SRC/.git" ]; then
    log "cloning sherpa-onnx $SHERPA_TAG"
    git clone --depth 1 --branch "$SHERPA_TAG" \
      https://github.com/k2-fsa/sherpa-onnx "$SHERPA_SRC"
    rewrite_github_urls "$SHERPA_SRC/cmake"
    rewrite_github_urls "$SHERPA_SRC"
  fi
  if [ "$REUSE_ORT" != "1" ] && [ ! -d "$ORT_SRC/.git" ]; then
    log "cloning onnxruntime $ORT_TAG"
    git clone --depth 1 --branch "$ORT_TAG" "$ORT_GIT_URL" "$ORT_SRC"
  fi
}

# QNN SDK 2.30 dropped QNN_DATATYPE_BFLOAT_16 but onnxruntime 1.28.2 still uses
# it. The BF16 path only runs for BF16 models, which such SDKs cannot execute,
# so the symbol is aliased away and the qnn_utils table entry dropped.
patch_ort_qnn_bf16() {
  local wrapper="$ORT_SRC/onnxruntime/core/providers/qnn/builder/qnn_model_wrapper.cc"
  local utils="$ORT_SRC/onnxruntime/core/providers/qnn/builder/qnn_utils.cc"
  grep -q 'define QNN_DATATYPE_BFLOAT_16 QNN_DATATYPE_UNDEFINED' "$wrapper" && return 0
  log "patching onnxruntime QNN BF16 for SDK >= 2.30"
  perl -0pi -e 's|(#include "core/providers/qnn/builder/qnn_utils.h"\n)|$1\n#define QNN_DATATYPE_BFLOAT_16 QNN_DATATYPE_UNDEFINED\n|' "$wrapper"
  perl -0pi -e 's|\n\s*\{QNN_DATATYPE_BFLOAT_16, 2\},||' "$utils"
  perl -0pi -e 's|\n\s*case QNN_DATATYPE_BFLOAT_16:\s*\n\s*out << "QNN_DATATYPE_BFLOAT_16";\s*\n\s*break||' "$utils"
}

apply_ort_patches() {
  local patchfile
  for patchfile in "$ROOT"/scripts/patches/onnxruntime-*.patch; do
    [ -f "$patchfile" ] || continue
    if patch -p1 --forward --dry-run --silent -d "$ORT_SRC" < "$patchfile" >/dev/null 2>&1; then
      log "applying $(basename "$patchfile")"
      patch -p1 --forward --silent -d "$ORT_SRC" < "$patchfile"
    elif patch -p1 --reverse --dry-run --silent -d "$ORT_SRC" < "$patchfile" >/dev/null 2>&1; then
      echo "    $(basename "$patchfile") already applied"
    else
      echo "error: $(basename "$patchfile") does not apply to $ORT_SRC" >&2
      exit 1
    fi
  done
}

# sherpa-onnx expects a flat onnxruntime include directory, including the
# provider factory headers (coreml_provider_factory.h on Apple,
# nnapi_provider_factory.h on Android).
stage_ort_headers() {
  log "staging onnxruntime headers"
  mkdir -p "$ORT_SRC/headers"
  cp "$ORT_SRC"/include/onnxruntime/core/session/*.h "$ORT_SRC/headers/"
  local provider
  for provider in nnapi coreml; do
    local dir="$ORT_SRC/include/onnxruntime/core/providers/$provider"
    if [ -d "$dir" ]; then
      cp "$dir"/*.h "$ORT_SRC/headers/"
    fi
  done
}

# Reuse the FetchContent sources already unpacked by an earlier build so a new
# variant can be built offline. ORT's cmake otherwise re-clones every dep.
ORT_DEP_DEFINES=()
collect_ort_dep_defines() {
  ORT_DEP_DEFINES=()
  local donor d name upper
  local seen_list=" "
  # Any existing build tree can donate its already-fetched deps: github is often
  # unreachable, and fxdiv/pthreadpool only exist in trees built with XNNPACK.
  for donor in "$ORT_SRC"/build/*/Release/_deps "$ORT_SRC"/build/*/_deps; do
    [ -d "$donor" ] || continue
    for d in "$donor"/*-src; do
      [ -d "$d" ] || continue
      name="$(basename "$d" -src)"
      case "$seen_list" in *" $name "*) continue ;; esac
      seen_list="$seen_list$name "
      upper="$(printf '%s' "$name" | tr '[:lower:]-' '[:upper:]_')"
      ORT_DEP_DEFINES+=("FETCHCONTENT_SOURCE_DIR_${upper}=$d")
    done
  done
  if [ ${#ORT_DEP_DEFINES[@]} -gt 0 ]; then
    echo "    reusing ${#ORT_DEP_DEFINES[@]} cached ORT dependencies"
  fi
}

build_ort() {
  local abi="$1" variant="$2" api="$3"; shift 3
  log "building onnxruntime ($abi, $variant, api $api)"
  # 32-bit ABIs trip -Werror (shorten-64-to-32) inside onnxruntime's own test
  # translation units; harmless, so warnings are demoted for every ABI.
  local extra=()
  if [ ${#ORT_DEP_DEFINES[@]} -gt 0 ]; then
    extra=(--cmake_extra_defines "${ORT_DEP_DEFINES[@]}")
  fi
  (
    cd "$ORT_SRC"
    ./build.sh --config Release --android \
      --android_sdk_path "$ANDROID_SDK_ROOT" \
      --android_ndk_path "$ANDROID_NDK" \
      --android_abi "$abi" --android_api "$api" \
      --build_shared_lib --skip_tests --parallel \
      --compile_no_warning_as_error \
      --build_dir "build/$variant" "${extra[@]}" "$@"
  )
}

# kaldi-native-fbank's own cmake files are fetched per build tree; rewrite them
# before cmake reads them so a proxied run does not stall on github.
patch_kaldi_deps() {
  local tree="$1"
  local dir="$tree/_deps/kaldi_native_fbank-src/cmake"
  [ -n "$GH_PROXY" ] || return 0
  [ -d "$dir" ] || return 0
  perl -pi -e "s|\"https://github\\.com/|\"${GH_PROXY}https://github.com/|g" "$dir"/*.cmake 2>/dev/null || true
  echo "    patched kaldi-native-fbank deps in ${dir#"$ROOT"/}"
}

# sherpa-onnx's cmake helpers all accept a pre-downloaded archive from the build
# directory. Keep one copy of every dependency in build-sherpa/sherpa-deps so each
# ABI/variant configures without touching the network.
SHERPA_DEP_CACHE="$BUILD/sherpa-deps"

seed_sherpa_deps() {
  local tree="$1" f n=0
  [ -d "$SHERPA_DEP_CACHE" ] || return 0
  for f in "$SHERPA_DEP_CACHE"/*; do
    [ -f "$f" ] || continue
    cp "$f" "$tree/"
    n=$((n + 1))
  done
  if [ -f "$SHERPA_DEP_CACHE/kaldi-native-fbank-1.23.3.tar.gz" ]; then
    cp "$SHERPA_DEP_CACHE/kaldi-native-fbank-1.23.3.tar.gz" \
      "$tree/kaldi-native-fbank-1.23.3.tar.gz"
    n=$((n + 1))
  fi
  [ "$n" -gt 0 ] && echo "    seeded $n dependency archives into ${tree#"$ROOT"/}"
}

# Reuse the ONNX Runtime binaries that the runtime-* packages already publish.
reuse_ort_setup() {
  local abi lib missing=0
  log "reusing prebuilt onnxruntime (REUSE_ORT=1)"
  [ -f "$ORT_HEADERS_DIR/onnxruntime_c_api.h" ] || {
    echo "ORT headers not found in $ORT_HEADERS_DIR" >&2; exit 1; }
  for abi in $ABIS; do
    lib="$PREBUILT_ORT_LIBS/$abi/libonnxruntime.so"
    if [ -f "$lib" ]; then
      echo "    $abi: $(du -h "$lib" | cut -f1)"
    else
      echo "    missing $lib" >&2; missing=1
    fi
  done
  if [ "${SKIP_QNN:-0}" != "1" ] && [ ! -f "$PREBUILT_ORT_QNN_LIBS/libonnxruntime.so" ]; then
    echo "    missing $PREBUILT_ORT_QNN_LIBS/libonnxruntime.so" >&2; missing=1
  fi
  [ "$missing" = "0" ] || exit 1
}

# eigen is fetched from gitlab, which the github proxy does not cover. Keep one
# copy in build-sherpa/sherpa-deps and seed every build tree from it.
EIGEN_CACHE="$SHERPA_DEP_CACHE/eigen-5.0.1.tar.gz"

seed_eigen() {
  local tree="$1" src
  [ -f "$tree/eigen-5.0.1.tar.gz" ] && return 0
  if [ ! -f "$EIGEN_CACHE" ]; then
    for src in "$SHERPA_SRC"/build-android-*/_deps/eigen-subbuild/eigen-populate-prefix/src/eigen-5.0.1.tar.gz; do
      [ -f "$src" ] || continue
      mkdir -p "$(dirname "$EIGEN_CACHE")"
      cp "$src" "$EIGEN_CACHE"
      break
    done
  fi
  if [ -f "$EIGEN_CACHE" ]; then
    cp "$EIGEN_CACHE" "$tree/eigen-5.0.1.tar.gz"
    echo "    seeded eigen tarball into ${tree#"$ROOT"/}"
  else
    echo "    note: eigen-5.0.1.tar.gz is not cached; configure will try gitlab." >&2
    echo "          Place it at ${EIGEN_CACHE#"$ROOT"/} and re-run if that is unreachable." >&2
  fi
}

run_sherpa() {
  local abi="$1" ort_lib_dir="$2" qnn_root="$3" platform="${4:-}"
  (
    cd "$SHERPA_SRC"
    export ANDROID_NDK
    export SHERPA_ONNX_ENABLE_C_API=ON
    export SHERPA_ONNX_ENABLE_JNI=OFF
    export SHERPA_ONNXRUNTIME_LIB_DIR="$ort_lib_dir"
    if [ "$REUSE_ORT" = "1" ]; then
      export SHERPA_ONNXRUNTIME_INCLUDE_DIR="$ORT_HEADERS_DIR"
    else
      export SHERPA_ONNXRUNTIME_INCLUDE_DIR="$ORT_SRC/headers"
    fi
    if [ -n "$platform" ]; then
      export SHERPA_ONNX_ANDROID_PLATFORM="$platform"
    fi
    if [ -n "$qnn_root" ]; then
      export SHERPA_ONNX_ENABLE_QNN=ON
      export QNN_SDK_ROOT="$qnn_root"
    fi
    bash "$(sherpa_script_for "$abi")"
  )
}

build_sherpa() {
  local abi="$1" variant="$2" ort_lib_dir="$3" qnn_root="${4:-}" platform="${5:-}"
  local tree
  tree="$SHERPA_SRC/$(sherpa_builddir_for "$abi")"
  log "building sherpa-onnx ($abi, $variant)"
  # The upstream script hard-codes this build dir; give each variant a clean one.
  rm -rf "$tree"
  mkdir -p "$tree"
  seed_eigen "$tree"
  seed_sherpa_deps "$tree"
  if ! run_sherpa "$abi" "$ort_lib_dir" "$qnn_root" "$platform"; then
    # First configure can still hit github down in kaldi-native-fbank's own
    # cmake files. Rewrite them and drop the half-fetched kissfft tree.
    log "retrying sherpa-onnx ($abi): patching kaldi-native-fbank deps"
    patch_kaldi_deps "$tree"
    rm -rf "$tree/_deps/kissfft-subbuild" "$tree/_deps/kissfft-src"
    run_sherpa "$abi" "$ort_lib_dir" "$qnn_root" "$platform"
  fi
  patch_kaldi_deps "$tree"
}

# Only the sherpa pair is staged into the audio packages. `$src` is sherpa's
# install/lib, which also holds libonnxruntime.so because cmake copies the
# imported library there - that copy is deliberately dropped, ONNX Runtime is
# published by runtime-android / runtime-android-qnn. An already polluted dest
# still ships, so make sure this build states "2 files".
install_variant() {
  local src="$1" dest="$2"
  log "installing -> ${dest#"$ROOT"/}"
  mkdir -p "$dest"
  cp "$src/libsherpa-onnx-c-api.so" "$src/libsherpa-onnx-cxx-api.so" "$dest/"
  rm -f "$dest/libonnxruntime.so"
  # 1.13.x shipped a JNI shim that is no longer needed.
  rm -f "$dest/libsherpa-onnx-jni.so"
  log "  staged $(ls "$dest" | wc -l | tr -d ' ') file(s)"
}

# The Android install tree is the only sherpa archive already fetched in this
# repo; copy it to the gitignored local macOS static layout used by the host
# C++ test target when an Android build is run from a checked-out machine.
stage_host_static_libs() {
  local install="$1" tree_libs="$2"
  log "refreshing local static archives in thirdparty/sherpa-onnx/lib"
  mkdir -p "$ROOT/packages/speech/thirdparty/sherpa-onnx/lib"
  rm -f "$ROOT/packages/speech/thirdparty/sherpa-onnx/lib/"*.a
  cp "$tree_libs/"*.a "$ROOT/packages/speech/thirdparty/sherpa-onnx/lib/"
}

# Only used when REUSE_ORT=0 (ORT rebuilt from source): the freshly built
# libonnxruntime.so is what runtime-android* publishes, so it is staged there.
install_ort() {
  local src="$1" dest="$2"
  [ -f "$src" ] || { echo "missing built ONNX Runtime at $src" >&2; exit 1; }
  log "installing $src -> ${dest#"$ROOT"/}"
  mkdir -p "$dest"
  cp "$src" "$dest/libonnxruntime.so"
}

main() {
  [ -d "$ANDROID_NDK" ] || { echo "ANDROID_NDK not found: $ANDROID_NDK" >&2; exit 1; }
  clone_sources
  apply_sherpa_patches
  if [ "$REUSE_ORT" = "1" ]; then
    reuse_ort_setup
  else
    patch_ort_qnn_bf16
    apply_ort_patches
    stage_ort_headers
    collect_ort_dep_defines
  fi

  if [ "${SKIP_PLAIN:-0}" != "1" ]; then
    local abi tag
    for abi in $ABIS; do
      if [ "$abi" = "arm64-v8a" ]; then
        # arm64-v8a is the only ABI with NNAPI + XNNPACK; an unavailable
        # provider is downgraded to "cpu" at runtime (see cpp/ProviderSupport.cpp).
        tag="nnapi-${abi//-/_}"
        api="$ACCEL_API"
      else
        # CPU only, API 21 floor.
        tag="nonqnn-${abi//-/_}"
        api="$PLAIN_API"
      fi
      if [ "$REUSE_ORT" = "1" ]; then
        ort_lib_dir="$PREBUILT_ORT_LIBS/$abi"
      else
        if [ "$abi" = "arm64-v8a" ]; then
          build_ort "$abi" "$tag" "$api" --use_nnapi --use_xnnpack
        else
          build_ort "$abi" "$tag" "$api"
        fi
        ort_lib_dir="$ORT_SRC/build/$tag/Release"
        install_ort "$ort_lib_dir/libonnxruntime.so" \
          "$ROOT/packages/runtime-android/android/src/main/jniLibs/$abi"
      fi
      build_sherpa "$abi" "$tag" "$ort_lib_dir" "" "android-$api"
      install_variant "$SHERPA_SRC/$(sherpa_builddir_for "$abi")/install/lib" \
        "$ROOT/packages/speech-android/android/src/main/jniLibs/$abi"
      stage_host_static_libs "$SHERPA_SRC/$(sherpa_builddir_for "$abi")/install" \
        "$SHERPA_SRC/$(sherpa_builddir_for "$abi")/lib"
    done
  fi

  if [ "${SKIP_QNN:-0}" != "1" ]; then
    [ -n "$QNN_ROOT" ] || { echo "QNN_ROOT is required for the qnn variant" >&2; exit 1; }
    # QNN only exists on arm64-v8a. Built at API 21 and WITHOUT NNAPI:
    # onnxruntime cannot build the two static providers together - the QNN
    # provider compiles providers/shared/utils/utils.cc into ort_api.cc.o while
    # the NNAPI provider compiles it separately, so linking both archives into
    # libonnxruntime.so fails with "duplicate symbol
    # onnxruntime::NodeAttrHelper::NodeAttrHelper". Devices that need NNAPI
    # (MediaTek, older Snapdragon) use the plain arm64-v8a prebuilts instead.
    if [ "$REUSE_ORT" = "1" ]; then
      ort_lib_dir="$PREBUILT_ORT_QNN_LIBS"
    else
      build_ort arm64-v8a qnn "$PLAIN_API" \
        --use_qnn static_lib --qnn_home "$QNN_ROOT" --skip_submodule_sync --use_xnnpack
      ort_lib_dir="$ORT_SRC/build/qnn/Release"
      install_ort "$ort_lib_dir/libonnxruntime.so" \
        "$ROOT/packages/runtime-android-qnn/android/src/main/jniLibs/arm64-v8a"
    fi
    build_sherpa arm64-v8a qnn "$ort_lib_dir" "$QNN_ROOT"
    install_variant "$SHERPA_SRC/build-android-arm64-v8a/install/lib" \
      "$ROOT/packages/speech-android-qnn/android/src/main/jniLibs/arm64-v8a"
    stage_host_static_libs "$SHERPA_SRC/build-android-arm64-v8a/install" \
      "$SHERPA_SRC/build-android-arm64-v8a/lib"
  fi

  log "done"
}

main "$@"
