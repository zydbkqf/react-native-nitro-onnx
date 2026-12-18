cmake_minimum_required(VERSION 3.13)
project(NitroOnnxSpeech)

# Headers ship inside this package; the binaries come from the sibling binary
# packages. They are located by Gradle (which resolves them through Node, see
# build.gradle) and handed over as ONNX_*_DIR - the paths below are only used when
# CMake is driven directly from a checkout.
set(_ONNX_VENDORED_DIR "${CMAKE_SOURCE_DIR}/../thirdparty/sherpa-onnx")
set(_ONNX_INCLUDE_DIR "${_ONNX_VENDORED_DIR}/include")
set(_ONNX_LIB_DIR "${_ONNX_VENDORED_DIR}/lib")
# Gradle resolves the sibling packages through Node and passes their real
# directories in, which is what makes pnpm's .pnpm/... layout work. The literal
# paths below are only the monorepo fallback for a bare CMake invocation.
if(NOT DEFINED ONNX_SPEECH_JNILIBS_DIR)
  set(ONNX_SPEECH_JNILIBS_DIR "${CMAKE_SOURCE_DIR}/../../speech-android/android/src/main/jniLibs")
endif()
set(_ONNX_JNILIBS_DIR "${ONNX_SPEECH_JNILIBS_DIR}")

if(NOT DEFINED ONNX_ORT_JNILIBS_DIR)
  set(ONNX_ORT_JNILIBS_DIR "${CMAKE_SOURCE_DIR}/../../runtime-android/android/src/main/jniLibs")
endif()
if(NOT DEFINED ONNX_QNN_SHERPA_DIR)
  set(ONNX_QNN_SHERPA_DIR "${CMAKE_SOURCE_DIR}/../../speech-android-qnn/android/src/main/jniLibs/arm64-v8a")
endif()
if(NOT DEFINED ONNX_QNN_ORT_DIR)
  set(ONNX_QNN_ORT_DIR "${CMAKE_SOURCE_DIR}/../../runtime-android-qnn/android/src/main/jniLibs/arm64-v8a")
endif()
if(NOT EXISTS "${_ONNX_INCLUDE_DIR}")
  message(FATAL_ERROR
    "sherpa-onnx headers are missing at thirdparty/sherpa-onnx/include. "
    "They ship with the package; restore the directory."
  )
endif()


set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)

# ------------------------------------------------------------------------------
# Optional C++ unit-test target. Built separately from the React Native library.
# ------------------------------------------------------------------------------
option(BUILD_ONNX_SPEECH_TESTS "Build C++ unit tests" OFF)

if(BUILD_ONNX_SPEECH_TESTS)
  enable_testing()
  add_executable(NitroOnnxSpeechTests
    ../cpp/tests/test_core.cpp
    ../cpp/AudioFileReader.cpp
    ../cpp/AudioUtils.cpp
    ../cpp/SpeakerRecord.cpp
  )
  target_include_directories(NitroOnnxSpeechTests PRIVATE
    ../cpp
    ../cpp/tests/shims)
  find_package(Threads REQUIRED)
  target_link_libraries(NitroOnnxSpeechTests Threads::Threads)
  add_test(NAME NitroOnnxSpeechTests COMMAND NitroOnnxSpeechTests)

  # LoadOrder is header-only and needs a promise plus a scheduler that the test
  # can drive by hand; cpp/tests/shims stands in for NitroModules there.
  add_executable(NitroOnnxSpeechLoadOrderTests ../cpp/tests/test_load_order.cpp)
  target_include_directories(NitroOnnxSpeechLoadOrderTests PRIVATE
    ../cpp/tests/shims
    ../cpp)
  target_link_libraries(NitroOnnxSpeechLoadOrderTests Threads::Threads)
  add_test(NAME NitroOnnxSpeechLoadOrderTests COMMAND NitroOnnxSpeechLoadOrderTests)

  # Functional tests drive the real engines against vendored libraries and
  # models under $SHERPA_TEST_DATA (see cpp/tests/test_functional.cpp).
  link_directories(${_ONNX_LIB_DIR})
  add_executable(NitroOnnxSpeechFunctionalTests
    ../cpp/tests/test_functional.cpp
    ../cpp/AsrEngine.cpp
    ../cpp/VadEngine.cpp
    ../cpp/TtsEngine.cpp
    ../cpp/SpeakerEngine.cpp
    ../cpp/SpeakerDiarizationEngine.cpp
    ../cpp/StreamingDiarizationEngine.cpp
    ../cpp/ForcedAlignerEngine.cpp
    ../cpp/PunctuationEngine.cpp
    ../cpp/SpeechEnhancementEngine.cpp
    ../cpp/AudioTaggingEngine.cpp
    ../cpp/SourceSeparationEngine.cpp
    ../cpp/AudioUtils.cpp
    ../cpp/AudioFileReader.cpp
    ../cpp/SpeakerRecord.cpp
    ../cpp/ProviderSupport.cpp
    ../cpp/ResourceDir.cpp
  )
  target_include_directories(NitroOnnxSpeechFunctionalTests PRIVATE
    ../cpp
    ../cpp/tests/shims
    ${_ONNX_INCLUDE_DIR}
  )
  target_link_libraries(NitroOnnxSpeechFunctionalTests
    sherpa-onnx-c-api
    sherpa-onnx-core
    sherpa-onnx-fst
    sherpa-onnx-fstfar
    sherpa-onnx-kaldifst-core
    kaldi-decoder-core
    kaldi-hmm-gmm-core
    kaldi-native-fbank-core
    kaldi-native-io-core
    kissfft-float
    ssentencepiece_core
    utf8proc
    onnxruntime
    Threads::Threads
  )
  if(APPLE)
    # onnxruntime's bundled abseil cctz touches CoreFoundation on Apple hosts.
    target_link_libraries(NitroOnnxSpeechFunctionalTests "-framework CoreFoundation" "-framework Foundation")
  endif()
  # Functional tests are not registered with CTest: they need the vendored model
  # tree under $SHERPA_TEST_DATA (about 1.6 GB) and run for minutes, so a plain
  # `ctest` must not depend on them. Build and run them explicitly with
  # `npm run test:functional`.
  return()
endif()

# ------------------------------------------------------------------------------
# React Native Nitro module build
# ------------------------------------------------------------------------------
find_package(react-native-nitro-modules REQUIRED CONFIG)

# QNN SDK root. When set, arm64-v8a links against the QNN-enabled prebuilt
# variant from the sibling speech-android-qnn package. The QNN runtime
# libraries (libQnnHtp*, Stub/Skel) are not linked here: sherpa-onnx loads
# them at runtime via dlopen, and @react-native-nitro-onnx/runtime-android-qnn
# packages them (see its android/build.gradle for QNN_HTP_VERSIONS).
set(QNN_ROOT "" CACHE PATH "Path to Qualcomm QNN SDK root directory")

# 1 = link the CPU+QNN arm64-v8a prebuilts, 0 = link the CPU+NNAPI ones. The
# Gradle module computes it from QNN_ROOT, the installed binary packages and
# -PnitroOnnxForcePlainArm64; an empty value keeps the legacy autodetect.
set(ONNX_SPEECH_USE_QNN "" CACHE STRING "Link the QNN arm64-v8a prebuilts (1/0)")

file(GLOB_RECURSE ONNX_SPEECH_SOURCES "../cpp/*.cpp")
list(FILTER ONNX_SPEECH_SOURCES EXCLUDE REGEX "cpp/tests/.*")
list(FILTER ONNX_SPEECH_SOURCES EXCLUDE REGEX "cpp/build-.*/.*")

add_library(${PROJECT_NAME} SHARED
  ${ONNX_SPEECH_SOURCES}
  src/main/cpp/cpp-adapter.cpp
)

target_include_directories(${PROJECT_NAME} PRIVATE
    "${_ONNX_INCLUDE_DIR}"
    "../cpp"
    "../nitrogen/generated/android"
    "../nitrogen/generated/shared/c++"
)

include(${CMAKE_SOURCE_DIR}/../nitrogen/generated/android/NitroOnnxSpeech+autolinking.cmake)

if(ANDROID)
  # Two sibling packages carry the .so files:
  #   speech-android                CPU EP; arm64-v8a also carries NNAPI (API 27)
  #   speech-android-qnn            CPU + QNN support (API 21; NNAPI cannot be
  #                                 linked in: ORT's QNN and NNAPI static providers
  #                                 both define NodeAttrHelper)
  # QNN wins when QNN_ROOT is set; every other ABI always uses the plain variant.
  set(_ANDROID_ABI_DIR "${_ONNX_JNILIBS_DIR}/${ANDROID_ABI}")
  set(_ANDROID_ORT_DIR "${ONNX_ORT_JNILIBS_DIR}/${ANDROID_ABI}")
  # QNN_ROOT selects the QNN prebuilts: without a QAIRT SDK the QNN build has
  # nothing to load, so arm64 falls back to the NNAPI build. The Gradle module
  # passes ONNX_SPEECH_USE_QNN accordingly; ONNX_SPEECH_FORCE_PLAIN=1 keeps the
  # CPU/NNAPI build for A/B testing.
  set(_QNN_SHERPA_DIR "${ONNX_QNN_SHERPA_DIR}")
  set(_NITRO_QNN_PREBUILTS FALSE)
  if(ANDROID_ABI STREQUAL "arm64-v8a"
     AND EXISTS "${_QNN_SHERPA_DIR}/libsherpa-onnx-c-api.so"
     AND NOT ONNX_SPEECH_FORCE_PLAIN
     AND (ONNX_SPEECH_USE_QNN STREQUAL "1"
          OR (ONNX_SPEECH_USE_QNN STREQUAL "" AND DEFINED ENV{QNN_ROOT})))
    set(_ANDROID_ABI_DIR "${_QNN_SHERPA_DIR}")
    set(_ANDROID_ORT_DIR "${ONNX_QNN_ORT_DIR}")
    set(_NITRO_QNN_PREBUILTS TRUE)
    message(NOTICE "🔧 QNN prebuilts selected for arm64-v8a (speech-android-qnn installed)")
  endif()

  # Which execution providers the linked libonnxruntime.so registers. Verified
  # on device (OrtApi::GetAvailableProviders):
  #   plain arm64-v8a  -> NNAPI, XNNPACK, CPU
  #   QNN arm64-v8a    -> QNN, XNNPACK, CPU   (NNAPI omitted: duplicate NodeAttrHelper)
  #   armeabi-v7a/x86  -> XNNPACK, CPU
  # ProviderSupport must not ask for an EP that is absent: ORT rejects the
  # session with "Unknown Provider Type" instead of falling back.
  set(_NITRO_HAS_NNAPI 0)
  if(ANDROID_ABI STREQUAL "arm64-v8a" AND NOT _NITRO_QNN_PREBUILTS)
    set(_NITRO_HAS_NNAPI 1)
  endif()
  target_compile_definitions(${PROJECT_NAME} PRIVATE NITRO_ONNX_HAS_NNAPI=${_NITRO_HAS_NNAPI})
  if(NOT EXISTS "${_ANDROID_ABI_DIR}")
    message(FATAL_ERROR
      "Missing sherpa-onnx Android libraries for ABI ${ANDROID_ABI} in "
      "${_ANDROID_ABI_DIR}. @react-native-nitro-onnx/speech-android must be "
      "installed (it is a dependency of this package)."
    )
  endif()

  add_library(sherpa-onnx-c-api SHARED IMPORTED)
  set_target_properties(sherpa-onnx-c-api PROPERTIES
    IMPORTED_LOCATION "${_ANDROID_ABI_DIR}/libsherpa-onnx-c-api.so"
  )

  add_library(onnxruntime SHARED IMPORTED)
  set_target_properties(onnxruntime PROPERTIES
    IMPORTED_LOCATION "${_ANDROID_ORT_DIR}/libonnxruntime.so"
  )

  target_link_libraries(${PROJECT_NAME}
    sherpa-onnx-c-api
    onnxruntime
    log
    # AAssetManager, used to extract the Hexagon Skel binaries from assets/qnn
    # into the app files dir so fastrpc can read them at runtime.
    android
  )
else()
  # Host static library layout. Mainly useful for local C++ development.
  # ../thirdparty/sherpa-onnx/lib is gitignored and rebuilt locally (see README);
  # it holds the sherpa-onnx 2.0.3 macOS static archives plus libonnxruntime.a.
  # kaldi-hmm-gmm / kaldi-native-io back the forced aligner that 2.0.3 compiles
  # into the core library unconditionally.
  link_directories("${_ONNX_LIB_DIR}")
  target_link_libraries(${PROJECT_NAME}
    sherpa-onnx-c-api
    sherpa-onnx-core
    kaldi-hmm-gmm-core
    kaldi-native-io-core
    onnxruntime
  )
endif()

if(ANDROID)
  # Skip CMake's pthread feature probe on Android. Bionic has pthread built-in
  # but lacks pthread_cancel; the probe fails under -Werror=implicit-function-declaration.
  set(THREADS_HAVE_PTHREAD_ARG FALSE)
  set(CMAKE_HAVE_LIBC_PTHREAD TRUE)
endif()
find_package(Threads REQUIRED)
target_link_libraries(${PROJECT_NAME} Threads::Threads)

# QNN runtime libraries are packaged by @react-native-nitro-onnx/runtime-android-qnn,
# not linked here. sherpa-onnx dlopen()s the QNN backend from the app's native
# library directory at runtime, so the SDK .so files only have to reach jniLibs.
if(QNN_ROOT)
  message(NOTICE "🔧 QNN execution provider enabled (QNN_ROOT=${QNN_ROOT})")
else()
  message(NOTICE "🔧 QNN execution provider disabled (set -DQNN_ROOT=... to enable)")
endif()

# NNAPI is compiled into the arm64-v8a prebuilts; nothing to package. Deprecated
# from Android 15 on, and the runtime may pick a CPU backend, so benchmark it.
if(ANDROID_ABI STREQUAL "arm64-v8a")
  message(NOTICE "🔧 NNAPI execution provider available on arm64-v8a (API 24+ loader, API 27+ driver)")
endif()
