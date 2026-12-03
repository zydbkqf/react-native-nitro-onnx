# Vendored image codecs.
#
# Every option is forced so the build stays static, quiet and free of tools,
# documentation and upstream tests: only the decode/encode entry points Vision
# calls are compiled. Sources are unmodified upstream releases; versions and
# licence text live in ../THIRD_PARTY_LICENSES and the root NOTICE.

# ---- libjpeg-turbo -----------------------------------------------------------
set(ENABLE_SHARED  FALSE CACHE BOOL "" FORCE)
set(ENABLE_STATIC  TRUE  CACHE BOOL "" FORCE)
set(WITH_TURBOJPEG FALSE CACHE BOOL "" FORCE)
set(WITH_TOOLS     FALSE CACHE BOOL "" FORCE)
set(WITH_DOC       FALSE CACHE BOOL "" FORCE)
set(WITH_JAVA      FALSE CACHE BOOL "" FORCE)
set(WITH_12BIT     FALSE CACHE BOOL "" FORCE)
# Android's x86 ABI would need NASM to assemble libjpeg-turbo's SIMD kernels, and
# NDK builds do not ship it. The C paths are bit-identical, only slower.
if(ANDROID)
  set(WITH_SIMD FALSE CACHE BOOL "" FORCE)
else()
  set(WITH_SIMD TRUE CACHE BOOL "" FORCE)
endif()
set(REQUIRE_SIMD   FALSE CACHE BOOL "" FORCE)
# Opt in to the one-line downstream modification documented at the upstream
# guard: build the vendored copy as a subdirectory instead of via
# ExternalProject_Add.
set(NITRO_ONNX_VENDORED_ADD_SUBDIRECTORY TRUE)
add_subdirectory(libjpeg-turbo EXCLUDE_FROM_ALL)

# ---- libpng ------------------------------------------------------------------
# libpng needs zlib. It is not vendored: every target platform ships one
# (iOS/macOS libz, Android's libz through the NDK), and vendoring a second zlib
# would only create duplicate symbols in a static framework.
set(PNG_SHARED FALSE CACHE BOOL "" FORCE)
set(PNG_STATIC TRUE  CACHE BOOL "" FORCE)
set(PNG_TESTS  FALSE CACHE BOOL "" FORCE)
set(PNG_TOOLS  FALSE CACHE BOOL "" FORCE)
add_subdirectory(libpng EXCLUDE_FROM_ALL)

# ---- libwebp -----------------------------------------------------------------
set(WEBP_BUILD_ANIM_UTILS FALSE CACHE BOOL "" FORCE)
set(WEBP_BUILD_CWEBP      FALSE CACHE BOOL "" FORCE)
set(WEBP_BUILD_DWEBP      FALSE CACHE BOOL "" FORCE)
set(WEBP_BUILD_GIF2WEBP   FALSE CACHE BOOL "" FORCE)
set(WEBP_BUILD_IMG2WEBP   FALSE CACHE BOOL "" FORCE)
set(WEBP_BUILD_VWEBP      FALSE CACHE BOOL "" FORCE)
set(WEBP_BUILD_WEBPINFO   FALSE CACHE BOOL "" FORCE)
set(WEBP_BUILD_WEBPMUX    FALSE CACHE BOOL "" FORCE)
set(WEBP_BUILD_EXTRAS     FALSE CACHE BOOL "" FORCE)
set(WEBP_LIBRARY_TYPE     STATIC CACHE STRING "" FORCE)
add_subdirectory(libwebp EXCLUDE_FROM_ALL)
