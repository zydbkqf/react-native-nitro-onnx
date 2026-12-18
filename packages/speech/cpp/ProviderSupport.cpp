#include "ProviderSupport.hpp"

// Narrower ONNX Runtime builds omit NNAPI (the QNN variant cannot carry it, the
// 32-bit prebuilts are CPU-only). speech/android/CMakeLists.txt sets this from
// the prebuilt variant that is actually linked; standalone builds default to 0.
#ifndef NITRO_ONNX_HAS_NNAPI
#define NITRO_ONNX_HAS_NNAPI 0
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__ANDROID__)
#include <dirent.h>
#include <dlfcn.h>
#endif

namespace nitro_onnx {

std::string providerToString(const margelo::nitro::onnx::speech::SpeechProvider& provider) {
  using margelo::nitro::onnx::speech::SpeechProvider;
  switch (provider) {
    case SpeechProvider::CPU:
      return "cpu";
    case SpeechProvider::COREML:
      return "coreml";
    case SpeechProvider::QNN:
      return "qnn";
    case SpeechProvider::NNAPI:
      return "nnapi";
    case SpeechProvider::XNNPACK:
      return "xnnpack";
  }
  return "cpu";
}

#if defined(__ANDROID__)
namespace {
bool probeLibrary(const char* name) {
  void* handle = dlopen(name, RTLD_LAZY | RTLD_LOCAL);
  if (handle == nullptr) {
    return false;
  }
  dlclose(handle);
  return true;
}

bool fileExists(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) {
    return false;
  }
  std::fclose(f);
  return true;
}

// Directory that holds the versioned QNN package, e.g. /vendor/lib64/qnn_2_33.
// Vendor images ship exactly one version; keeping the lexicographically last
// one only matters on the odd device that carries several.
std::string findVersionedQnnDir() {
  static const char* kRoots[] = {"/vendor/lib64", "/vendor/lib", "/odm/lib64", "/system/lib64"};
  for (const char* root : kRoots) {
    DIR* dir = opendir(root);
    if (dir == nullptr) {
      continue;
    }
    std::string best;
    while (dirent* entry = readdir(dir)) {
      std::string name = entry->d_name;
      if (name.compare(0, 4, "qnn_") != 0) {
        continue;
      }
      std::string candidate = std::string(root) + "/" + name;
      if (candidate > best) {
        best = candidate;
      }
    }
    closedir(dir);
    if (!best.empty()) {
      return best;
    }
  }
  return {};
}

// Directory holding libQnnHtpV<ver>Skel.so, needed by the DSP side loader.
std::string findSkelDir() {
  static const char* kCandidates[] = {"/vendor/lib/rfsa/adsp", "/vendor/dsp",
                                      "/vendor/lib64", "/odm/lib/rfsa/adsp"};
  for (const char* candidate : kCandidates) {
    DIR* dir = opendir(candidate);
    if (dir == nullptr) {
      continue;
    }
    bool found = false;
    while (dirent* entry = readdir(dir)) {
      if (std::strncmp(entry->d_name, "libQnnHtpV", 10) == 0 &&
          std::strstr(entry->d_name, "Skel.so") != nullptr) {
        found = true;
        break;
      }
    }
    closedir(dir);
    if (found) {
      return candidate;
    }
  }
  return {};
}

QnnLibraryPaths resolveQnnLibraryPaths() {
  QnnLibraryPaths paths;

  // 1. Libraries bundled into the APK: the bare soname resolves through the
  //    app's own namespace, so hand QNN the soname and let the loader pick.
  if (probeLibrary("libQnnHtp.so") && probeLibrary("libQnnSystem.so")) {
    paths.backend = "libQnnHtp.so";
    paths.system = "libQnnSystem.so";
    paths.adspDir = findSkelDir();
    return paths;
  }

  // 2. Vendor image: versioned directory plus the rfsa adsp skeleton.
  std::string vendorDir = findVersionedQnnDir();
  if (vendorDir.empty()) {
    return paths;
  }
  std::string htpPath = vendorDir + "/libQnnHtp.so";
  std::string systemPath = vendorDir + "/libQnnSystem.so";
  if (!fileExists(htpPath) || !fileExists(systemPath)) {
    return paths;
  }
  paths.backend = htpPath;
  paths.system = systemPath;
  paths.adspDir = findSkelDir();
  return paths;
}

QnnLibraryPaths initQnnLibraryPaths() {
  QnnLibraryPaths paths = resolveQnnLibraryPaths();
  // QNN's DSP loader reads ADSP_LIBRARY_PATH to locate the skeleton; export it
  // once, without clobbering a value the host app already set.
  if (!paths.adspDir.empty() && std::getenv("ADSP_LIBRARY_PATH") == nullptr) {
    setenv("ADSP_LIBRARY_PATH", paths.adspDir.c_str(), 0);
  }
  if (paths.ok()) {
    std::fprintf(stderr, "[nitro-onnx] qnn: backend=%s system=%s adsp=%s\n", paths.backend.c_str(),
                 paths.system.c_str(), paths.adspDir.empty() ? "(none)" : paths.adspDir.c_str());
  }
  return paths;
}
}  // namespace
#endif

const QnnLibraryPaths& qnnLibraryPaths() {
#if defined(__ANDROID__)
  static const QnnLibraryPaths paths = initQnnLibraryPaths();
  return paths;
#else
  static const QnnLibraryPaths empty;
  return empty;
#endif
}

bool hasNnapiExecutionProvider() { return NITRO_ONNX_HAS_NNAPI != 0; }

bool isNnapiAvailable() {
#if defined(__ANDROID__)
  // Both halves matter: the linked libonnxruntime.so must register NNAPI, and the
  // device must expose the driver library it dlopen()s. Checking only the device
  // library makes the QNN build request a provider that does not exist there.
  static const bool available = hasNnapiExecutionProvider() && probeLibrary("libneuralnetworks.so");
  return available;
#else
  return false;
#endif
}

bool isQnnAvailable() {
#if defined(__ANDROID__)
  // Two things must hold: fastrpc (libcdsprpc.so) exists, which rules out
  // non-Qualcomm SoCs, and the host libraries resolve. A Qualcomm device whose
  // vendor image carries only the HTP stub fails at logCreate time instead.
  static const bool available = probeLibrary("libcdsprpc.so") && qnnLibraryPaths().ok();
  return available;
#else
  return false;
#endif
}

void logProviderDowngrade(const std::string& requested, const std::string& used, const char* why) {
  std::fprintf(stderr,
               "[nitro-onnx] provider \"%s\" requested but %s; using \"%s\" instead.\n",
               requested.c_str(), why, used.c_str());
}

std::string resolveProvider(std::string provider, bool explicitQnnLibs) {
  std::transform(provider.begin(), provider.end(), provider.begin(),
                 [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
  size_t start = provider.find_first_not_of(" \t\r\n");
  size_t end = provider.find_last_not_of(" \t\r\n");
  provider = start == std::string::npos ? "" : provider.substr(start, end - start + 1);

#if defined(__ANDROID__)
  if (provider == "nnapi" && !hasNnapiExecutionProvider()) {
    logProviderDowngrade(provider, "cpu",
                         "this ONNX Runtime build has no NNAPI execution provider "
                         "(the QNN variant and the 32-bit prebuilts omit it)");
    return "cpu";
  }
  if (provider == "nnapi" && !isNnapiAvailable()) {
    logProviderDowngrade(provider, "cpu",
                         "libneuralnetworks.so is not available on this device "
                         "(API < 27 or NNAPI removed)");
    return "cpu";
  }
  if (provider == "qnn" && !isQnnAvailable()) {
    // Fall back to whatever else this device can actually run instead of
    // failing the load outright.
    if (isNnapiAvailable()) {
      logProviderDowngrade(provider, "nnapi", "no usable QNN runtime was found on this device");
      return "nnapi";
    }
    logProviderDowngrade(provider, "cpu",
                         "no usable QNN runtime was found on this device and NNAPI is unusable");
    return "cpu";
  }
  if (provider == "qnn" && !explicitQnnLibs && qnnLibraryPaths().backend != "libQnnHtp.so" &&
      std::getenv("NITRO_ONNX_QNN_VENDOR") == nullptr) {
    // Vendor QNN images are version-coupled with whatever the libraries were
    // compiled against: a mismatched pair fails inside sherpa's QNN init,
    // which exits the process (SHERPA_ONNX_QNN_CHECK -> SHERPA_ONNX_EXIT), so
    // it must never be used speculatively. Opt in explicitly - by passing
    // qnnBackendLib/qnnSystemLib, by bundling the libraries into the APK, or
    // by setting NITRO_ONNX_QNN_VENDOR=1.
    if (isNnapiAvailable()) {
      logProviderDowngrade(provider, "nnapi",
                           "vendor QNN was found but is not confirmed compatible "
                           "(set NITRO_ONNX_QNN_VENDOR=1 or pass qnnBackendLib to enable)");
      return "nnapi";
    }
    logProviderDowngrade(provider, "cpu",
                         "vendor QNN was found but is not confirmed compatible "
                         "(set NITRO_ONNX_QNN_VENDOR=1 or pass qnnBackendLib to enable)");
    return "cpu";
  }
#endif
  return provider;
}

}  // namespace nitro_onnx
