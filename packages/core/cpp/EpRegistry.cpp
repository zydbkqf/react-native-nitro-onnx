#include "internal/ep_registry.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

#if defined(__APPLE__)
// CoreML's provider factory predates the OrtEpDevice API, so Apple builds
// reference it directly. The macOS host runtime also exports this symbol; the
// name-based append below keeps the provider options path available there.
extern "C" OrtStatus* OrtSessionOptionsAppendExecutionProvider_CoreML(
    OrtSessionOptions* options, uint32_t coremlFlags);
#endif

#include "cpu_provider_factory.h"
#include "internal/api.hpp"
#include "internal/env_internal.hpp"

#if defined(__ANDROID__)
#include <dirent.h>
#include <dlfcn.h>
#endif

namespace nitro_onnx::core::detail {
namespace {

constexpr const char* kCpu = "CPUExecutionProvider";
constexpr const char* kXnnpack = "XNNPACKExecutionProvider";
constexpr const char* kCoreMl = "CoreMLExecutionProvider";
constexpr const char* kNnapi = "NnapiExecutionProvider";
constexpr const char* kQnn = "QNNExecutionProvider";

std::string canonicalProviderNameImpl(const std::string& name) {
  std::string compact;
  compact.reserve(name.size());
  for (char character : name) {
    if (character == '_' || character == '-' || character == ' ') {
      continue;
    }
    compact.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(character))));
  }
  // Exact names only: "notqnn" or "my_cpu_provider" must not be accepted just
  // because they contain a known provider name.
  if (compact == "cpu" || compact == "cpuexecutionprovider") {
    return kCpu;
  }
  if (compact == "xnnpack" || compact == "xnnpackexecutionprovider") {
    return kXnnpack;
  }
  if (compact == "coreml" || compact == "coremlexecutionprovider") {
    return kCoreMl;
  }
  if (compact == "nnapi" || compact == "nnapiexecutionprovider") {
    return kNnapi;
  }
  if (compact == "qnn" || compact == "qnnexecutionprovider") {
    return kQnn;
  }
  return {};
}

const std::vector<std::string>& compiledProviders() {
  static const std::vector<std::string> providers = [] {
    char** names = nullptr;
    int length = 0;
    throwStatus(api().GetAvailableProviders(&names, &length), Error::Code::InternalError,
                "list compiled execution providers");
    std::vector<std::string> result;
    result.reserve(static_cast<size_t>(length));
    for (int i = 0; i < length; ++i) {
      if (names[i] != nullptr) {
        result.emplace_back(names[i]);
      }
    }
    (void)api().ReleaseAvailableProviders(names, length);
    return result;
  }();
  return providers;
}

bool isCompiled(const std::string& canonical) {
  for (const auto& name : compiledProviders()) {
    if (canonicalProviderNameImpl(name) == canonical) {
      return true;
    }
  }
  return false;
}

struct DeviceSnapshot {
  const OrtEpDevice* device = nullptr;
  std::string canonicalName;
  std::string vendor;
  std::string hardware;
};

// Pointers inside OrtEpDevice are owned by the environment and live as long as
// it does, so the snapshot only needs to cache the handles.
const std::vector<DeviceSnapshot>& epDevices() {
  static const std::vector<DeviceSnapshot> devices = [] {
    const OrtEpDevice* const* raw = nullptr;
    size_t count = 0;
    OrtStatus* status = api().GetEpDevices(envHandle(), &raw, &count);
    if (status != nullptr) {
      // Builds without the modern EP API simply expose nothing here.
      api().ReleaseStatus(status);
      return std::vector<DeviceSnapshot>();
    }

    std::vector<DeviceSnapshot> result;
    result.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      const OrtEpDevice* device = raw[i];
      if (device == nullptr) {
        continue;
      }
      DeviceSnapshot snapshot;
      snapshot.device = device;
      const char* epName = api().EpDevice_EpName(device);
      snapshot.canonicalName = canonicalProviderNameImpl(epName != nullptr ? epName : "");
      const char* vendor = api().EpDevice_EpVendor(device);
      if (vendor != nullptr) {
        snapshot.vendor = vendor;
      }
      const OrtHardwareDevice* hardware = api().EpDevice_Device(device);
      if (hardware != nullptr) {
        switch (api().HardwareDevice_Type(hardware)) {
          case OrtHardwareDeviceType_NPU:
            snapshot.hardware = "NPU";
            break;
          case OrtHardwareDeviceType_GPU:
            snapshot.hardware = "GPU";
            break;
          case OrtHardwareDeviceType_CPU:
            snapshot.hardware = "CPU";
            break;
        }
        if (snapshot.vendor.empty()) {
          const char* hardwareVendor = api().HardwareDevice_Vendor(hardware);
          if (hardwareVendor != nullptr) {
            snapshot.vendor = hardwareVendor;
          }
        }
      }
      if (snapshot.canonicalName.empty()) {
        continue;
      }
      result.push_back(std::move(snapshot));
    }
    return result;
  }();
  return devices;
}

#if defined(__ANDROID__)
bool probeLibrary(const char* name) {
  void* handle = dlopen(name, RTLD_LAZY | RTLD_LOCAL);
  if (handle == nullptr) {
    return false;
  }
  dlclose(handle);
  return true;
}

bool probeAbsoluteLibrary(const std::string& path) {
  void* handle = dlopen(path.c_str(), RTLD_LAZY | RTLD_LOCAL);
  if (handle == nullptr) {
    return false;
  }
  dlclose(handle);
  return true;
}

// NNAPI is absent from the generic provider factory table; the Android ORT build
// only exposes it through its legacy C symbol. Resolve it lazily so a closure
// built without NNAPI (e.g. the QNN closure) does not take a link-time reference
// to a symbol it does not export.
using NnapiAppendFn = OrtStatus* (*)(OrtSessionOptions*, uint32_t);
NnapiAppendFn nnapiAppendSymbol() {
  static NnapiAppendFn fn = reinterpret_cast<NnapiAppendFn>(
      dlsym(RTLD_DEFAULT, "OrtSessionOptionsAppendExecutionProvider_Nnapi"));
  return fn;
}

bool fileExists(const std::string& path) {
  FILE* file = std::fopen(path.c_str(), "rb");
  if (file == nullptr) {
    return false;
  }
  std::fclose(file);
  return true;
}

std::string findVersionedQnnDir() {
  static const char* roots[] = {"/vendor/lib64", "/vendor/lib", "/odm/lib64", "/system/lib64"};
  for (const char* root : roots) {
    DIR* directory = opendir(root);
    if (directory == nullptr) {
      continue;
    }
    std::string best;
    while (dirent* entry = readdir(directory)) {
      const std::string name = entry->d_name;
      if (name.compare(0, 4, "qnn_") != 0) {
        continue;
      }
      const std::string candidate = std::string(root) + "/" + name;
      if (candidate > best) {
        best = candidate;
      }
    }
    closedir(directory);
    if (!best.empty()) {
      return best;
    }
  }
  return {};
}

bool directoryHasHtpSkel(const std::string& path) {
  DIR* directory = opendir(path.c_str());
  if (directory == nullptr) {
    return false;
  }
  bool found = false;
  while (dirent* entry = readdir(directory)) {
    if (std::strncmp(entry->d_name, "libQnnHtpV", 10) == 0 &&
        std::strstr(entry->d_name, "Skel.so") != nullptr) {
      found = true;
      break;
    }
  }
  closedir(directory);
  return found;
}

// ADSP_LIBRARY_PATH is written by the QNN probe and read again by the
// custom-backend path, possibly from another thread. POSIX does not make a
// setenv safe against a concurrent getenv, so this module serializes its own
// accesses; a host writing the variable behind our back is out of reach.
std::recursive_mutex& envMutex() {
  static std::recursive_mutex mutex;
  return mutex;
}

// ADSP_LIBRARY_PATH lists several search directories separated by ';' on
// Android. A non-empty value only proves the variable was set, so every entry
// is checked for an actual HTP skel instead of trusting the string. This scans a
// value already copied under the env lock; environmentHasHtpSkel is the wrapper
// that reads the variable first.
bool skelInAdspValue(const std::string& value) {
  size_t start = 0;
  while (start <= value.size()) {
    const size_t separator = value.find(';', start);
    const size_t end = separator == std::string::npos ? value.size() : separator;
    const std::string dir = value.substr(start, end - start);
    if (!dir.empty() && directoryHasHtpSkel(dir)) {
      return true;
    }
    if (separator == std::string::npos) {
      break;
    }
    start = separator + 1;
  }
  return false;
}

bool environmentHasHtpSkel() {
  std::string value;
  {
    std::lock_guard<std::recursive_mutex> lock(envMutex());
    const char* adsp = std::getenv("ADSP_LIBRARY_PATH");
    if (adsp == nullptr) {
      return false;
    }
    value = adsp;
  }
  return skelInAdspValue(value);
}

std::string findSkelDir() {
  static const char* candidates[] = {"/vendor/lib/rfsa/adsp", "/vendor/dsp", "/vendor/lib64",
                                     "/odm/lib/rfsa/adsp"};
  for (const char* candidate : candidates) {
    if (directoryHasHtpSkel(candidate)) {
      return candidate;
    }
  }
  return {};
}

// An app that bundles its own QAIRT has to supply a skel from the same build:
// the vendor image only carries one for the version it shipped, and a mismatched
// pair fails backendCreate with QNN_COMMON_ERROR_INCOMPATIBLE_BINARIES. The app
// copy therefore wins over the vendor directories and overrides their preset.
std::string appSkelDir() {
  const char* explicitDir = std::getenv("NITRO_ONNX_QNN_SKEL_DIR");
  if (explicitDir != nullptr && *explicitDir != '\0' && directoryHasHtpSkel(explicitDir)) {
    return explicitDir;
  }
  // The files dir is not visible to native code, so the package name comes from
  // the process command line; /data/data is a symlink to /data/user/0.
  char commandLine[256] = {};
  FILE* file = std::fopen("/proc/self/cmdline", "rb");
  if (file == nullptr) {
    return {};
  }
  const size_t length = std::fread(commandLine, 1, sizeof(commandLine) - 1, file);
  std::fclose(file);
  if (length == 0) {
    return {};
  }
  const std::string package(commandLine, std::strlen(commandLine));
  if (package.empty() || package.find('/') != std::string::npos) {
    return {};
  }
  // /data/user/0 is where QnnSkelInstaller and core's own default live;
  // /data/user_de is the device-protected files dir speech extracts into, so a
  // speech build's copy is found instead of falling back to the vendor Skel.
  static const char* templates[] = {"/data/user/0/%s/files/qnn", "/data/user_de/0/%s/files/qnn",
                                    "/data/data/%s/files/qnn"};
  for (const char* pattern : templates) {
    char buffer[320];
    std::snprintf(buffer, sizeof(buffer), pattern, package.c_str());
    if (directoryHasHtpSkel(buffer)) {
      return buffer;
    }
  }
  return {};
}

// QNN availability is staged, not a single "two .so files exist" check. The
// fields mirror the probe states reported to callers: libraries located,
// fastrpc present, an HTP skel located (vendor image or app-provided
// ADSP_LIBRARY_PATH), and whether the backend and system libraries provably
// came from one vendor directory. A soname-only load leaves that relation
// unknown rather than assumed. Version compatibility itself is not inspected:
// there is no symbol-level version API in the shipped libraries, so core never
// claims it.
struct QnnPaths {
  std::string backend;
  std::string system;
  std::string adsp;
  bool skelFromSystem = false;
  bool skelFromEnvironment = false;
  bool skelFromApp = false;
  // File existence is not runtime availability. When the libraries come from a
  // vendor directory, this records whether dlopen on the absolute paths worked
  // in this process.
  bool librariesLoadable = false;
  bool backendIsAbsolute = false;
  // Both files were found in one vendor version directory. This is a location
  // fact, not proof that the runtime loads exactly those files.
  bool sameDirectoryLocated = false;

  bool ok() const { return !backend.empty() && !system.empty(); }
};

const bool& fastRpcAvailable() {
  static const bool available = probeLibrary("libcdsprpc.so");
  return available;
}

const QnnPaths& qnnPaths() {
  static const QnnPaths paths = [] {
    QnnPaths result;
    if (probeLibrary("libQnnHtp.so") && probeLibrary("libQnnSystem.so")) {
      result.backend = "libQnnHtp.so";
      result.system = "libQnnSystem.so";
      result.librariesLoadable = true;
      result.adsp = findSkelDir();
    } else {
      const std::string vendorDir = findVersionedQnnDir();
      if (!vendorDir.empty()) {
        const std::string backend = vendorDir + "/libQnnHtp.so";
        const std::string system = vendorDir + "/libQnnSystem.so";
        if (fileExists(backend) && fileExists(system)) {
          result.backend = backend;
          result.system = system;
          result.backendIsAbsolute = true;
          // Both found inside one vendor version directory, but only a real
          // load proves this process may use them.
          result.sameDirectoryLocated = true;
          result.librariesLoadable = probeAbsoluteLibrary(backend) && probeAbsoluteLibrary(system);
          result.adsp = findSkelDir();
        }
      }
    }

    // The app copy only pairs with the bundled backend. When the backend comes
    // from a vendor directory, that directory's own Skel is the matching one.
    if (result.ok() && !result.backendIsAbsolute) {
      const std::string appDir = appSkelDir();
      if (!appDir.empty()) {
        // The bundled skel pairs with the bundled backend, so it replaces the
        // vendor one even when the vendor directory has a skel of its own.
        result.adsp = appDir;
        result.skelFromApp = true;
      }
    }

    if (result.ok() && !result.adsp.empty()) {
      result.skelFromSystem = true;
      // Read and write in one critical section: the variable is ours to
      // advertise only while nobody else is inside it.
      const std::lock_guard<std::recursive_mutex> lock(envMutex());
      const char* existing = std::getenv("ADSP_LIBRARY_PATH");
      if (result.skelFromApp) {
        setenv("ADSP_LIBRARY_PATH", result.adsp.c_str(), 1);
        std::fprintf(stderr,
                     "[nitro-onnx] ADSP_LIBRARY_PATH overridden to app-bundled skel %s\n",
                     result.adsp.c_str());
      } else if (existing == nullptr || *existing == '\0') {
        // An empty value is as good as unset: leaving it would advertise a skel
        // directory that the DSP never searches.
        setenv("ADSP_LIBRARY_PATH", result.adsp.c_str(), 1);
        std::fprintf(stderr, "[nitro-onnx] ADSP_LIBRARY_PATH set to %s\n", result.adsp.c_str());
      } else {
        std::fprintf(stderr,
                     "[nitro-onnx] keeping the app-provided ADSP_LIBRARY_PATH, skel found at %s\n",
                     result.adsp.c_str());
      }
    } else if (result.ok()) {
      std::string existing;
      {
        const std::lock_guard<std::recursive_mutex> lock(envMutex());
        const char* env = std::getenv("ADSP_LIBRARY_PATH");
        if (env != nullptr) {
          existing = env;
        }
      }
      if (!existing.empty()) {
        // A set variable is not a usable skel path: at least one entry must
        // actually contain a libQnnHtpV*Skel.so. Scan the value copied under
        // the lock, so no second getenv races with a concurrent setenv.
        if (skelInAdspValue(existing)) {
          result.skelFromEnvironment = true;
          std::fprintf(stderr,
                       "[nitro-onnx] no vendor HTP skel found, relying on ADSP_LIBRARY_PATH=%s\n",
                       existing.c_str());
        } else {
          std::fprintf(stderr,
                       "[nitro-onnx] ADSP_LIBRARY_PATH=%s contains no libQnnHtpV*Skel.so\n",
                       existing.c_str());
        }
      }
    }
    return result;
  }();
  return paths;
}
#endif

// Availability is staged rather than one boolean. The three stages answer
// different questions and can fail independently:
//  - factoryRegistered: the compiled runtime exposes an append entry for this EP;
//  - devicePresent: the vendor device / libraries are present and loadable here;
//  - appendReady: the EP can be appended to options (probe append passed, or
//    inferred from the two stages above for the legacy-factory EPs).
// `available()` is the derived conjunction kept for the existing probe and
// append path; the staged flags record which stage failed so an uncompiled
// build, a missing device/library and an init failure are not collapsed.
struct EpAvailability {
  bool factoryRegistered = false;
  bool devicePresent = false;
  bool appendReady = false;
  std::string reason;

  bool available() const { return factoryRegistered && devicePresent && appendReady; }
};

// Records the first failing stage's message; later failures do not overwrite it.
void recordReason(EpAvailability& availability, std::string reason) {
  if (availability.reason.empty()) {
    availability.reason = std::move(reason);
  }
}

#if TARGET_OS_IPHONE
// COREML_FLAG_CREATE_MLPROGRAM bit (coreml_provider_factory.h 0x010).
constexpr std::uint32_t kCoremlFlagCreateMlProgram = 0x010;

// Maps the CoreML options the legacy iOS factory accepts onto its flags integer.
// Only ModelFormat is translated; other legacy keys are rejected here instead of
// being dropped. Returns false on an unsupported key/value; `unsupported` carries
// the offending entry for the probe reason.
bool coremlLegacyFlags(const std::vector<ProviderOption>& options,
                       std::uint32_t& flags, std::string& unsupported) {
  flags = 0;
  for (const auto& option : options) {
    if (option.key == "ModelFormat") {
      if (option.value == "MLProgram") {
        flags |= kCoremlFlagCreateMlProgram;
      } else if (option.value != "NeuralNetwork") {
        unsupported = option.key + "=" + option.value;
        return false;
      }
    } else {
      unsupported = option.key;
      return false;
    }
  }
  return true;
}
#endif

#if defined(__ANDROID__)
std::string siblingLibrary(const std::string& library, const std::string& name) {
  const size_t slash = library.rfind('/');
  if (slash == std::string::npos) {
    return name;
  }
  return library.substr(0, slash + 1) + name;
}

std::string optionValue(const std::vector<ProviderOption>& options, const std::string& key) {
  for (const auto& option : options) {
    if (option.key == key) {
      return option.value;
    }
  }
  return {};
}
#endif
// XNNPACK has no dedicated factory symbol and 1.28 does not expose an
// OrtEpDevice for it, so the only runtime evidence is whether the append call
// succeeds. Appending to a throwaway session options creates no device and no
// session, which makes it a safe probe. It reports the runtime build, not a
// per-device capability: XNNPACK runs on the CPU.
EpAvailability xnnpackAvailability() {
  static const EpAvailability availability = [] {
    EpAvailability result;
    // XNNPACK runs on the CPU; it has no vendor device, so device presence holds.
    result.devicePresent = true;

    OrtSessionOptions* options = nullptr;
    OrtStatus* status = api().CreateSessionOptions(&options);
    if (status != nullptr) {
      // An env/API error opening options is collapsed into the same probe-failure
      // slot: the C API exposes no distinct "factory gap" vs "init/API error"
      // state, so the ORT message stays in `reason` and the coarse state holds.
      recordReason(result,
                   std::string("could not create session options: ") + api().GetErrorMessage(status));
      api().ReleaseStatus(status);
      return result;
    }

    status = api().SessionOptionsAppendExecutionProvider(options, "XNNPACK", nullptr, nullptr, 0);
    api().ReleaseSessionOptions(options);
    if (status != nullptr) {
      recordReason(result, api().GetErrorMessage(status));
      api().ReleaseStatus(status);
      return result;
    }
    // The real append to throwaway options proves both registration and readiness.
    result.factoryRegistered = true;
    result.appendReady = true;
    return result;
  }();
  return availability;
}

EpAvailability availabilityFor(const std::string& canonical,
                               const std::vector<ProviderOption>& options) {
  // QNN (Android) and the iOS CoreML option gate inspect options below; other
  // platforms leave the parameter unused.
  (void)options;
  if (canonical == kCpu) {
    EpAvailability a;
    a.factoryRegistered = true;
    a.devicePresent = true;
    a.appendReady = true;
    return a;
  }

  if (canonical == kXnnpack) {
    return xnnpackAvailability();
  }

  const bool compiled = isCompiled(canonical);

  if (canonical == kCoreMl) {
    EpAvailability a;
#if defined(__APPLE__)
    a.devicePresent = true;
    a.factoryRegistered = compiled;
    if (!compiled) {
      recordReason(a, "CoreML is not compiled into this ONNX Runtime build");
      return a;
    }
#if TARGET_OS_IPHONE
    // The iOS legacy factory takes a flags integer. ModelFormat is translated to
    // its flags bit; any other CoreML key/value is rejected here rather than
    // dropped. The append path applies the same check, so the standalone probe
    // and real session creation agree on the unsupported configuration.
    {
      std::uint32_t flags = 0;
      std::string unsupported;
      if (!coremlLegacyFlags(options, flags, unsupported)) {
        a.appendReady = false;
        recordReason(a, "legacy CoreML factory on iOS does not accept option " + unsupported);
        return a;
      }
    }
#endif
    a.appendReady = true;
#else
    recordReason(a, "CoreML is only available on Apple platforms");
#endif
    return a;
  }

  if (canonical == kNnapi) {
    EpAvailability a;
#if defined(__ANDROID__)
    a.factoryRegistered = nnapiAppendSymbol() != nullptr;
    if (!a.factoryRegistered) {
      recordReason(a, "NNAPI is not compiled into this ONNX Runtime build");
      return a;
    }
    a.devicePresent = probeLibrary("libneuralnetworks.so");
    if (!a.devicePresent) {
      recordReason(a, "libneuralnetworks.so is not loadable on this device");
      return a;
    }
    a.appendReady = true;
#else
    recordReason(a, "NNAPI is only available on Android");
#endif
    return a;
  }

  if (canonical == kQnn) {
    EpAvailability a;
#if defined(__ANDROID__)
    a.factoryRegistered = compiled;
    if (!compiled) {
      recordReason(a, "QNN is not compiled into this ONNX Runtime build");
      return a;
    }
    if (!fastRpcAvailable()) {
      a.devicePresent = false;
      recordReason(a, "libcdsprpc.so is missing, this is not a Qualcomm device");
      return a;
    }

    // A caller-provided backend_path is authoritative: probe the library the
    // caller named instead of requiring core's vendor discovery to succeed.
    const std::string customBackend = optionValue(options, "backend_path");
    if (!customBackend.empty()) {
      if (!probeAbsoluteLibrary(customBackend)) {
        a.devicePresent = false;
        recordReason(a, "QNN backend_path \"" + customBackend +
                           "\" cannot be loaded by this process (vendor namespace or SELinux "
                           "restriction)");
        return a;
      }
      // ORT derives the system library from backend_path: an absolute path is read
      // as "same directory, then load", a bare soname is handed to the linker
      // namespace. So only a path with a directory may be checked on disk; a soname
      // must be probed with dlopen, since fileExists would stat the working directory.
      if (customBackend.find('/') != std::string::npos) {
        const std::string customSystem = siblingLibrary(customBackend, "libQnnSystem.so");
        if (!fileExists(customSystem)) {
          a.devicePresent = false;
          recordReason(a, "libQnnSystem.so was not found next to the provided backend_path \"" +
                             customBackend + "\"");
          return a;
        }
        if (!probeAbsoluteLibrary(customSystem)) {
          a.devicePresent = false;
          recordReason(a, customSystem + " cannot be loaded by this process");
          return a;
        }
      } else if (!probeLibrary("libQnnSystem.so")) {
        a.devicePresent = false;
        recordReason(a,
                "libQnnSystem.so cannot be resolved by soname; pass an absolute backend_path "
                "next to a bundled libQnnSystem.so");
        return a;
      }
      // Pair the caller's backend with an app-bundled skel when one exists: the
      // vendor skel belongs to whatever version the image shipped. A backend
      // named from a vendor directory keeps that directory's own skel instead.
      const bool vendorBackend = customBackend.compare(0, 7, "/vendor") == 0 ||
                                 customBackend.compare(0, 5, "/odm/") == 0 ||
                                 customBackend.compare(0, 8, "/system/") == 0;
      const std::string appDir = vendorBackend ? std::string() : appSkelDir();
      if (!appDir.empty()) {
        const std::lock_guard<std::recursive_mutex> lock(envMutex());
        setenv("ADSP_LIBRARY_PATH", appDir.c_str(), 1);
        std::fprintf(stderr,
                     "[nitro-onnx] ADSP_LIBRARY_PATH overridden to app-bundled skel %s\n",
                     appDir.c_str());
      }
      const bool skelFound = !appDir.empty() || environmentHasHtpSkel() || !findSkelDir().empty();
      if (!skelFound) {
        a.devicePresent = false;
        recordReason(a,
                "no HTP skel found; set ADSP_LIBRARY_PATH to a directory holding "
                "libQnnHtpV*Skel.so");
        return a;
      }
      std::fprintf(stderr,
                   "[nitro-onnx] QNN ready (caller-provided backend_path %s); QNN version "
                   "compatibility is not verified\n",
                   customBackend.c_str());
      a.devicePresent = true;
      a.appendReady = true;
      return a;
    }

    const QnnPaths& paths = qnnPaths();
    if (!paths.ok()) {
      a.devicePresent = false;
      recordReason(a,
              "libQnnHtp.so / libQnnSystem.so were not found; bundle QAIRT or use the vendor image");
      return a;
    }
    if (!paths.librariesLoadable) {
      a.devicePresent = false;
      recordReason(a,
              "QNN libraries exist at " + paths.backend +
                  " but this process cannot load them (vendor namespace or SELinux restriction)");
      return a;
    }
    if (!paths.skelFromSystem && !paths.skelFromEnvironment) {
      a.devicePresent = false;
      recordReason(a,
              "no HTP skel found (libQnnHtpV*Skel.so); bundle QAIRT in the APK or set "
              "ADSP_LIBRARY_PATH");
      return a;
    }
    std::fprintf(stderr,
                 "[nitro-onnx] QNN ready (%s); QNN version compatibility is not verified\n",
                 paths.sameDirectoryLocated
                     ? "backend/system located in one vendor directory"
                     : "backend/system resolved by soname, common origin unknown");
    a.devicePresent = true;
    a.appendReady = true;
#else
    recordReason(a, "QNN is only available on Android");
#endif
    return a;
  }

  EpAvailability a;
  recordReason(a, "unsupported execution provider");
  return a;
}

void warnDowngrade(const std::string& requested, const std::string& reason) {
  std::fprintf(stderr, "[nitro-onnx] execution provider \"%s\" not used: %s\n", requested.c_str(),
               reason.c_str());
}

void appendCpu(OrtSessionOptions* options) {
  throwStatus(OrtSessionOptionsAppendExecutionProvider_CPU(options, 1),
              Error::Code::ProviderInitializationFailed, "append CPU execution provider");
}

struct OptionPointers {
  std::vector<const char*> keys;
  std::vector<const char*> values;
};

OptionPointers optionPointers(const std::vector<ProviderOption>& options) {
  OptionPointers result;
  result.keys.reserve(options.size());
  result.values.reserve(options.size());
  for (const auto& option : options) {
    result.keys.push_back(option.key.c_str());
    result.values.push_back(option.value.c_str());
  }
  return result;
}

// When QNN was located through an absolute vendor path, ONNX Runtime has no
// reason to guess that path, so pass it as backend_path unless the caller
// already chose a backend explicitly. The system library is resolved by QNN
// next to the backend.
std::vector<ProviderOption> effectiveOptions(const std::string& canonical,
                                             const EpPreference& preference) {
  (void)canonical;  // only Android resolves QNN through an absolute vendor path
#if defined(__ANDROID__)
  if (canonical == kQnn) {
    const QnnPaths& paths = qnnPaths();
    if (paths.backendIsAbsolute && paths.librariesLoadable) {
      // ORT rejects backend_type together with backend_path, so an explicit type
      // keeps the caller's configuration untouched and the path is only injected
      // when neither key is present.
      if (optionValue(preference.options, "backend_path").empty() &&
          optionValue(preference.options, "backend_type").empty()) {
        std::vector<ProviderOption> copy = preference.options;
        copy.push_back({"backend_path", paths.backend});
        return copy;
      }
    }
  }
#endif
  return preference.options;
}

void appendProvider(const std::string& canonical, const EpPreference& preference,
                    OrtSessionOptions* options) {
  const std::vector<ProviderOption> effective = effectiveOptions(canonical, preference);
  const OptionPointers pointers = optionPointers(effective);
  const char* const* keys = pointers.keys.empty() ? nullptr : pointers.keys.data();
  const char* const* values = pointers.values.empty() ? nullptr : pointers.values.data();
  const size_t optionCount = effective.size();

  // XNNPACK is configured through the name-based append. It is the documented
  // entry point for it and works whether or not the runtime registers a device.
  if (canonical == kXnnpack) {
    throwStatus(api().SessionOptionsAppendExecutionProvider(options, "XNNPACK", keys, values,
                                                            optionCount),
                Error::Code::ProviderInitializationFailed, "append XNNPACK", preference.name);
    return;
  }

  std::vector<const OrtEpDevice*> devices;
  for (const auto& snapshot : epDevices()) {
    if (snapshot.canonicalName == canonical) {
      devices.push_back(snapshot.device);
    }
  }

  if (!devices.empty()) {
    throwStatus(api().SessionOptionsAppendExecutionProvider_V2(
                    options, envHandle(), devices.data(), devices.size(), keys, values,
                    optionCount),
                Error::Code::ProviderInitializationFailed, "append " + canonical,
                preference.name);
    return;
  }

#if defined(__APPLE__)
  if (canonical == kCoreMl) {
#if TARGET_OS_IPHONE
    // iOS ships the legacy factory, which predates the OrtEpDevice API and takes
    // a flags integer. ModelFormat is translated to its flags bit; an unsupported
    // option was already rejected by the availabilityFor probe, so re-deriving
    // the flags here keeps the append path self-contained.
    {
      std::uint32_t flags = 0;
      std::string unsupported;
      if (!coremlLegacyFlags(preference.options, flags, unsupported)) {
        throw Error(Error::Code::InvalidArgument,
                    "CoreML legacy factory on iOS does not accept option " + unsupported,
                    preference.name);
      }
      throwStatus(OrtSessionOptionsAppendExecutionProvider_CoreML(options, flags),
                  Error::Code::ProviderInitializationFailed, "append CoreML", preference.name);
    }
#else
    // macOS host has no OrtEpDevice but the name-based factory is compiled in
    // and accepts the bare CoreML option keys (MLComputeUnits, ModelFormat, ...).
    throwStatus(api().SessionOptionsAppendExecutionProvider(options, "CoreML", keys, values,
                                                            optionCount),
                Error::Code::ProviderInitializationFailed, "append CoreML", preference.name);
#endif
    return;
  }
#endif
#if defined(__ANDROID__)
  if (canonical == kNnapi) {
    // The generic factory table does not list NNAPI, so a name-based append is
    // rejected as an unknown provider. The legacy C symbol is the only working
    // entry point; it takes flags rather than key/value options, so any caller
    // options are dropped on this path.
    if (auto append = nnapiAppendSymbol()) {
      if (!preference.options.empty()) {
        std::fprintf(stderr,
                     "[nitro-onnx] NNAPI legacy append ignores %zu option(s); the legacy "
                     "C symbol accepts flags only\n",
                     preference.options.size());
      }
      throwStatus(append(options, 0), Error::Code::ProviderInitializationFailed,
                  "append NNAPI", preference.name);
    } else {
      throwStatus(api().SessionOptionsAppendExecutionProvider(options, "Nnapi", keys, values,
                                                              optionCount),
                  Error::Code::ProviderInitializationFailed, "append NNAPI", preference.name);
    }
    return;
  }

  if (canonical == kQnn) {
    // QNN is a statically linked EP with no legacy factory symbol or OrtEpDevice
    // in this build; ONNX Runtime exposes it through the name-based append, which
    // prefixes the options with "ep.<name>." for the QNN factory to unwrap.
    throwStatus(api().SessionOptionsAppendExecutionProvider(options, "QNN", keys, values,
                                                            optionCount),
                Error::Code::ProviderInitializationFailed, "append QNN", preference.name);
    return;
  }
#endif

  throw Error(Error::Code::ProviderInitializationFailed,
              canonical + " exposes no OrtEpDevice in this ONNX Runtime build and has no legacy "
                           "provider factory",
              preference.name);
}

}  // namespace

// QNN rejects both `backend_type` and `backend_path` in one session (ORT throws
// "Only one of ... should be set"). Validates a single QNN preference's options
// up front and throws InvalidArgument on a conflict, so the bad configuration is
// reported before availability probing instead of surfacing as an opaque QNN
// initialization failure. Other providers are not inspected.
void validateQnnOptions(const EpPreference& preference) {
  const std::string canonical = canonicalProviderName(preference.name);
  if (canonical != "QNNExecutionProvider") {
    return;
  }
  bool hasType = false;
  bool hasPath = false;
  for (const auto& option : preference.options) {
    hasType = hasType || option.key == "backend_type";
    hasPath = hasPath || option.key == "backend_path";
  }
  if (hasType && hasPath) {
    throw Error(Error::Code::InvalidArgument,
                "QNN options set both \"backend_type\" and \"backend_path\"; ORT accepts only "
                "one. Pick backend_type=\"htp\" or an explicit backend_path.",
                preference.name);
  }
}

void validateStrictCpuConflict(const SessionOptions& options) {
  if (!cpuFallbackDisabled(options)) {
    return;
  }
  for (const auto& preference : options.executionProviders) {
    if (canonicalProviderName(preference.name) == "CPUExecutionProvider") {
      throw Error(Error::Code::InvalidArgument,
                  "CPU execution provider is listed but session.disable_cpu_ep_fallback=1; the two "
                  "conflict. Strict mode keeps CPU off the EP list so unsupported nodes fail "
                  "session creation.");
    }
  }
}

ProviderProbe probeProvider(const std::string& canonicalName,
                            const std::vector<ProviderOption>& options) {
  ProviderProbe probe;
  probe.compiled = isCompiled(canonicalName);
  const EpAvailability availability = availabilityFor(canonicalName, options);
  probe.factoryRegistered = availability.factoryRegistered;
  probe.devicePresent = availability.devicePresent;
  probe.appendReady = availability.appendReady;
  probe.available = availability.available();
  probe.reason = availability.reason;
  for (const auto& device : epDevices()) {
    if (device.canonicalName != canonicalName) {
      continue;
    }
    probe.vendor = device.vendor;
    probe.device = device.hardware;
  }
  if (canonicalName == kXnnpack && probe.device.empty()) {
    probe.device = "CPU";
  }

  // The standalone probe only resolves two reachable levels: all gates pass
  // (Ready) or some gate failed (RegistrationFailed). The C API exposes no
  // structured registration/init status, so it cannot tell a missing factory
  // from a present-but-rejected append or a present-but-uninitialized backend;
  // that distinction stays with the real session-creation path, which is the
  // only place Registered / InitializationFailed are produced. Ready means
  // ready to append to a session, not that a node ran on the accelerator.
  if (probe.factoryRegistered && probe.devicePresent && probe.appendReady) {
    probe.runtimeState = EpRuntimeState::Ready;
  } else {
    probe.runtimeState = EpRuntimeState::RegistrationFailed;
  }
  return probe;
}

std::string canonicalProviderName(const std::string& name) {
  const std::string canonical = canonicalProviderNameImpl(name);
  if (canonical.empty()) {
    throw Error(Error::Code::InvalidArgument, "unknown execution provider: \"" + name + "\"");
  }
  return canonical;
}

void appendExecutionProviders(const SessionOptions& options, OrtSessionOptions* ortOptions,
                              const std::vector<std::string>& skipped) {
  const bool strict = cpuFallbackDisabled(options);

  std::unordered_set<std::string> seen;
  for (const auto& preference : options.executionProviders) {
    const std::string canonical = canonicalProviderName(preference.name);
    if (!seen.insert(canonical).second) {
      throw Error(Error::Code::InvalidArgument,
                  "execution provider " + canonical + " is configured twice");
    }
    validateQnnOptions(preference);
  }
  validateStrictCpuConflict(options);

  bool cpuAppended = false;

  for (const auto& preference : options.executionProviders) {
    const std::string canonical = canonicalProviderName(preference.name);

    if (!preference.required &&
        std::find(skipped.begin(), skipped.end(), canonical) != skipped.end()) {
      continue;
    }

    if (canonical == kCpu) {
      appendCpu(ortOptions);
      cpuAppended = true;
      continue;
    }

    const EpAvailability availability = availabilityFor(canonical, preference.options);
    if (!availability.available()) {
      if (preference.required) {
        throw Error(Error::Code::ProviderUnavailable,
                    canonical + " is not available: " + availability.reason, preference.name);
      }
      warnDowngrade(preference.name, availability.reason);
      continue;
    }

    try {
      appendProvider(canonical, preference, ortOptions);
    } catch (const Error& error) {
      if (preference.required) {
        throw Error(Error::Code::ProviderInitializationFailed,
                    canonical + " could not be initialized: " + error.what(), preference.name,
                    error.ortErrorCode());
      }
      warnDowngrade(preference.name, error.what());
    }
  }

  // Normal mode appends CPU as the final fallback. Strict mode leaves CPU off
  // the list: any node the target EP cannot take must fail session creation
  // rather than run on the CPU EP.
  if (!cpuAppended && !strict) {
    appendCpu(ortOptions);
  }
}

std::vector<std::string> queryActiveProviders(const OrtSession* session, size_t inputCount,
                                              size_t outputCount) {
  std::vector<std::string> providers;

  auto collect = [&providers](const OrtEpDevice* const* devices, size_t count) {
    for (size_t i = 0; i < count; ++i) {
      if (devices[i] == nullptr) {
        continue;
      }
      const char* name = api().EpDevice_EpName(devices[i]);
      if (name == nullptr || *name == '\0') {
        continue;
      }
      if (std::find(providers.begin(), providers.end(), name) == providers.end()) {
        providers.emplace_back(name);
      }
    }
  };

  if (inputCount > 0) {
    std::vector<const OrtEpDevice*> devices(inputCount, nullptr);
    OrtStatus* status = api().SessionGetEpDeviceForInputs(session, devices.data(), inputCount);
    if (status == nullptr) {
      collect(devices.data(), inputCount);
    } else {
      api().ReleaseStatus(status);
    }
  }

  if (outputCount > 0) {
    std::vector<const OrtEpDevice*> devices(outputCount, nullptr);
    OrtStatus* status = api().SessionGetEpDeviceForOutputs(session, devices.data(), outputCount);
    if (status == nullptr) {
      collect(devices.data(), outputCount);
    } else {
      api().ReleaseStatus(status);
    }
  }

  return providers;
}

}  // namespace nitro_onnx::core::detail

namespace nitro_onnx::core {

ProviderInfo probeProvider(const std::string& name, const std::vector<ProviderOption>& options) {
  const std::string canonical = detail::canonicalProviderName(name);
  const detail::ProviderProbe probe = detail::probeProvider(canonical, options);
  ProviderInfo info;
  info.name = canonical;
  info.available = probe.available;
  info.reason = probe.reason;
  info.vendor = probe.vendor;
  info.device = probe.device;
  return info;
}

std::vector<ProviderInfo> listProviders() {
  std::vector<ProviderInfo> providers;
  providers.reserve(5);

  const std::vector<std::string> names = {"cpu", "xnnpack", "coreml", "nnapi", "qnn"};
  for (const auto& name : names) {
    providers.push_back(probeProvider(name, {}));
  }
  return providers;
}

}  // namespace nitro_onnx::core
