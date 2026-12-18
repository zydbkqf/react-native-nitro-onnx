#pragma once

#include <string>

#include "SpeechProvider.hpp"

namespace nitro_onnx {

/** Converts the Nitro enum back to the native provider string used by sherpa/ORT. */
std::string providerToString(const margelo::nitro::onnx::speech::SpeechProvider& provider);

/**
 * Where the QNN runtime libraries live on this device.
 *
 * QAIRT is normally shipped by Qualcomm in the on-device vendor image, not by
 * the app: `libQnnHtp.so` and `libQnnSystem.so` sit in a versioned directory
 * such as `/vendor/lib64/qnn_2_33`, and the Hexagon skeleton
 * (`libQnnHtpV<ver>Skel.so`) sits in `/vendor/lib/rfsa/adsp`. None of those
 * paths are on the dynamic loader search list, so consumers have to hand QNN
 * the absolute paths.
 *
 * When the app bundles the libraries itself (`jniLibs/arm64-v8a`), a bare
 * soname resolves and the directory is recovered through `dladdr`.
 */
struct QnnLibraryPaths {
  std::string backend;  // absolute path to libQnnHtp.so, empty when not found
  std::string system;   // absolute path to libQnnSystem.so, empty when not found
  std::string adspDir;  // directory holding libQnnHtpV*Skel.so, empty when not found

  bool ok() const { return !backend.empty() && !system.empty(); }
};

/**
 * Resolution is done once and cached: probing touches the filesystem and
 * dlopen(), both too expensive to repeat per engine load. Also exports
 * ADSP_LIBRARY_PATH so the DSP side can find the skeleton library.
 */
const QnnLibraryPaths& qnnLibraryPaths();

/**
 * Returns the execution provider that should actually be used.
 *
 * Accelerators are downgraded when the device cannot host them:
 *
 *  - "nnapi" -> "cpu" when the linked ONNX Runtime does not register the NNAPI
 *    execution provider (the QNN variant and the 32-bit prebuilts omit it), or
 *    when libneuralnetworks.so is missing (device below API 27, a vendor without
 *    an NNAPI driver, or a future Android release that drops NNAPI). ONNX Runtime dlopen()s that library while building the
 *    session; without it the NNAPI EP constructor throws and sherpa's own
 *    "Fallback to cpu" never fires, because it only covers a failing
 *    OrtSessionOptionsAppendExecutionProvider_Nnapi - which always succeeds
 *    (it merely registers a factory).
 *  - "qnn" -> "nnapi" -> "cpu" when the Qualcomm fastrpc daemon library
 *    (libcdsprpc.so) is missing, or when no libQnnHtp.so / libQnnSystem.so can
 *    be located. A QNN build on a device whose vendor image carries only a
 *    stub (or nothing at all) would otherwise fail at session creation.
 *
 * "coreml" is left alone: iOS always ships CoreML, and a missing framework is
 * a build mistake worth surfacing instead of hiding.
 */
std::string resolveProvider(std::string provider, bool explicitQnnLibs = false);

/** True when the linked ONNX Runtime registers the NNAPI execution provider. */
bool hasNnapiExecutionProvider();

/** True when NNAPI can actually be used: the EP is compiled in and the device exposes libneuralnetworks.so (Android only). */
bool isNnapiAvailable();

/** True when fastrpc is present and the QNN host libraries can be located (Android only). */
bool isQnnAvailable();

/**
 * Message printed when an accelerator is downgraded. Kept here so the wording
 * stays identical across engines.
 */
void logProviderDowngrade(const std::string& requested, const std::string& used, const char* why);

}  // namespace nitro_onnx
