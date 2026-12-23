#pragma once

#if defined(__ANDROID__)

#include <string>

struct AAssetManager;

namespace nitro::onnx::tabular::platform {

// Android reaches packaged assets only through an AAssetManager that JNI can
// produce. The JNI entry point hands the process JavaVM over once; the platform
// file resolves Application#getAssets() lazily on first use (§5.3).
void initializeAndroid(void* javaVm);

// Returns the process AAssetManager, or nullptr if the JNI environment never
// resolved (JNI_OnLoad did not run, or Application#getAssets() was null). A
// caller that needs the manager reports that as a wiring error, not a missing
// asset.
AAssetManager* androidAssetManager();

// Returns the process JavaVM handed to initializeAndroid, or nullptr if the JNI
// entry point never ran. Used to attach a worker thread for JNI calls.
void* androidJavaVm();

// Returns Application#getCacheDir() absolute path, or empty if the JNI
// environment never resolved. The session-private materialization root is built
// under this directory (§5.3).
std::string androidCacheDirectory();

}  // namespace nitro::onnx::tabular::platform

#endif  // __ANDROID__
