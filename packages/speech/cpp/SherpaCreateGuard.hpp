// sherpa-onnx/csrc/SherpaCreateGuard.hpp
//
// react-native-nitro-onnx fork helper.

#ifndef NITRO_ONNX_SPEECH_SHERPA_CREATE_GUARD_HPP_
#define NITRO_ONNX_SPEECH_SHERPA_CREATE_GUARD_HPP_

#include <exception>
#include <functional>
#include <string>
#include <type_traits>

#include "ProviderSupport.hpp"

namespace nitro_onnx {

// The fork build of sherpa-onnx raises on a failed model/backend check instead
// of calling _Exit (see scripts/patches/sherpa-qnn-no-hard-exit.patch). Creation
// failures from an accelerator have to look like a nullptr to the callers so
// they can retry on CPU rather than surface the raw exception to JS.
template <typename Fn>
std::invoke_result_t<Fn> createOrNull(const std::string& provider, Fn&& fn) {
  try {
    return fn();
  } catch (const std::exception& e) {
    logProviderDowngrade(provider, "cpu", e.what());
    return nullptr;
  }
}

}  // namespace nitro_onnx

#endif  // NITRO_ONNX_SPEECH_SHERPA_CREATE_GUARD_HPP_
