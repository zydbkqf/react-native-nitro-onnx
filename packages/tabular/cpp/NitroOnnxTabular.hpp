#pragma once

#include <memory>
#include <string>
#include <vector>

#include "HybridOnnxTabularSpec.hpp"

namespace margelo::nitro::onnx::tabular {

// Synchronous factory (design §3.2). Creating a session object never throws; a
// missing model or invalid package surfaces from `load()`.
class NitroOnnxTabular final : public HybridOnnxTabularSpec {
 public:
  NitroOnnxTabular();

  std::string getVersion() override;
  std::shared_ptr<HybridTabularSessionSpec> createSession() override;
  std::vector<std::string> listProviders() override;
};

}  // namespace margelo::nitro::onnx::tabular
