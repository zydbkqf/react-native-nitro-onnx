#pragma once

#include <cstdint>
#include <vector>

#include "ModelContract.hpp"
#include "TextBatchBuilder.hpp"

#include "nitro_onnx/core/dtype.hpp"
#include "nitro_onnx/core/tensor_view.hpp"

namespace nitro::onnx::text {

namespace core = ::nitro_onnx::core;

// Packs one batch into the exact dtypes the graph declared. The vectors stay
// owned here, so the views borrowed by run() remain valid for the call.
class SessionFeeder {
 public:
  explicit SessionFeeder(const TextBatch& batch, const ModelContract& contract) : batch_(batch) {
    const size_t cells = batch.batchSize * batch.sequenceLength;
    names_.push_back(contract.inputIds);
    ids_ = makeStorage(batch.ids, contract.inputIdsDtype);

    if (!contract.attentionMask.empty()) {
      names_.push_back(contract.attentionMask);
      mask_ = makeStorage(batch.mask, contract.attentionMaskDtype);
    }
    if (!contract.typeIds.empty()) {
      names_.push_back(contract.typeIds);
      typeIds_ = makeStorage(batch.typeIds, contract.typeIdsDtype);
    }
    shape_ = {static_cast<std::int64_t>(batch.batchSize), static_cast<std::int64_t>(batch.sequenceLength)};
    (void)cells;

    views_.reserve(names_.size());
    addView(ids_, contract.inputIdsDtype);
    if (!contract.attentionMask.empty()) addView(mask_, contract.attentionMaskDtype);
    if (!contract.typeIds.empty()) addView(typeIds_, contract.typeIdsDtype);
  }

  const std::vector<std::string>& names() const { return names_; }
  const std::vector<core::TensorView>& views() const { return views_; }

 private:
  // int32 and int64 are the only dtypes resolveContract() lets through.
  struct Storage {
    std::vector<std::int32_t> ids32;
    std::vector<std::int64_t> ids64;
    const void* data() const {
      return ids64.empty() ? static_cast<const void*>(ids32.data()) : static_cast<const void*>(ids64.data());
    }
  };

  static Storage makeStorage(const std::vector<std::uint8_t>& source, core::DType dtype) {
    Storage storage;
    storage.ids32.reserve(source.size());
    for (std::uint8_t value : source) storage.ids32.push_back(value);
    if (dtype == core::DType::Int64) {
      storage.ids64.assign(storage.ids32.begin(), storage.ids32.end());
      storage.ids32.clear();
    }
    return storage;
  }

  static Storage makeStorage(const std::vector<std::int32_t>& source, core::DType dtype) {
    Storage storage;
    if (dtype == core::DType::Int64) {
      storage.ids64.assign(source.begin(), source.end());
    } else {
      storage.ids32 = source;
    }
    return storage;
  }

  void addView(const Storage& storage, core::DType dtype) {
    const size_t elements = batch_.batchSize * batch_.sequenceLength;
    const size_t elementBytes = dtype == core::DType::Int64 ? sizeof(std::int64_t) : sizeof(std::int32_t);
    views_.push_back(core::TensorView{storage.data(), elements * elementBytes, shape_, dtype});
  }

  const TextBatch& batch_;
  std::vector<std::string> names_;
  Storage ids_;
  Storage mask_;
  Storage typeIds_;
  std::vector<std::int64_t> shape_;
  std::vector<core::TensorView> views_;
};

}  // namespace nitro::onnx::text
