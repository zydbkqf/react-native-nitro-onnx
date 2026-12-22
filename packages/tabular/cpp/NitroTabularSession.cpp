#include "NitroTabularSession.hpp"

#include <atomic>
#include <exception>
#include <utility>

#include <NitroModules/Promise.hpp>

#include "TabularErrors.hpp"
#include "platform/package_loader.hpp"

namespace margelo::nitro::onnx::tabular {

namespace {

namespace engine = ::nitro::onnx::tabular::engine;
namespace state = ::nitro::onnx::tabular;

// Worker-side reservation: the outer SyncRunGuard hands the in-flight slot to
// the async task; this guard releases it when the task finishes, whether it
// returns normally or throws.
struct RunGuard {
  std::atomic<int>& counter;
  ~RunGuard() { counter.fetch_sub(1); }
};

std::string baseName(ModelPathBase base) {
  switch (base) {
    case ModelPathBase::RESOURCE: return "resource";
    case ModelPathBase::BUNDLE: return "bundle";
    case ModelPathBase::ASSET: return "asset";
    case ModelPathBase::ABSOLUTE: return "absolute";
  }
  return "absolute";
}

// Converts one JS cell into a numeric feature value. Strings and booleans are
// categorical / typed territory (encoded by the feature layer, M2); a typed
// value reaching a numeric feature is rejected rather than silently coerced.
// Null cells stay absent and the binder reports the missing feature.
bool cellToDouble(const std::string& key,
                  const std::variant<nitro::NullType, bool, std::string, double>& cell,
                  double& out) {
  if (std::holds_alternative<double>(cell)) {
    out = std::get<double>(cell);
    return true;
  }
  if (std::holds_alternative<nitro::NullType>(cell)) {
    return false;
  }
  const char* kind = std::holds_alternative<bool>(cell) ? "boolean" : "string";
  throw ::nitro::onnx::tabular::TabularException(
      ::nitro::onnx::tabular::TabularErrorCode::SchemaTypeMismatch,
      "feature \"" + key + "\" received a " + kind + " value in a numeric row");
}

std::vector<engine::FeatureRow> rowsFromSpec(
    const std::vector<std::unordered_map<std::string, std::variant<nitro::NullType, bool, std::string, double>>>& rows) {
  std::vector<engine::FeatureRow> out;
  out.reserve(rows.size());
  for (const auto& row : rows) {
    engine::FeatureRow featureRow;
    for (const auto& [key, cell] : row) {
      double value = 0.0;
      if (cellToDouble(key, cell, value)) featureRow.emplace(key, value);
    }
    out.push_back(std::move(featureRow));
  }
  return out;
}

}  // namespace

NitroTabularSession::NitroTabularSession() : HybridObject(TAG) {}
NitroTabularSession::~NitroTabularSession() = default;

void NitroTabularSession::assertLoadedUnderLock() {
  switch (state_) {
    case state::TabularLoadState::Loaded: return;
    case state::TabularLoadState::Loading:
      throw ::nitro::onnx::tabular::TabularException(
          ::nitro::onnx::tabular::TabularErrorCode::LoadInProgress, "a load is still in progress");
    default:
      throw ::nitro::onnx::tabular::TabularException(
          ::nitro::onnx::tabular::TabularErrorCode::NotLoaded, "load() has not completed");
  }
}

std::shared_ptr<Promise<void>> NitroTabularSession::load(const TabularConfig& config) {
  state::LoadClaim claim(mutex_, state_);

  const std::string schemaSourcePath =
      config.schemaSource.has_value() ? config.schemaSource->path.path : std::string();

  auto task = Promise<void>::async(
      [self = std::dynamic_pointer_cast<NitroTabularSession>(shared_from_this()),
       modelPath = config.modelPackage.path, base = baseName(config.modelPackage.base),
       provider = config.provider, schemaSourcePath]() {
        try {
          auto loaded = ::nitro::onnx::tabular::platform::loadPackage(
              modelPath, base, provider, schemaSourcePath);
          std::unique_lock lock(self->mutex_);
          self->engine_.attach(std::move(loaded.model), std::move(loaded.schema),
                               std::move(loaded.manifest), std::move(loaded.contract));
          self->state_ = state::TabularLoadState::Loaded;
        } catch (...) {
          // No resource was attached on this path; the failed load can return to
          // Created for a retry (§9.2). A staged load that held resources would
          // stay Failed until its cleanup finished.
          std::unique_lock lock(self->mutex_);
          self->engine_.unload();
          self->state_ = state::TabularLoadState::Created;
          throw;
        }
      });
  claim.release();
  return task;
}

std::shared_ptr<Promise<std::vector<std::variant<ClassificationPrediction, RegressionPrediction>>>>
NitroTabularSession::predict(
    const std::vector<std::unordered_map<std::string, std::variant<nitro::NullType, bool, std::string, double>>>& rows,
    const std::optional<PredictOptions>& options) {
  {
    std::unique_lock lock(mutex_);
    assertLoadedUnderLock();
  }

  auto features = rowsFromSpec(rows);
  std::optional<std::vector<engine::FeatureRow>> history;
  if (options.has_value() && options->history.has_value()) {
    history = rowsFromSpec(*options->history);
  }

  state::admitRun(mutex_, state_, inFlight_);
  state::SyncRunGuard sync(inFlight_);

  return state::spawnAdmitted<
      Promise<std::vector<std::variant<ClassificationPrediction, RegressionPrediction>>>>(
      sync, [self = std::dynamic_pointer_cast<NitroTabularSession>(shared_from_this()),
             features = std::move(features), history = std::move(history)]() {
        RunGuard guard{self->inFlight_};
        std::vector<engine::Prediction> outcome;
        {
          std::unique_lock lock(self->mutex_);
          self->assertLoadedUnderLock();
          outcome = self->engine_.predict(features, history.has_value() ? &*history : nullptr);
        }

        std::vector<std::variant<ClassificationPrediction, RegressionPrediction>> results;
        results.reserve(outcome.size());
        for (const auto& prediction : outcome) {
          if (prediction.classification) {
            ClassificationPrediction classification;
            classification.task = TabularTask::CLASSIFICATION;
            classification.label = prediction.label;
            classification.classIndex = static_cast<double>(prediction.classIndex);
            classification.probabilities = prediction.probabilities;
            results.emplace_back(std::move(classification));
          } else {
            RegressionPrediction regression;
            regression.task = TabularTask::REGRESSION;
            regression.value = prediction.value;
            results.emplace_back(std::move(regression));
          }
        }
        return results;
      });
}

std::shared_ptr<Promise<void>> NitroTabularSession::unload() {
  if (!state::beginUnload(mutex_, state_, inFlight_)) {
    return Promise<void>::async([]() {});
  }

  // Own the Unloading transition: if the async task cannot be created (a sync
  // throw before the body runs), the claim reverts to Loaded instead of leaving
  // the session stuck in Unloading.
  state::UnloadClaim claim(mutex_, state_);
  auto task = Promise<void>::async(
      [self = std::dynamic_pointer_cast<NitroTabularSession>(shared_from_this())]() {
        try {
          std::unique_lock lock(self->mutex_);
          self->engine_.unload();
        } catch (...) {
          // Still settle out of Unloading even if cleanup threw, then rethrow so
          // the promise rejects; the session must not remain Unloading.
          state::finishUnload(self->mutex_, self->state_);
          throw;
        }
        state::finishUnload(self->mutex_, self->state_);
      });
  claim.release();
  return task;
}

}  // namespace margelo::nitro::onnx::tabular
