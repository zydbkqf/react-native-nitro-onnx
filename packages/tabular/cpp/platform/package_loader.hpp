#pragma once

#include <memory>
#include <optional>
#include <string>

#include "TabularErrors.hpp"
#include "package/assembler.hpp"

namespace nitro::onnx::tabular::platform {

// The assembled package handed to the engine. Same shape as the assembler
// result; the platform layer only adds root resolution and the backing reader.
using LoadedPackage = package::AssemblyResult;

// Builds the platform timezone adapter for the configured IANA id (§5.6).
// Both ends resolve through the neutral embedded tzdb provider over the same
// compiled-in rule set. The adapter never reads the device default timezone.
std::shared_ptr<engine::ITimezoneProvider> makeTimezoneProvider(const std::string& ianaId);

// Resolves the schema's configured calendar timezone into the package's provider
// slot. An explicit timezone absent from the embedded subset raises
// TIMEZONE_UNSUPPORTED at package load; it must not silently fall back to UTC,
// which would compute a wrong date. A package without a calendar, or an empty
// timezone, leaves the slot null for the legacy host default.
inline void attachTimezoneProvider(LoadedPackage& pkg) {
  if (pkg.schema.calendar && !pkg.schema.calendar->timezone.empty()) {
    auto provider = makeTimezoneProvider(pkg.schema.calendar->timezone);
    if (provider == nullptr) {
      throw TabularException(TabularErrorCode::TimezoneUnsupported,
          "timezone \"" + pkg.schema.calendar->timezone +
              "\" is not in the embedded tzdb subset");
    }
    pkg.tzProvider = std::move(provider);
  }
}

// Resolves the model package named by the load config and runs the shared
// assembler against it (§5.3, §5.4, §14.1). `modelBase` is the resolved
// ModelPathBase spelling ("absolute" / "bundle" / "asset" / "resource").
// The platform resolves the root, materializes it to the session-private cache
// when the runtime cannot open a packaged directory directly, and supplies the
// package-relative reader. `externalSchema`, when present, carries the verified
// schema bytes (from a path read or in-memory bytes); the assembler still gates
// them against the manifest's recorded schemaSha256 (§5.2). Throws a coded
// TabularException on any resolution / verification / contract failure.
LoadedPackage loadPackage(const std::string& modelPath, const std::string& modelBase,
                          const std::optional<std::string>& provider,
                          const std::optional<package::ExternalSchema>& externalSchema,
                          const std::optional<std::unordered_map<std::string, std::string>>& providerOptions,
                          const std::optional<std::string>& profilingPrefix);

}  // namespace nitro::onnx::tabular::platform
