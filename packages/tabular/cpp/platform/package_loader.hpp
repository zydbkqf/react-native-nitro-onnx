#pragma once

#include <memory>
#include <optional>
#include <string>

#include "package/assembler.hpp"

namespace nitro::onnx::tabular::platform {

// The assembled package handed to the engine. Same shape as the assembler
// result; the platform layer only adds root resolution and the backing reader.
using LoadedPackage = package::AssemblyResult;

// Builds the platform timezone adapter for the configured IANA id (§5.6).
// Both ends resolve through the neutral embedded tzdb provider over the same
// compiled-in rule set; a zone absent from the subset resolves to null so the
// engine falls back to UTC. The adapter never reads the device default timezone.
std::shared_ptr<engine::ITimezoneProvider> makeTimezoneProvider(const std::string& ianaId);

// Resolves the schema's configured calendar timezone into the package's provider
// slot; a package without a calendar, or an unresolved id, leaves the slot
// null for the UTC fallback.
inline void attachTimezoneProvider(LoadedPackage& pkg) {
  if (pkg.schema.calendar && !pkg.schema.calendar->timezone.empty()) {
    pkg.tzProvider = makeTimezoneProvider(pkg.schema.calendar->timezone);
  }
}

// Resolves the model package named by the load config and runs the shared
// assembler against it (§5.3, §5.4, §14.1). `modelBase` is the resolved
// ModelPathBase spelling ("absolute" / "bundle" / "asset" / "resource").
// The platform resolves the root, materializes it to the session-private cache
// when the runtime cannot open a packaged directory directly, and supplies the
// package-relative reader. `schemaSourcePath`, when present, is an external
// schema file whose verified bytes replace the package copy (§5.2). Throws a
// coded TabularException on any resolution / verification / contract failure.
LoadedPackage loadPackage(const std::string& modelPath, const std::string& modelBase,
                          const std::optional<std::string>& provider,
                          const std::optional<std::string>& schemaSourcePath);

}  // namespace nitro::onnx::tabular::platform
