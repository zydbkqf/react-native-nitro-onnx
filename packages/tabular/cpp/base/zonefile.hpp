#pragma once

#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

namespace nitro::onnx::tabular::base {

// A rule-set transition: from `epoch` onward until the next transition, the
// zone applies `offsetSeconds` east of UTC.
struct ZoneTransition {
  int64_t epoch = 0;
  int32_t offsetSeconds = 0;
  bool isDst = false;
};

// Parsed IANA tzfile (TZif) rule set for a single zone. `transitions` is
// ascending by epoch; epochs before transitions[0] use the initial rule.
struct ZoneRule {
  std::vector<ZoneTransition> transitions;
  int32_t initialOffsetSeconds = 0;
  bool initialDst = false;
};

// Parse a TZif v1/v2/v3/v4 byte blob (RFC 8536). The 64-bit segment is used
// when present. Returns nullopt on a malformed or truncated blob.
std::optional<ZoneRule> parseZoneFile(std::string_view bytes);

// Seconds east of UTC active at `epoch` under the rule set.
int32_t offsetAt(const ZoneRule& rule, int64_t epoch);

}  // namespace nitro::onnx::tabular::base
