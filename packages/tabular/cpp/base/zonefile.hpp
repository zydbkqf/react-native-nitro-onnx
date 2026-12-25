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

  // Future-rule subset decoded from the POSIX TZ footer (RFC 8536 §3.3).
  // `active` is true only for a modeled DST rule; a footer with no DST keeps a
  // fixed standard offset. Unknown tokens reject the blob at parse time rather
  // than leaving `active` false and retaining the last recorded offset.
  struct FooterRule {
    // Transition rule form: Mm.w.d (nth weekday), Jn (Julian day, leap day
    // excluded), or bare n (day of year, zero-based, leap day counted).
    enum class RuleType : uint8_t { MonthWeekday, Julian, DayOfYear };
    bool active = false;
    int32_t stdOffsetSeconds = 0;  // east of UTC, standard time
    int32_t dstOffsetSeconds = 0;  // east of UTC, daylight time
    RuleType startType = RuleType::MonthWeekday;
    int16_t startMonth = 0;
    int16_t startWeek = 0;
    int16_t startWeekday = 0;
    int16_t startDayOfYear = 0;  // Julian / DayOfYear form only
    int32_t startAtSeconds = 2 * 3600;
    RuleType endType = RuleType::MonthWeekday;
    int16_t endMonth = 0;
    int16_t endWeek = 0;
    int16_t endWeekday = 0;
    int16_t endDayOfYear = 0;
    int32_t endAtSeconds = 2 * 3600;
  };
  FooterRule footer;
};

// Parse a TZif v1/v2/v3/v4 byte blob (RFC 8536). The 64-bit segment is used
// when present. Returns nullopt on a malformed/truncated blob, or on a v2+
// blob whose POSIX footer this subset cannot model.
//
// Future-rule coverage differs by blob kind: a footer-backed rule (the bundled
// zones) computes offsets past the last explicit transition from the recurring
// annual rule. A v1 file, or a v2 blob without a usable footer, has no future
// rule: past the last explicit transition the parser retains the last recorded
// offset. That is a fixed-offset extension, NOT a guaranteed future DST rule;
// callers must not assume every TZif blob has reliable long-horizon rules.
std::optional<ZoneRule> parseZoneFile(std::string_view bytes);

// Seconds east of UTC active at `epoch` under the rule set. Past the last
// explicit transition, a footer-backed rule follows its annual rule; otherwise
// the last recorded offset is retained (see parseZoneFile note).
int32_t offsetAt(const ZoneRule& rule, int64_t epoch);

// Seconds east of UTC at `epoch` under a decoded footer's recurring annual rule.
int32_t footerOffsetAt(const ZoneRule::FooterRule& footer, int64_t epoch);

// Materialize the footer's recurring annual rule into concrete transition
// boundaries around `approxYear` (covering approxYear-1 .. approxYear+1), so the
// reverse lookup can check each interval instead of applying one guessed offset
// to the whole future. Intervals begin at `floorEpoch`; ascending {epoch, offset}
// entries are appended to `out`.
void materializeFooterIntervals(const ZoneRule::FooterRule& footer, int approxYear,
                                int64_t floorEpoch, std::vector<ZoneTransition>& out);

}  // namespace nitro::onnx::tabular::base
