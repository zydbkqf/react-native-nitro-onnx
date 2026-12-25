#include "engine/calendar.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>

#include "TabularErrors.hpp"
#include "base/date_format.hpp"
#include "base/zonefile.hpp"
#include "base/tzdb_zones.hpp"

namespace nitro::onnx::tabular::engine {

namespace {

[[noreturn]] void rejectTime(const std::string& message, ErrorContext context = {}) {
  throw TabularException(TabularErrorCode::InvalidTime, message, std::move(context));
}

bool isLeap(int year) {
  return year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
}

// Civil year range accepted by the unified date parser. Outside it the
// civil→epoch math can approach int64 bounds; raw epoch timestamps reduce
// through `toLocalCivil` and are not subject to this range.
constexpr int kMinCivilYear = 1900;
constexpr int kMaxCivilYear = 2200;

int daysInMonth(int year, int month) {
  static constexpr int kDays[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
  if (month == 2 && isLeap(year)) return 29;
  return kDays[month - 1];
}

// Howard Hinnant's civil date algorithms (public domain).
long long daysFromCivil(int y, int m, int d) {
  y -= m <= 2;
  const int era = (y >= 0 ? y : y - 399) / 400;
  const int yoe = y - era * 400;
  const int doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
  const int doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
  return era * 146097LL + doe - 719468;
}

void civilFromDays(long long z, int& y, int& m, int& d) {
  z += 719468;
  const int era = static_cast<int>((z >= 0 ? z : z - 146096) / 146097);
  const int doe = static_cast<int>(z - era * 146097);
  const int yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
  y = yoe + era * 400;
  const int doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
  const int mp = (5 * doy + 2) / 153;
  d = doy - (153 * mp + 2) / 5 + 1;
  m = mp + (mp < 10 ? 3 : -9);
  y += (m <= 2);
}

std::string trim(const std::string& text) {
  const auto begin = std::find_if(text.begin(), text.end(),
                                  [](unsigned char c) { return !std::isspace(c); });
  const auto end = std::find_if(text.rbegin(), text.rend(),
                                [](unsigned char c) { return !std::isspace(c); }).base();
  if (begin >= end) return {};
  return std::string(begin, end);
}

bool allDigits(const std::string& text, size_t from, size_t to) {
  for (size_t i = from; i < to; ++i) {
    if (!std::isdigit(static_cast<unsigned char>(text[i]))) return false;
  }
  return true;
}

bool parseIsoDate(const std::string& text, CalendarDate& out) {
  const std::string date = trim(text);
  if (date.size() != 10 || date[4] != '-' || date[7] != '-') return false;
  if (!allDigits(date, 0, 4) || !allDigits(date, 5, 7) || !allDigits(date, 8, 10)) {
    return false;
  }
  const int year = std::atoi(date.substr(0, 4).c_str());
  const int month = std::atoi(date.substr(5, 2).c_str());
  const int day = std::atoi(date.substr(8, 2).c_str());
  if (year < kMinCivilYear || year > kMaxCivilYear) return false;
  if (month < 1 || month > 12) return false;
  if (day < 1 || day > daysInMonth(year, month)) return false;

  out.year = year;
  out.month = month;
  out.day = day;
  return true;
}

void fillDerived(CalendarDate& out) {
  const long long z = daysFromCivil(out.year, out.month, out.day);
  out.dayOfYear = static_cast<int>(z - daysFromCivil(out.year, 1, 1)) + 1;

  // 1970-01-01 is Thursday; Mon=0..Sun=6.
  int dow0 = static_cast<int>((z + 3) % 7);
  if (dow0 < 0) dow0 += 7;
  out.weekday = dow0 + 1;  // Mon=1..Sun=7

  // ISO week: anchor the Thursday of the current week; Jan 4 always sits in
  // ISO week 1 of its year.
  const long long thursday = z + (3 - dow0);
  int ty, tm, td;
  civilFromDays(thursday, ty, tm, td);
  const long long jan4 = daysFromCivil(ty, 1, 4);
  out.isoYear = ty;
  out.isoWeek = static_cast<int>(1 + (thursday - jan4) / 7);
}

// Parse HH:mm:ss[.fff] from `body`. A fractional second of 1-3 digits is
// consumed and discarded (the calendar keeps second resolution); any trailing
// character fails. Every index is size-checked, so no out-of-range read.
bool parseTimeOfDay(const std::string& body, int& hh, int& mm, int& ss) {
  if (body.size() < 8) return false;
  if (body[2] != ':' || body[5] != ':') return false;
  if (!allDigits(body, 0, 2) || !allDigits(body, 3, 5) ||
      !allDigits(body, 6, 8)) {
    return false;
  }
  size_t pos = 8;
  if (pos < body.size()) {
    if (body[pos] != '.') return false;
    ++pos;
    const size_t fracStart = pos;
    while (pos < body.size() &&
           std::isdigit(static_cast<unsigned char>(body[pos]))) {
      ++pos;
    }
    const int fracDigits = static_cast<int>(pos - fracStart);
    if (fracDigits < 1 || fracDigits > 3) return false;
  }
  if (pos != body.size()) return false;  // trailing characters are rejected

  hh = std::atoi(body.substr(0, 2).c_str());
  mm = std::atoi(body.substr(3, 2).c_str());
  ss = std::atoi(body.substr(6, 2).c_str());
  return hh <= 23 && mm <= 59 && ss <= 59;
}

// Parse a trailing Z or ±HH:mm offset off the time body. Returns true when an
// offset is present; `body` is stripped of it. A malformed offset rejects the
// whole datetime rather than being silently ignored.
bool extractOffset(const std::string& timePart, std::string& body,
                   long long& offsetSec) {
  if (timePart.back() == 'Z') {
    body = timePart.substr(0, timePart.size() - 1);
    offsetSec = 0;
    return true;
  }
  const auto signPos = timePart.find_last_of("+-");
  if (signPos == std::string::npos || signPos == 0) {
    body = timePart;
    return false;
  }
  const char sign = timePart[signPos];
  const std::string off = timePart.substr(signPos + 1);
  const bool hasSeconds = off.size() == 8;
  if ((off.size() != 5 && !hasSeconds) || off[2] != ':' ||
      (hasSeconds && off[5] != ':') || !allDigits(off, 0, 2) ||
      !allDigits(off, 3, 5) || (hasSeconds && !allDigits(off, 6, 8))) {
    return false;
  }
  const int oh = std::atoi(off.substr(0, 2).c_str());
  const int om = std::atoi(off.substr(3, 2).c_str());
  const int os = hasSeconds ? std::atoi(off.substr(6, 2).c_str()) : 0;
  if (oh > 23 || om > 59 || os > 59) return false;
  offsetSec = (oh * 3600LL + om * 60LL + os) * (sign == '-' ? -1 : 1);
  body = timePart.substr(0, signPos);
  return true;
}

// Extract the civil date-time and offset from an ISO datetime
// YYYY-MM-DDTHH:mm:ss[.fff][Z|±HH:mm]; does not reduce through a provider.
// An empty time part is rejected (it is not a midnight default).
bool extractIsoDateTime(const std::string& text, CivilDateTime& local,
                        bool& hasOffset, long long& offsetSec) {
  const auto t = text.find('T');
  if (t == std::string::npos) return false;
  CalendarDate date;
  if (!parseIsoDate(text.substr(0, t), date)) return false;
  local.year = date.year;
  local.month = date.month;
  local.day = date.day;

  const std::string timePart = text.substr(t + 1);
  if (timePart.empty()) return false;

  std::string body;
  offsetSec = 0;
  const auto offsetResult = extractOffset(timePart, body, offsetSec);
  if (!offsetResult && body.empty()) return false;
  hasOffset = offsetResult;

  int hh = 0, mm = 0, ss = 0;
  if (!parseTimeOfDay(body, hh, mm, ss)) return false;
  local.hour = hh;
  local.minute = mm;
  local.second = ss;
  return true;
}

// Resolve an offset-less wall-clock time through the provider's candidate
// lookup. Ambiguous / nonexistent times are rejected under the fixed reject
// policy; a unique candidate reduces to its local civil date. The provider
// result is checked for resolution/count consistency before reading a slot.
void resolveLocalCivil(const CivilDateTime& local, const ITimezoneProvider& tz,
                       CalendarDate& out, ErrorContext context = {}) {
  const LocalTimeCandidates candidates = tz.resolveLocalTime(local);
  switch (candidates.resolution) {
    case LocalTimeResolution::Unique:
      if (candidates.count != 1) {
        rejectTime("timezone provider reported a unique time without a candidate");
      }
      break;
    case LocalTimeResolution::Ambiguous:
      if (candidates.count != 2) {
        rejectTime("timezone provider reported an ambiguous time without two candidates");
      }
      rejectTime("local time is ambiguous across a DST transition (reject policy)",
                 std::move(context));
    case LocalTimeResolution::Nonexistent:
      if (candidates.count != 0) {
        rejectTime("timezone provider reported a nonexistent time with candidates");
      }
      rejectTime("local time does not exist across a DST transition (reject policy)",
                 std::move(context));
  }
  const LocalCivil civil = tz.toLocalCivil(candidates.epochSeconds[0]);
  out.year = civil.year;
  out.month = civil.month;
  out.day = civil.day;
}

// Parse a non-ISO string against the configured dateFormat template (§5.6).
// A date-only template (no time group) yields a civil date that skips the
// provider reverse lookup; a template with a time group goes through the zone.
bool parseTemplateInput(const std::string& text, const schema::CalendarSpec* cal,
                        const ITimezoneProvider& tz, CalendarDate& out,
                        bool& hasTime, bool& hasOffset, ErrorContext context = {}) {
  if (cal == nullptr) return false;
  const auto compiled = base::compileDateFormat(cal->dateFormat);
  if (!compiled) return false;

  // Peel a trailing Z / ±HH:mm[:ss] before matching the template body. A
  // template carrying a time group treats the offset as an absolute instant;
  // a date-only template rejects any offset tail.
  std::string body;
  long long offsetSec = 0;
  const bool offsetPresent = extractOffset(text, body, offsetSec);
  const std::string& matchTarget = offsetPresent ? body : text;

  CivilDateTime local;
  int millis = 0;
  if (!base::matchDateFormat(*compiled, matchTarget, local.year, local.month, local.day,
                             local.hour, local.minute, local.second, millis)) {
    return false;
  }
  if (local.year < kMinCivilYear || local.year > kMaxCivilYear) return false;
  if (local.month < 1 || local.month > 12) return false;
  if (local.day < 1 || local.day > daysInMonth(local.year, local.month)) return false;
  if (local.hour > 23 || local.minute > 59 || local.second > 59) return false;

  hasTime = compiled->hasHour;  // minute/second travel in lockstep (§5.6 rule 4)
  hasOffset = offsetPresent;
  if (offsetPresent && !hasTime) return false;

  if (offsetPresent) {
    const long long midnight = daysFromCivil(local.year, local.month, local.day) * 86400LL;
    const long long epoch = midnight + local.hour * 3600LL + local.minute * 60LL +
                            local.second - offsetSec;
    const LocalCivil civil = tz.toLocalCivil(epoch);
    out.year = civil.year;
    out.month = civil.month;
    out.day = civil.day;
  } else if (hasTime) {
    resolveLocalCivil(local, tz, out, std::move(context));
  } else {
    out.year = local.year;
    out.month = local.month;
    out.day = local.day;
  }
  return true;
}

}  // namespace

long long civilOrdinal(int year, int month, int day) {
  return daysFromCivil(year, month, day);
}

bool isLeapYear(int year) {
  return year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
}

int daysInMonth(int year, int month) {
  static constexpr int kDays[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
  if (month == 2 && isLeapYear(year)) return 29;
  return kDays[month - 1];
}

LocalCivil UtcTimezoneProvider::toLocalCivil(long long epochSec) const {
  long long day = epochSec / 86400LL;
  if (epochSec < 0 && epochSec % 86400LL != 0) --day;
  int y, m, d;
  civilFromDays(day, y, m, d);
  return LocalCivil{y, m, d};
}

LocalTimeCandidates UtcTimezoneProvider::resolveLocalTime(const CivilDateTime& local) const {
  LocalTimeCandidates candidates;
  const long long epoch = daysFromCivil(local.year, local.month, local.day) * 86400LL +
                          local.hour * 3600LL + local.minute * 60LL + local.second;
  candidates.resolution = LocalTimeResolution::Unique;
  candidates.epochSeconds[0] = epoch;
  candidates.count = 1;
  return candidates;
}

TzdbTimezoneProvider::TzdbTimezoneProvider(base::ZoneRule rule) : rule_(std::move(rule)) {}

LocalCivil TzdbTimezoneProvider::toLocalCivil(long long epochSec) const {
  const int32_t offset = base::offsetAt(rule_, epochSec);
  const long long local = epochSec + offset;
  long long day = local / 86400LL;
  if (local < 0 && local % 86400LL != 0) --day;
  int y, m, d;
  civilFromDays(day, y, m, d);
  return LocalCivil{y, m, d};
}

LocalTimeCandidates TzdbTimezoneProvider::resolveLocalTime(const CivilDateTime& local) const {
  const long long naive = daysFromCivil(local.year, local.month, local.day) * 86400LL +
                          local.hour * 3600LL + local.minute * 60LL + local.second;
  const auto& transitions = rule_.transitions;
  const size_t n = transitions.size();

  // Explicit transitions stay authoritative; past the last one the footer's
  // recurring rule is materialized into concrete annual intervals around the
  // target year, so each interval is checked separately instead of guessing a
  // single offset for the whole future.
  std::vector<base::ZoneTransition> intervals;
  if (n == 0) {
    intervals.push_back({INT64_MIN, rule_.initialOffsetSeconds, false});
  } else {
    intervals.reserve(n + 7);
    intervals.push_back({INT64_MIN, rule_.initialOffsetSeconds, false});
    for (size_t i = 0; i < n; ++i) intervals.push_back(transitions[i]);
    if (rule_.footer.active) {
      base::materializeFooterIntervals(rule_.footer, local.year, transitions.back().epoch,
                                       intervals);
    }
  }

  std::vector<int64_t> candidates;
  auto consider = [&](int32_t offset, int64_t lo, int64_t hi) {
    const int64_t epoch = naive - offset;
    if (epoch >= lo && epoch < hi) candidates.push_back(epoch);
  };

  for (size_t i = 0; i < intervals.size(); ++i) {
    const int64_t lo = intervals[i].epoch;
    const int64_t hi = i + 1 < intervals.size() ? intervals[i + 1].epoch : INT64_MAX;
    consider(intervals[i].offsetSeconds, lo, hi);
  }

  std::sort(candidates.begin(), candidates.end());
  candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());

  LocalTimeCandidates out{};
  if (candidates.empty()) {
    out.resolution = LocalTimeResolution::Nonexistent;
    out.count = 0;
  } else if (candidates.size() == 1) {
    out.resolution = LocalTimeResolution::Unique;
    out.epochSeconds[0] = candidates[0];
    out.count = 1;
  } else {
    out.resolution = LocalTimeResolution::Ambiguous;
    out.epochSeconds[0] = candidates[0];
    out.epochSeconds[1] = candidates[1];
    out.count = 2;
  }
  return out;
}

std::shared_ptr<ITimezoneProvider> makeTzdbProvider(const std::string& ianaId) {
  for (const base::EmbeddedZone& zone : base::kEmbeddedZones) {
    if (ianaId != zone.iana) continue;
    const auto rule = base::parseZoneFile(
        std::string_view(reinterpret_cast<const char*>(zone.data), zone.len));
    if (!rule) return nullptr;
    return std::make_shared<TzdbTimezoneProvider>(std::move(*rule));
  }
  return nullptr;
}

bool parseDateInput(const CellValue& cell, const schema::CalendarSpec* cal,
                    const ITimezoneProvider& tz, ParsedDateTime& out,
                    ErrorContext context) {
  if (std::holds_alternative<std::monostate>(cell)) return false;

  if (const auto* text = std::get_if<std::string>(&cell)) {
    const std::string trimmed = trim(*text);
    if (trimmed.empty()) return false;

    // Plain civil date YYYY-MM-DD: no timezone conversion (§5.6). A date-shaped
    // string that fails the ISO date grammar falls through to the dateFormat
    // template; only a string carrying 'T' is locked to the ISO datetime parser.
    CalendarDate isoDate;
    if (parseIsoDate(trimmed, isoDate)) {
      out.date = isoDate;
      out.kind = ParsedKind::CivilDate;
      fillDerived(out.date);
      return true;
    }

    // A string carrying a 'T' is an ISO datetime candidate: once recognized as
    // such, the ISO parser owns it and a failure rejects directly; it must not
    // fall back to the dateFormat template (§5.6 ISO-first rule).
    const bool looksIsoDateTime = trimmed.find('T') != std::string::npos;

    CivilDateTime local;
    bool hasOffset = false;
    long long offsetSec = 0;
    if (extractIsoDateTime(trimmed, local, hasOffset, offsetSec)) {
      if (hasOffset) {
        const long long midnight =
            daysFromCivil(local.year, local.month, local.day) * 86400LL;
        const long long epoch =
            midnight + local.hour * 3600LL + local.minute * 60LL + local.second - offsetSec;
        const LocalCivil civil = tz.toLocalCivil(epoch);
        out.date.year = civil.year;
        out.date.month = civil.month;
        out.date.day = civil.day;
        out.kind = ParsedKind::EpochInstant;
      } else {
        resolveLocalCivil(local, tz, out.date, context);
        out.kind = ParsedKind::LocalDateTime;
      }
      fillDerived(out.date);
      return true;
    }
    if (looksIsoDateTime) {
      rejectTime("date cell is not a valid ISO datetime", std::move(context));
    }

    bool tplHasTime = false;
    bool tplHasOffset = false;
    if (parseTemplateInput(trimmed, cal, tz, out.date, tplHasTime, tplHasOffset, context)) {
      out.kind = tplHasOffset ? ParsedKind::EpochInstant
                              : (tplHasTime ? ParsedKind::LocalDateTime : ParsedKind::CivilDate);
      fillDerived(out.date);
      return true;
    }

    rejectTime("date cell is not a valid ISO date/datetime or dateFormat value",
               std::move(context));
  }

  if (const auto* number = std::get_if<double>(&cell)) {
    if (!std::isfinite(*number)) rejectTime("date timestamp is not finite", context);
    const bool milliseconds =
        cal == nullptr || cal->timestampUnit == schema::TimestampUnit::Millisecond;
    const double seconds = milliseconds ? *number / 1000.0 : *number;
    long long epochSec = static_cast<long long>(std::floor(seconds));
    const LocalCivil local = tz.toLocalCivil(epochSec);
    out.date.year = local.year;
    out.date.month = local.month;
    out.date.day = local.day;
    out.kind = ParsedKind::EpochInstant;
    fillDerived(out.date);
    return true;
  }

  rejectTime("date cell has a non-calendar type", std::move(context));
}

bool parseCalendarCell(const CellValue& cell, const schema::CalendarSpec* cal,
                       const ITimezoneProvider& tz, CalendarDate& out,
                       ErrorContext context) {
  ParsedDateTime parsed;
  if (!parseDateInput(cell, cal, tz, parsed, std::move(context))) return false;
  out = parsed.date;
  return true;
}

void calendarWeek(const CalendarDate& date, schema::WeekStart weekStart,
                  int& weekYear, int& weekNumber) {
  const long long z = daysFromCivil(date.year, date.month, date.day);
  int dow0 = static_cast<int>((z + 3) % 7);
  if (dow0 < 0) dow0 += 7;  // Mon=0 .. Sun=6

  // Days from today back to this week's first day.
  const int firstOffset = weekStart == schema::WeekStart::Monday
                              ? dow0
                              : (dow0 == 6 ? 0 : dow0 + 1);
  // Week midpoint: Thursday for Monday-start, Wednesday for Sunday-start.
  const long long anchor = z - firstOffset + 3;

  int ay, am, ad;
  civilFromDays(anchor, ay, am, ad);
  const long long jan4 = daysFromCivil(ay, 1, 4);
  int j4Dow0 = static_cast<int>((jan4 + 3) % 7);
  if (j4Dow0 < 0) j4Dow0 += 7;
  const int j4Offset = weekStart == schema::WeekStart::Monday
                           ? j4Dow0
                           : (j4Dow0 == 6 ? 0 : j4Dow0 + 1);
  const long long jan4Anchor = jan4 - j4Offset + 3;

  weekYear = ay;
  weekNumber = static_cast<int>(1 + (anchor - jan4Anchor) / 7);
}

int fiscalYearKey(const CalendarDate& date, int startMonth) {
  return date.month >= startMonth ? date.year : date.year - 1;
}

}  // namespace nitro::onnx::tabular::engine
