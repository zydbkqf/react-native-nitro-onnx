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

[[noreturn]] void rejectTime(const std::string& message) {
  throw TabularException(TabularErrorCode::InvalidTime, message);
}

bool isLeap(int year) {
  return year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
}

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
  std::string date = trim(text);
  // A trailing time part (T...) is truncated to the calendar date.
  const auto t = date.find('T');
  if (t != std::string::npos) date = date.substr(0, t);
  if (date.size() != 10 || date[4] != '-' || date[7] != '-') return false;
  if (!allDigits(date, 0, 4) || !allDigits(date, 5, 7) || !allDigits(date, 8, 10)) {
    return false;
  }
  const int year = std::atoi(date.substr(0, 4).c_str());
  const int month = std::atoi(date.substr(5, 2).c_str());
  const int day = std::atoi(date.substr(8, 2).c_str());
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

// Parse HH:mm:ss (trailing fractional seconds stripped) from `timePart`.
bool parseTimeOfDay(const std::string& timePart, int& hh, int& mm, int& ss) {
  if (timePart.size() < 5) return false;
  if (timePart[2] != ':' || timePart[5] != ':') return false;
  if (!allDigits(timePart, 0, 2) || !allDigits(timePart, 3, 5) ||
      !allDigits(timePart, 6, 8)) {
    return false;
  }
  hh = std::atoi(timePart.substr(0, 2).c_str());
  mm = std::atoi(timePart.substr(3, 2).c_str());
  ss = std::atoi(timePart.substr(6, 8).c_str());
  return hh <= 23 && mm <= 59 && ss <= 59;
}

// Parse a trailing Z or ±HH:mm offset; fills offset seconds and returns true
// when an offset is present.
bool parseOffset(const std::string& timePart, long long& offsetSec) {
  if (timePart.empty()) return false;
  if (timePart.back() == 'Z') {
    offsetSec = 0;
    return true;
  }
  const auto signPos = timePart.find_first_of("+-");
  if (signPos == std::string::npos) return false;
  const char sign = timePart[signPos];
  const std::string off = timePart.substr(signPos + 1);
  if (off.size() != 5 || off[2] != ':') return false;
  if (!allDigits(off, 0, 2) || !allDigits(off, 3, 5)) return false;
  const int oh = std::atoi(off.substr(0, 2).c_str());
  const int om = std::atoi(off.substr(3, 2).c_str());
  if (oh > 23 || om > 59) return false;
  offsetSec = (oh * 3600LL + om * 60LL) * (sign == '-' ? -1 : 1);
  return true;
}

// Extract the civil date-time and offset from an ISO datetime
// YYYY-MM-DDTHH:mm:ss[.fff][Z|±HH:mm]; does not reduce through a provider.
bool extractIsoDateTime(const std::string& text, CivilDateTime& local,
                        bool& hasOffset, long long& offsetSec) {
  const auto t = text.find('T');
  if (t == std::string::npos) return false;
  CalendarDate date;
  if (!parseIsoDate(text.substr(0, t), date)) return false;
  local.year = date.year;
  local.month = date.month;
  local.day = date.day;

  std::string timePart = text.substr(t + 1);
  local.hour = local.minute = local.second = 0;
  if (timePart.empty()) {
    hasOffset = false;
    return true;
  }

  offsetSec = 0;
  hasOffset = parseOffset(timePart, offsetSec);
  if (hasOffset) {
    const auto signPos = timePart.find_first_of("+-Z");
    if (signPos != std::string::npos) timePart = timePart.substr(0, signPos);
  }

  int hh = 0, mm = 0, ss = 0;
  if (!parseTimeOfDay(timePart, hh, mm, ss)) return false;
  local.hour = hh;
  local.minute = mm;
  local.second = ss;
  return true;
}

// Resolve an offset-less wall-clock time through the provider's candidate
// lookup. Ambiguous / nonexistent times are rejected under the fixed reject
// policy; a unique candidate reduces to its local civil date.
void resolveLocalCivil(const CivilDateTime& local, const ITimezoneProvider& tz,
                       CalendarDate& out) {
  const LocalTimeCandidates candidates = tz.resolveLocalTime(local);
  if (candidates.resolution == LocalTimeResolution::Ambiguous) {
    rejectTime("local time is ambiguous across a DST transition (reject policy)");
  }
  if (candidates.resolution == LocalTimeResolution::Nonexistent) {
    rejectTime("local time does not exist across a DST transition (reject policy)");
  }
  const LocalCivil civil = tz.toLocalCivil(candidates.epochSeconds[0]);
  out.year = civil.year;
  out.month = civil.month;
  out.day = civil.day;
}

// Parse a non-ISO string against the configured dateFormat template (§5.6).
bool parseTemplateInput(const std::string& text, const schema::CalendarSpec* cal,
                        const ITimezoneProvider& tz, CalendarDate& out) {
  if (cal == nullptr) return false;
  const auto compiled = base::compileDateFormat(cal->dateFormat);
  if (!compiled) return false;

  CivilDateTime local;
  int millis = 0;
  if (!base::matchDateFormat(*compiled, text, local.year, local.month, local.day,
                             local.hour, local.minute, local.second, millis)) {
    return false;
  }
  if (local.month < 1 || local.month > 12) return false;
  if (local.day < 1 || local.day > daysInMonth(local.year, local.month)) return false;
  if (local.hour > 23 || local.minute > 59 || local.second > 59) return false;

  resolveLocalCivil(local, tz, out);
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

  std::vector<int64_t> candidates;
  auto consider = [&](int32_t offset, int64_t lo, int64_t hi) {
    const int64_t epoch = naive - offset;
    if (epoch >= lo && epoch < hi) candidates.push_back(epoch);
  };

  if (n == 0) {
    consider(rule_.initialOffsetSeconds, INT64_MIN, INT64_MAX);
  } else {
    consider(rule_.initialOffsetSeconds, INT64_MIN, transitions.front().epoch);
    for (size_t i = 0; i < n; ++i) {
      const int64_t lo = transitions[i].epoch;
      const int64_t hi = i + 1 < n ? transitions[i + 1].epoch : INT64_MAX;
      consider(transitions[i].offsetSeconds, lo, hi);
    }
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
                    const ITimezoneProvider& tz, ParsedDateTime& out) {
  if (std::holds_alternative<std::monostate>(cell)) return false;

  if (const auto* text = std::get_if<std::string>(&cell)) {
    const std::string trimmed = trim(*text);
    if (trimmed.empty()) return false;

    if (trimmed.size() == 10) {
      // Plain civil date: no timezone conversion (§5.6).
      if (!parseIsoDate(trimmed, out.date)) {
        rejectTime("date cell is not a valid ISO YYYY-MM-DD value");
      }
      out.kind = ParsedKind::CivilDate;
      fillDerived(out.date);
      return true;
    }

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
        resolveLocalCivil(local, tz, out.date);
        out.kind = ParsedKind::LocalDateTime;
      }
      fillDerived(out.date);
      return true;
    }

    if (parseTemplateInput(trimmed, cal, tz, out.date)) {
      out.kind = ParsedKind::LocalDateTime;
      fillDerived(out.date);
      return true;
    }

    rejectTime("date cell is not a valid ISO date/datetime or dateFormat value");
  }

  if (const auto* number = std::get_if<double>(&cell)) {
    if (!std::isfinite(*number)) rejectTime("date timestamp is not finite");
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

  rejectTime("date cell has a non-calendar type");
}

bool parseCalendarCell(const CellValue& cell, const schema::CalendarSpec* cal,
                       const ITimezoneProvider& tz, CalendarDate& out) {
  ParsedDateTime parsed;
  if (!parseDateInput(cell, cal, tz, parsed)) return false;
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
