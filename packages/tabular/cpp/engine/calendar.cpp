#include "engine/calendar.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <cmath>

#include "TabularErrors.hpp"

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

// Parse an ISO datetime YYYY-MM-DDTHH:mm:ss[.fff][Z|±HH:mm]. An absolute
// instant (offset present) is converted through the timezone provider; an
// offset-less wall-clock keeps its local civil date.
bool parseIsoDateTime(const std::string& text, const ITimezoneProvider& tz,
                      CalendarDate& out) {
  const auto t = text.find('T');
  if (t == std::string::npos) return false;
  if (!parseIsoDate(text.substr(0, t), out)) return false;

  std::string timePart = text.substr(t + 1);
  if (timePart.empty()) return true;

  long long offsetSec = 0;
  const bool hasOffset = parseOffset(timePart, offsetSec);
  if (hasOffset) {
    // Strip the offset to leave the time-of-day component.
    const auto signPos = timePart.find_first_of("+-Z");
    if (signPos != std::string::npos) timePart = timePart.substr(0, signPos);
  }

  int hh = 0, mm = 0, ss = 0;
  if (!parseTimeOfDay(timePart, hh, mm, ss)) return false;

  if (hasOffset) {
    const long long midnight = daysFromCivil(out.year, out.month, out.day) * 86400LL;
    const long long epoch = midnight + hh * 3600LL + mm * 60LL + ss - offsetSec;
    const LocalCivil local = tz.toLocalCivil(epoch);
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

bool parseCalendarCell(const CellValue& cell, const schema::CalendarSpec* cal,
                       const ITimezoneProvider& tz, CalendarDate& out) {
  if (std::holds_alternative<std::monostate>(cell)) return false;

  if (const auto* text = std::get_if<std::string>(&cell)) {
    const std::string trimmed = trim(*text);
    if (trimmed.empty()) return false;
    if (trimmed.size() == 10) {
      // Plain civil date: no timezone conversion (§5.6).
      if (!parseIsoDate(trimmed, out)) {
        rejectTime("date cell is not a valid ISO YYYY-MM-DD value");
      }
    } else if (!parseIsoDateTime(trimmed, tz, out)) {
      rejectTime("date cell is not a valid ISO date or datetime value");
    }
    fillDerived(out);
    return true;
  }

  if (const auto* number = std::get_if<double>(&cell)) {
    if (!std::isfinite(*number)) rejectTime("date timestamp is not finite");
    const bool milliseconds =
        cal == nullptr || cal->timestampUnit == schema::TimestampUnit::Millisecond;
    const double seconds = milliseconds ? *number / 1000.0 : *number;
    long long epochSec = static_cast<long long>(std::floor(seconds));
    const LocalCivil local = tz.toLocalCivil(epochSec);
    out.year = local.year;
    out.month = local.month;
    out.day = local.day;
    fillDerived(out);
    return true;
  }

  rejectTime("date cell has a non-calendar type");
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
