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

bool parseCalendarCell(const CellValue& cell, bool timestampMilliseconds, CalendarDate& out) {
  if (std::holds_alternative<std::monostate>(cell)) return false;

  if (const auto* text = std::get_if<std::string>(&cell)) {
    if (text->empty() || trim(*text).empty()) return false;
    if (!parseIsoDate(*text, out)) {
      rejectTime("date cell is not a valid ISO YYYY-MM-DD value");
    }
    fillDerived(out);
    return true;
  }

  if (const auto* number = std::get_if<double>(&cell)) {
    if (!std::isfinite(*number)) rejectTime("date timestamp is not finite");
    const double seconds = timestampMilliseconds ? *number / 1000.0 : *number;
    const long long epochDay = static_cast<long long>(std::floor(seconds / 86400.0));
    int y, m, d;
    civilFromDays(epochDay, y, m, d);
    out.year = y;
    out.month = m;
    out.day = d;
    fillDerived(out);
    return true;
  }

  rejectTime("date cell has a non-calendar type");
}

}  // namespace nitro::onnx::tabular::engine
