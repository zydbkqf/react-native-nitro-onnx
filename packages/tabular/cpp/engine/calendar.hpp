#pragma once

#include <string>

#include "engine/cell.hpp"

namespace nitro::onnx::tabular::engine {

// A resolved calendar date in civil (proleptic Gregorian) terms.
struct CalendarDate {
  int year;
  int month;       // 1-12
  int day;         // 1-31
  int dayOfYear;   // 1-366
  int weekday;     // Mon=1 .. Sun=7
  int isoWeek;     // 1-53
  int isoYear;     // year the ISO week belongs to
};

// Days since the 1970-01-01 epoch for a civil date; the ordinal used for
// `days_since` (a civil date difference, not a timestamp/86400 difference,
// §5.6).
long long civilOrdinal(int year, int month, int day);

// Whether `year` is a proleptic Gregorian leap year.
bool isLeapYear(int year);

// Number of days in the given month (1-12) of `year`.
int daysInMonth(int year, int month);

// Parses a date cell: an ISO YYYY-MM-DD string (a trailing time part is
// truncated) or a numeric epoch timestamp. Returns false when the cell is
// missing; throws InvalidTime when it cannot be resolved to a calendar date.
// `timestampMilliseconds` selects second vs millisecond epoch input.
bool parseCalendarCell(const CellValue& cell, bool timestampMilliseconds, CalendarDate& out);

}  // namespace nitro::onnx::tabular::engine
