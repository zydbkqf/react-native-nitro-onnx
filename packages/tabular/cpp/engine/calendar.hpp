#pragma once

#include <memory>
#include <string>

#include "TabularErrors.hpp"
#include "base/zonefile.hpp"
#include "engine/cell.hpp"
#include "schema/tabular_schema.hpp"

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

// Resolved local civil date produced by a timezone conversion.
struct LocalCivil {
  int year;
  int month;
  int day;
};

// Wall-clock civil date-time parsed from an offset-less local input.
struct CivilDateTime {
  int year = 0;
  int month = 0;
  int day = 0;
  int hour = 0;
  int minute = 0;
  int second = 0;
};

// How a local wall-clock time resolves against the zone's rules (§5.6 #112).
enum class LocalTimeResolution { Unique, Ambiguous, Nonexistent };

// Candidate absolute instants for a local time. The provider reports the
// candidates only; the reject/earlier/later policy belongs to the CalendarSpec.
struct LocalTimeCandidates {
  LocalTimeResolution resolution = LocalTimeResolution::Unique;
  int64_t epochSeconds[2] = {0, 0};
  uint8_t count = 0;  // Unique=1, Ambiguous=2, Nonexistent=0
};

// Timezone conversion boundary (§5.6). The engine owns calendar math; the
// platform supplies an implementation backed by a consistent IANA rule set so
// both ends resolve the same historical instant to the same local date. The
// default implementation is UTC for host tests and headless fallback.
class ITimezoneProvider {
 public:
  virtual ~ITimezoneProvider() = default;
  // Absolute epoch seconds → civil date in the configured zone.
  virtual LocalCivil toLocalCivil(long long epochSec) const = 0;
  // Local wall-clock time → candidate epoch instants in the configured zone.
  virtual LocalTimeCandidates resolveLocalTime(const CivilDateTime& local) const = 0;
};

// UTC provider: epoch day is the proleptic Gregorian date at 1970-01-01 epoch.
class UtcTimezoneProvider : public ITimezoneProvider {
 public:
  LocalCivil toLocalCivil(long long epochSec) const override;
  LocalTimeCandidates resolveLocalTime(const CivilDateTime& local) const override;
};

// Provider over a fixed-version embedded IANA rule set (§5.6 #112). Reports the
// real Unique / Ambiguous / Nonexistent classification from the parsed tzfile.
class TzdbTimezoneProvider : public ITimezoneProvider {
 public:
  explicit TzdbTimezoneProvider(base::ZoneRule rule);
  LocalCivil toLocalCivil(long long epochSec) const override;
  LocalTimeCandidates resolveLocalTime(const CivilDateTime& local) const override;

 private:
  base::ZoneRule rule_;
};

// Look up the embedded fixed-version tzdb subset by IANA id. Returns null when
// the zone is absent from the subset or the blob fails to parse; the caller
// separates this unavailable-rule case from an ambiguous/nonexistent local time.
std::shared_ptr<ITimezoneProvider> makeTzdbProvider(const std::string& ianaId);

// Whether `year` is a proleptic Gregorian leap year.
bool isLeapYear(int year);

// Number of days in the given month (1-12) of `year`.
int daysInMonth(int year, int month);

// Outcome of the unified date-input resolution (§5.6 parseDateInput).
enum class ParsedKind { CivilDate, EpochInstant, LocalDateTime };

struct ParsedDateTime {
  ParsedKind kind = ParsedKind::CivilDate;
  CalendarDate date;
};

// Unified date-input resolution (§5.6): ISO date/datetime, non-ISO dateFormat
// template, or numeric epoch timestamp. Returns false when the cell is missing;
// throws InvalidTime when it cannot be resolved to a calendar date.
bool parseDateInput(const CellValue& cell, const schema::CalendarSpec* cal,
                    const ITimezoneProvider& tz, ParsedDateTime& out,
                    ErrorContext context = {});

// Parses a date cell under the configured calendar context (§5.6). A plain
// `YYYY-MM-DD` string is a civil date and skips timezone conversion; an epoch
// number and an ISO datetime with an offset are absolute instants converted
// through `tz`; an offset-less ISO datetime is the zone's wall-clock time.
// `cal` may be null for the legacy defaults (ms epoch, ISO Monday, UTC).
// Returns false when the cell is missing; throws InvalidTime when it cannot be
// resolved to a calendar date.
bool parseCalendarCell(const CellValue& cell, const schema::CalendarSpec* cal,
                      const ITimezoneProvider& tz, CalendarDate& out,
                      ErrorContext context = {});

// Week identity under the configured week-start (§6.8 reset key). The Monday
// result matches the ISO calendar; Sunday weeks anchor to the Wednesday of the
// week containing Jan 4, so the week never resets on Jan 1.
void calendarWeek(const CalendarDate& date, schema::WeekStart weekStart,
                  int& weekYear, int& weekNumber);

// Fiscal-year start year (§6.8). A date in month >= startMonth belongs to the
// fiscal year labelled by its natural year; earlier months belong to prior year.
int fiscalYearKey(const CalendarDate& date, int startMonth);

}  // namespace nitro::onnx::tabular::engine
