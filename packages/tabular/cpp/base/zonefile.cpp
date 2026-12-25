#include "base/zonefile.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>

namespace nitro::onnx::tabular::base {

namespace {

bool isLeapYear(int y) {
  return y % 4 == 0 && (y % 100 != 0 || y % 400 == 0);
}

// Year span the footer calendar math supports; years outside are clamped so the
// civil→days conversion cannot hit integer-division / int64 overflow. The
// unified parser rejects out-of-range civil years upstream; this is a defensive
// bound for the base layer.
constexpr int kFooterMinYear = 1900;
constexpr int kFooterMaxYear = 2200;

int daysInMonth(int y, int m) {
  static const int dim[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
  if (m == 2 && isLeapYear(y)) return 29;
  return dim[m - 1];
}

// Civil calendar date (proleptic Gregorian) → days since 1970-01-01.
int64_t civilToDays(int y, int m, int d) {
  y -= m <= 2;
  const int64_t era = (y >= 0 ? y : y - 399) / 400;
  const int yoe = static_cast<int>(y - era * 400);
  const int doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
  const int doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
  return era * 146097 + doe - 719468;
}

// Epoch seconds → civil calendar fields (UTC).
void epochToCivil(int64_t epoch, int& y, int& m, int& d, int& hh, int& mm, int& ss) {
  int64_t days = epoch / 86400;
  int rem = static_cast<int>(epoch - days * 86400);
  if (rem < 0) {
    --days;
    rem += 86400;
  }
  hh = rem / 3600;
  mm = (rem % 3600) / 60;
  ss = rem % 60;

  // Howard Hinnant's civil_from_days.
  const int64_t z = days + 719468;
  const int64_t era = (z >= 0 ? z : z - 146096) / 146097;
  const int doe = static_cast<int>(z - era * 146097);
  const int yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
  const int yy = static_cast<int>(era * 400 + yoe);
  const int doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
  const int mp = (5 * doy + 2) / 153;
  d = doy - (153 * mp + 2) / 5 + 1;
  m = mp + (mp < 10 ? 3 : -9);
  y = yy + (m <= 2);
}

// Date of the `week`-th `weekday` (0=Sunday) in the given month; week 5 is the
// last occurrence.
int nthWeekdayDate(int y, int m, int week, int weekday) {
  const int firstWd = static_cast<int>((civilToDays(y, m, 1) + 4) % 7);
  const int offset = (weekday - firstWd + 7) % 7;
  int day = 1 + offset + (week - 1) * 7;
  if (week == 5) {
    const int dim = daysInMonth(y, m);
    if (day > dim) day -= 7;
  }
  return day;
}

// 1-based day-of-year for a civil date.
int civilToDoy(int y, int m, int day) {
  int doy = day;
  for (int mm = 1; mm < m; ++mm) doy += daysInMonth(y, mm);
  return doy;
}

// Resolve a 1-based day-of-year to a civil date. `julian` counts the leap day
// out (Jn form, fixed February length 28); otherwise the leap day counts.
void doyToCivil(int y, int doy1, bool julian, int& m, int& day) {
  static constexpr int dim[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
  const int feb = (julian || !isLeapYear(y)) ? 28 : 29;
  int rem = doy1;
  for (int mm = 1; mm <= 12; ++mm) {
    const int dmax = (mm == 2) ? feb : dim[mm - 1];
    if (rem <= dmax) {
      m = mm;
      day = rem;
      return;
    }
    rem -= dmax;
  }
  m = 12;
  day = 31;
}

// 1-based day-of-year for one footer rule end, in the given year's calendar order.
int ruleDoy(ZoneRule::FooterRule::RuleType type, int y, int month, int week,
            int weekday, int dayOfYear) {
  if (type == ZoneRule::FooterRule::RuleType::MonthWeekday) {
    return civilToDoy(y, month, nthWeekdayDate(y, month, week, weekday));
  }
  if (type == ZoneRule::FooterRule::RuleType::Julian) return dayOfYear;
  return dayOfYear + 1;  // bare n is zero-based
}

// Parse a POSIX-style signed offset into seconds east of UTC. POSIX expresses
// offsets as local-minus-UTC with west positive, so the sign is reversed here.
// Returns false on a malformed token. `text` is advanced past the token.
bool parsePosixOffset(std::string_view& text, int32_t& eastSeconds) {
  if (text.empty()) return false;
  int sign = 1;
  if (text[0] == '-') {
    sign = -1;
    text.remove_prefix(1);
  } else if (text[0] == '+') {
    text.remove_prefix(1);
  }
  if (text.empty() || !std::isdigit(static_cast<unsigned char>(text[0]))) return false;
  int hours = 0;
  while (!text.empty() && std::isdigit(static_cast<unsigned char>(text[0]))) {
    hours = hours * 10 + (text[0] - '0');
    text.remove_prefix(1);
  }
  int minutes = 0;
  int seconds = 0;
  if (!text.empty() && text[0] == ':') {
    text.remove_prefix(1);
    if (text.size() < 2 || !std::isdigit(static_cast<unsigned char>(text[0])) ||
        !std::isdigit(static_cast<unsigned char>(text[1]))) {
      return false;
    }
    minutes = (text[0] - '0') * 10 + (text[1] - '0');
    text.remove_prefix(2);
    if (!text.empty() && text[0] == ':') {
      text.remove_prefix(1);
      if (text.size() < 2 || !std::isdigit(static_cast<unsigned char>(text[0])) ||
          !std::isdigit(static_cast<unsigned char>(text[1]))) {
        return false;
      }
      seconds = (text[0] - '0') * 10 + (text[1] - '0');
      text.remove_prefix(2);
    }
  }
  if (hours > 23 || minutes > 59 || seconds > 59) return false;
  eastSeconds = -sign * (hours * 3600 + minutes * 60 + seconds);
  return true;
}

// Skip an alphabetic POSIX abbreviation.
bool readAbbrev(std::string_view& text) {
  if (text.empty() || !std::isalpha(static_cast<unsigned char>(text[0]))) return false;
  while (!text.empty() && std::isalpha(static_cast<unsigned char>(text[0]))) {
    text.remove_prefix(1);
  }
  return true;
}

// Parse one transition rule: Mm.w.d (nth weekday), Jn (Julian day, leap day
// excluded), or bare n (day of year, zero-based). Optional /hh[:mm[:ss]] sets
// the transition local time. Advances `text` past the rule.
bool parseRule(std::string_view& text, ZoneRule::FooterRule::RuleType& type,
               int16_t& month, int16_t& week, int16_t& weekday,
               int16_t& dayOfYear, int32_t& atSeconds) {
  if (text.empty()) return false;
  auto readInt = [&](int& out) -> bool {
    if (text.empty() || !std::isdigit(static_cast<unsigned char>(text[0]))) return false;
    out = 0;
    while (!text.empty() && std::isdigit(static_cast<unsigned char>(text[0]))) {
      out = out * 10 + (text[0] - '0');
      text.remove_prefix(1);
    }
    return true;
  };

  if (text[0] == 'M') {
    type = ZoneRule::FooterRule::RuleType::MonthWeekday;
    text.remove_prefix(1);
    int m, w, d;
    if (!readInt(m) || text.empty() || text[0] != '.' || (text.remove_prefix(1), !readInt(w)) ||
        text.empty() || text[0] != '.' || (text.remove_prefix(1), !readInt(d))) {
      return false;
    }
    if (m < 1 || m > 12 || w < 1 || w > 5 || d < 0 || d > 6) return false;
    month = static_cast<int16_t>(m);
    week = static_cast<int16_t>(w);
    weekday = static_cast<int16_t>(d);
  } else if (text[0] == 'J') {
    type = ZoneRule::FooterRule::RuleType::Julian;
    text.remove_prefix(1);
    int n;
    if (!readInt(n) || n < 1 || n > 365) return false;
    dayOfYear = static_cast<int16_t>(n);
  } else if (std::isdigit(static_cast<unsigned char>(text[0]))) {
    type = ZoneRule::FooterRule::RuleType::DayOfYear;
    int n;
    if (!readInt(n) || n < 0 || n > 365) return false;
    dayOfYear = static_cast<int16_t>(n);
  } else {
    return false;
  }

  atSeconds = 2 * 3600;
  if (!text.empty() && text[0] == '/') {
    text.remove_prefix(1);
    int h, mi = 0, ss = 0;
    if (!readInt(h)) return false;
    if (!text.empty() && text[0] == ':') {
      text.remove_prefix(1);
      if (!readInt(mi)) return false;
    }
    if (!text.empty() && text[0] == ':') {
      text.remove_prefix(1);
      if (!readInt(ss)) return false;
    }
    if (h > 23 || mi > 59 || ss > 59) return false;
    atSeconds = h * 3600 + mi * 60 + ss;
  }
  return true;
}

// Decode the POSIX TZ footer (RFC 8536 §3.3) into the future-rule subset.
// Returns false for forms this layer does not model (Jn / day-of-year, second
// offsets, trailing garbage, or a rule sequence missing its daylight
// abbreviation). A footer with no DST resolves to a fixed standard offset
// (active = false).
bool parseFooter(std::string_view footer, ZoneRule::FooterRule& f) {
  std::string_view t = footer;
  if (!readAbbrev(t)) return false;  // standard abbreviation
  if (!parsePosixOffset(t, f.stdOffsetSeconds)) return false;

  if (!t.empty() && std::isalpha(static_cast<unsigned char>(t[0]))) {
    if (!readAbbrev(t)) return false;  // daylight abbreviation
    // Explicit daylight offset: a digit (or sign) starts the token; otherwise
    // the default is standard plus one hour.
    if (!t.empty() && (std::isdigit(static_cast<unsigned char>(t[0])) || t[0] == '+' || t[0] == '-')) {
      if (!parsePosixOffset(t, f.dstOffsetSeconds)) return false;
    } else {
      f.dstOffsetSeconds = f.stdOffsetSeconds + 3600;
    }
    if (t.empty() || t[0] != ',') return false;
    t.remove_prefix(1);
    if (!parseRule(t, f.startType, f.startMonth, f.startWeek, f.startWeekday,
                   f.startDayOfYear, f.startAtSeconds)) {
      return false;
    }
    if (t.empty() || t[0] != ',') return false;
    t.remove_prefix(1);
    if (!parseRule(t, f.endType, f.endMonth, f.endWeek, f.endWeekday,
                   f.endDayOfYear, f.endAtSeconds)) {
      return false;
    }
    f.active = true;
  } else {
    // Fixed standard time with no DST: nothing may follow the std offset.
    if (!t.empty()) return false;
    f.active = false;
    f.dstOffsetSeconds = f.stdOffsetSeconds;
  }
  return true;
}

// Concrete epoch boundaries of a single year's two footer transitions.
void footerTransitionEpochs(const ZoneRule::FooterRule& f, int y, int64_t& startEpoch,
                            int64_t& endEpoch) {
  if (y < kFooterMinYear) y = kFooterMinYear;
  if (y > kFooterMaxYear) y = kFooterMaxYear;
  const int startDoy = ruleDoy(f.startType, y, f.startMonth, f.startWeek, f.startWeekday,
                               f.startDayOfYear);
  const int endDoy = ruleDoy(f.endType, y, f.endMonth, f.endWeek, f.endWeekday,
                             f.endDayOfYear);
  int sm, sd, em, ed;
  doyToCivil(y, startDoy, f.startType == ZoneRule::FooterRule::RuleType::Julian, sm, sd);
  doyToCivil(y, endDoy, f.endType == ZoneRule::FooterRule::RuleType::Julian, em, ed);
  startEpoch =
      civilToDays(y, sm, sd) * 86400 + f.startAtSeconds - f.stdOffsetSeconds;
  endEpoch =
      civilToDays(y, em, ed) * 86400 + f.endAtSeconds - f.dstOffsetSeconds;
}

// Seconds east of UTC for an epoch past the last explicit transition, using
// the footer's recurring annual rule.
int32_t footerOffsetAtImpl(const ZoneRule::FooterRule& f, int64_t epoch) {
  int y, mo, d, hh, mm, ss;
  epochToCivil(epoch, y, mo, d, hh, mm, ss);

  int64_t startEpoch, endEpoch;
  footerTransitionEpochs(f, y, startEpoch, endEpoch);

  const int startDoy = ruleDoy(f.startType, y, f.startMonth, f.startWeek, f.startWeekday,
                               f.startDayOfYear);
  const int endDoy = ruleDoy(f.endType, y, f.endMonth, f.endWeek, f.endWeekday,
                             f.endDayOfYear);
  const bool northern = startDoy < endDoy;
  const bool inDst = northern ? (epoch >= startEpoch && epoch < endEpoch)
                              : (epoch >= startEpoch || epoch < endEpoch);
  return inDst ? f.dstOffsetSeconds : f.stdOffsetSeconds;
}

class Reader {
 public:
  explicit Reader(std::string_view bytes) : bytes_(bytes) {}

  bool ok() const { return ok_; }

  size_t position() const { return pos_; }
  void setPosition(size_t pos) { pos_ = pos; }

  size_t pos_ = 0;

  bool enough(size_t n) {
    if (pos_ + n > bytes_.size()) {
      ok_ = false;
      return false;
    }
    return true;
  }

  uint8_t u8() {
    if (!enough(1)) return 0;
    return static_cast<uint8_t>(bytes_[pos_++]);
  }

  uint32_t be32() {
    if (!enough(4)) return 0;
    const uint8_t* p = reinterpret_cast<const uint8_t*>(bytes_.data() + pos_);
    pos_ += 4;
    return static_cast<uint32_t>(p[0]) << 24 | static_cast<uint32_t>(p[1]) << 16 |
           static_cast<uint32_t>(p[2]) << 8 | static_cast<uint32_t>(p[3]);
  }

  int64_t be64() {
    if (!enough(8)) return 0;
    const uint8_t* p = reinterpret_cast<const uint8_t*>(bytes_.data() + pos_);
    pos_ += 8;
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v = (v << 8) | p[i];
    return static_cast<int64_t>(v);
  }

 private:
  std::string_view bytes_;
  bool ok_ = true;
};

// Parse one TZif segment. `wide` selects 64-bit transition/leap records.
bool parseSegment(Reader& r, bool wide, ZoneRule& out) {
  const uint32_t ttisgmtCnt = r.be32();
  const uint32_t ttisstdCnt = r.be32();
  const uint32_t leapCnt = r.be32();
  const uint32_t timeCnt = r.be32();
  const uint32_t typeCnt = r.be32();
  const uint32_t charCnt = r.be32();
  if (!r.ok()) return false;

  std::vector<int64_t> times;
  times.reserve(timeCnt);
  for (uint32_t i = 0; i < timeCnt; ++i) {
    times.push_back(wide ? r.be64() : static_cast<int64_t>(static_cast<int32_t>(r.be32())));
  }
  std::vector<uint8_t> types;
  types.reserve(timeCnt);
  for (uint32_t i = 0; i < timeCnt; ++i) types.push_back(r.u8());

  struct Info {
    int32_t offset;
    uint8_t dst;
    uint8_t abbr;
  };
  std::vector<Info> infos;
  infos.reserve(typeCnt);
  for (uint32_t i = 0; i < typeCnt; ++i) {
    const int32_t offset = static_cast<int32_t>(r.be32());
    const uint8_t dst = r.u8();
    const uint8_t abbr = r.u8();
    infos.push_back({offset, dst, abbr});
  }
  if (!r.enough(charCnt)) return false;
  r.pos_ += charCnt;

  const size_t leapRecord = wide ? 16 : 8;
  if (!r.enough(static_cast<size_t>(leapCnt) * leapRecord)) return false;
  r.pos_ += static_cast<size_t>(leapCnt) * leapRecord;
  if (!r.enough(ttisstdCnt + ttisgmtCnt)) return false;
  r.pos_ += ttisstdCnt + ttisgmtCnt;
  if (!r.ok()) return false;

  out.transitions.clear();
  out.transitions.reserve(timeCnt);
  for (uint32_t i = 0; i < timeCnt; ++i) {
    const uint8_t ti = types[i];
    if (ti >= typeCnt) return false;
    out.transitions.push_back({times[i], infos[ti].offset, infos[ti].dst != 0});
  }
  // The local type in use before the first listed transition is ttinfo[0]
  // (RFC 8536 §3.2), not the type referenced by the first transition record.
  if (!infos.empty()) {
    out.initialOffsetSeconds = infos[0].offset;
    out.initialDst = infos[0].dst != 0;
  }
  return true;
}

}  // namespace

int32_t footerOffsetAt(const ZoneRule::FooterRule& footer, int64_t epoch) {
  return footerOffsetAtImpl(footer, epoch);
}

void materializeFooterIntervals(const ZoneRule::FooterRule& footer, int approxYear,
                                int64_t floorEpoch, std::vector<ZoneTransition>& out) {
  std::vector<int64_t> bounds;
  bounds.reserve(6);
  for (int y = approxYear - 1; y <= approxYear + 1; ++y) {
    int64_t startEpoch, endEpoch;
    footerTransitionEpochs(footer, y, startEpoch, endEpoch);
    bounds.push_back(startEpoch);
    bounds.push_back(endEpoch);
  }
  std::sort(bounds.begin(), bounds.end());
  bounds.erase(std::unique(bounds.begin(), bounds.end()), bounds.end());

  int64_t prev = floorEpoch;
  for (int64_t b : bounds) {
    if (b <= floorEpoch) continue;
    out.push_back({prev, footerOffsetAtImpl(footer, prev), false});
    prev = b;
  }
  out.push_back({prev, footerOffsetAtImpl(footer, prev), false});
}

std::optional<ZoneRule> parseZoneFile(std::string_view bytes) {
  if (bytes.size() < 20) return std::nullopt;
  if (std::memcmp(bytes.data(), "TZif", 4) != 0) return std::nullopt;
  const uint8_t version = static_cast<uint8_t>(bytes[4]);

  Reader first(bytes);
  first.setPosition(20);  // magic(4) + version(1) + reserved(15)
  ZoneRule rule;
  if (!parseSegment(first, false, rule)) return std::nullopt;

  if (version >= '2') {
    Reader second(bytes);
    second.setPosition(first.position());
    if (!second.enough(20)) return std::nullopt;
    second.setPosition(second.position() + 20);  // second segment header
    ZoneRule wideRule;
    if (!parseSegment(second, true, wideRule)) return std::nullopt;

    // Bytes left after the second segment are the POSIX TZ footer.
    std::string_view footer = bytes.substr(second.position());
    while (!footer.empty() && (footer.front() == '\n' || footer.front() == ' ')) {
      footer.remove_prefix(1);
    }
    while (!footer.empty() && (footer.back() == '\n' || footer.back() == ' ' ||
                               footer.back() == '\r')) {
      footer.remove_suffix(1);
    }
    // Fail closed: a present footer that this subset cannot model (or a
    // corrupted one) rejects the blob instead of silently retaining the last
    // recorded offset for future dates.
    if (!footer.empty() && !parseFooter(footer, wideRule.footer)) {
      return std::nullopt;
    }
    return wideRule;
  }
  return rule;
}

int32_t offsetAt(const ZoneRule& rule, int64_t epoch) {
  if (rule.transitions.empty()) return rule.initialOffsetSeconds;
  // Last transition whose epoch <= epoch.
  size_t lo = 0;
  size_t hi = rule.transitions.size();
  while (lo < hi) {
    const size_t mid = (lo + hi) / 2;
    if (rule.transitions[mid].epoch <= epoch) lo = mid + 1;
    else hi = mid;
  }
  if (lo == 0) return rule.initialOffsetSeconds;
  const int32_t last = rule.transitions[lo - 1].offsetSeconds;
  // Footer-backed zones compute past the last explicit transition from the
  // recurring annual rule. A v1 / no-footer blob has no future rule, so the
  // last recorded offset is retained as a fixed-offset extension (see hpp).
  if (rule.footer.active && epoch > rule.transitions.back().epoch) {
    return footerOffsetAt(rule.footer, epoch);
  }
  return last;
}

}  // namespace nitro::onnx::tabular::base
