#include "base/zonefile.hpp"

#include <cstring>

namespace nitro::onnx::tabular::base {

namespace {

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
  if (!infos.empty()) {
    out.initialOffsetSeconds = infos[types.front()].offset;
    out.initialDst = infos[types.front()].dst != 0;
  }
  return true;
}

}  // namespace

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
  return rule.transitions[lo - 1].offsetSeconds;
}

}  // namespace nitro::onnx::tabular::base
