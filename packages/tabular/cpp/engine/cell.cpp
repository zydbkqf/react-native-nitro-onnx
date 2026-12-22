#include "engine/cell.hpp"

#include <cctype>
#include <cerrno>
#include <cstdlib>

namespace nitro::onnx::tabular::engine {

namespace {

bool isBlank(const std::string& text) {
  for (const char c : text) {
    if (!std::isspace(static_cast<unsigned char>(c))) return false;
  }
  return true;
}

}  // namespace

bool isBlankString(const std::string& text) { return isBlank(text); }

CellParseResult parseNumericCell(const CellValue& cell, double& out) {
  switch (cell.index()) {
    case 0:  // null
      return CellParseResult::Missing;
    case 1:  // number
      out = std::get<double>(cell);
      return CellParseResult::Ok;
    case 3:  // boolean
      return CellParseResult::TypeMismatch;
    case 2: {  // string
      const std::string& text = std::get<std::string>(cell);
      if (text.empty() || isBlank(text)) return CellParseResult::Missing;
      errno = 0;
      char* end = nullptr;
      const double parsed = std::strtod(text.c_str(), &end);
      if (errno != 0 || *end != '\0') return CellParseResult::TypeMismatch;
      out = parsed;
      return CellParseResult::Ok;
    }
  }
  return CellParseResult::TypeMismatch;
}

}  // namespace nitro::onnx::tabular::engine
