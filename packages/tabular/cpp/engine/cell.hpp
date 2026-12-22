#pragma once

#include <string>
#include <variant>

namespace nitro::onnx::tabular::engine {

// Boundary cell before feature resolution. `monostate` is null; mirrors the JS
// CellValue variant without pulling Nitro types into the engine layer.
using CellValue = std::variant<std::monostate, double, std::string, bool>;

enum class CellParseResult { Ok, Missing, TypeMismatch };

// True when the string is empty or whitespace-only; such a cell is missing.
bool isBlankString(const std::string& text);

// §5.5. Null / empty / whitespace-only string → missing; a number passes
// through; a numeric string parses under the fixed strict format; booleans and
// non-numeric strings are a type mismatch (never coerced to 0/1).
//
// On Ok `out` holds the parsed double; on Missing the cell contributed no
// value; TypeMismatch means the caller must reject the row rather than guess.
CellParseResult parseNumericCell(const CellValue& cell, double& out);

}  // namespace nitro::onnx::tabular::engine
