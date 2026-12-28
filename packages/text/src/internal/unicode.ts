// ------------------------------------------------------------------------------
// Input validation that only the JS side can do.
//
// A lone surrogate does not survive the JSI string conversion: `jsi::String`
// hands the engine's own encoding to `utf8()`, which either replaces or
// truncates the unpaired code unit. Whatever arrives in C++ is therefore
// already well-formed, which means the JS wrapper is the only place a caller
// can be told their string was broken (design §4.4, §19.3).
// ------------------------------------------------------------------------------

import { TextError } from "./errors.js";

const HIGH_SURROGATE_START = 0xd800;
const HIGH_SURROGATE_END = 0xdbff;
const LOW_SURROGATE_START = 0xdc00;
const LOW_SURROGATE_END = 0xdfff;

/** True when every surrogate in the string is part of a valid pair. */
export function isWellFormed(value: string): boolean {
  for (let i = 0; i < value.length; i++) {
    const unit = value.charCodeAt(i);
    if (unit >= HIGH_SURROGATE_START && unit <= HIGH_SURROGATE_END) {
      const next = value.charCodeAt(i + 1);
      if (!(next >= LOW_SURROGATE_START && next <= LOW_SURROGATE_END)) {
        return false;
      }
      i++;
    } else if (unit >= LOW_SURROGATE_START && unit <= LOW_SURROGATE_END) {
      return false;
    }
  }
  return true;
}

/** Throws INVALID_UNICODE_INPUT for a lone surrogate; `where` names the argument. */
export function assertWellFormed(value: string, where: string): void {
  if (!isWellFormed(value)) {
    throw new TextError(
      "INVALID_UNICODE_INPUT",
      `${where} contains a lone surrogate`
    );
  }
}

/** Same check over an array, reporting the offending index. */
export function assertWellFormedList(values: string[], where: string): void {
  for (let i = 0; i < values.length; i++) {
    if (!isWellFormed(values[i]!)) {
      throw new TextError(
        "INVALID_UNICODE_INPUT",
        `${where}[${i}] contains a lone surrogate`,
        i
      );
    }
  }
}
