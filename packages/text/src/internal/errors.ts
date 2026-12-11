// ------------------------------------------------------------------------------
// Error codes and their text form on the wire.
//
// Nitro turns a C++ exception into a JS Error that carries the message only,
// so the code travels as a "CODE: detail" prefix and is split back out here
// (design §8.10). The prefix format is part of the native contract: adding a
// code means adding it to this union in the same commit.
// ------------------------------------------------------------------------------

/**
 * Every code the native side may raise (design §8.10, P2-gaps §5.4).
 *
 * The C++ half of this contract is `cpp/TextErrors.def`; `tests/error_codes_test.mjs`
 * parses that file and fails when the two sets differ, so a new code must be
 * added to both in the same commit.
 */
export const TEXT_ERROR_CODES = [
  "INVALID_UNICODE_INPUT",
  "EMPTY_TEXT",
  "INVALID_INPUT",
  "NOT_LOADED",
  "ALREADY_LOADED",
  "LOAD_IN_PROGRESS",
  "RUN_IN_PROGRESS",
  "UNLOAD_IN_FLIGHT",
  "CONFIG_INVALID",
  "MODEL_LOAD_FAILED",
  "MODEL_CONTRACT_MISMATCH",
  "INPUT_TOO_LONG",
  "BATCH_TOO_LARGE",
  "PREFIX_BOUNDARY_UNRESOLVED",
  "PREFIX_UNSUPPORTED",
  "TOKENIZER_OFFSET_UNAVAILABLE",
  "TOKENIZER_ABI_MISMATCH",
  "UNSUPPORTED_TASK",
  "FEATURE_UNAVAILABLE",
  "INFERENCE_FAILED",
  // P2 asset and lease layer.
  "ASSET_NOT_FOUND",
  "ASSET_INTEGRITY_MISMATCH",
  "ASSET_EXTRACT_FAILED",
  "COMPONENT_UNAVAILABLE",
  "LANGUAGE_UNAVAILABLE",
  "MODEL_SEMANTIC_MISMATCH",
  "TOKENIZER_LAYOUT_UNSUPPORTED",
  "LEMMA_NOT_FOUND",
  "REQUEST_CANCELLED",
  "MEMORY_LIMIT_EXCEEDED",
] as const;

export type TextErrorCode = (typeof TEXT_ERROR_CODES)[number];

const CODES: ReadonlySet<string> = new Set(TEXT_ERROR_CODES);

/** Thrown for every failure this package raises. `code` is the contract. */
export class TextError extends Error {
  readonly code: TextErrorCode;
  /** Index of the offending sample, when the native side reports one. */
  readonly index?: number;

  constructor(code: TextErrorCode, message: string, index?: number) {
    super(message);
    this.name = "TextError";
    this.code = code;
    this.index = index;
  }
}

/**
 * Turns a native rejection into a TextError.
 *
 * Anything that does not carry a known prefix is rethrown untouched: a
 * TypeError from a wrong argument shape, for instance, must reach the caller
 * as-is rather than become INVALID_INPUT (design §8.10.1).
 */
export function toTextError(error: unknown): unknown {
  if (error instanceof TextError) {
    return error;
  }
  if (!(error instanceof Error)) {
    return error;
  }
  // Nitro prefixes a synchronous throw with `HybridObject.method(...): `, so the
  // code is not necessarily at offset 0. The prefix is optional and anchored:
  // an arbitrary "foo: NOT_LOADED" later in the text must not be reclassified.
  const match = /^(?:[\w.$]+\([^)]*\):\s*)?([A-Z][A-Z0-9_]*):\s*([\s\S]*)$/.exec(error.message);
  if (match == null) {
    return error;
  }
  const code = match[1]!;
  if (!CODES.has(code)) {
    return error;
  }
  const detail = match[2]!.trim();
  // `INPUT_TOO_LONG` carries the offending row so callers can point at it.
  const indexMatch = /^sample (\d+)/.exec(detail);
  return new TextError(
    code as TextErrorCode,
    detail.length > 0 ? detail : code,
    indexMatch ? Number(indexMatch[1]) : undefined
  );
}
