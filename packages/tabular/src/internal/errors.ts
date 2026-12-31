// ------------------------------------------------------------------------------
// Error codes and their text form on the wire.
//
// Nitro turns a C++ exception into a JS Error that carries the message only, so
// the code travels as a "CODE: detail" prefix and is split back out here
// (design §9.4). The prefix format is part of the native contract: adding a
// code means adding it to this union in the same commit.
//
// The C++ half of this contract is `cpp/TabularErrors.def`; a generated test
// parses that file and fails when the two sets differ, so a new code must be
// added to both in the same commit.
// ------------------------------------------------------------------------------

/** Every code the native side may raise (design §9.4). */
export const TABULAR_ERROR_CODES = [
  "NOT_LOADED",
  "ALREADY_LOADED",
  "LOAD_IN_PROGRESS",
  "RUN_IN_PROGRESS",
  "UNLOAD_IN_FLIGHT",
  "CONFIG_INVALID",
  "MODEL_LOAD_FAILED",
  "MODEL_CONTRACT_MISMATCH",
  "SCHEMA_REVISION_MISMATCH",
  "SCHEMA_TYPE_MISMATCH",
  "MISSING_TIME_COLUMN",
  "INVALID_TIME",
  "DUPLICATE_ROW_KEY",
  "WINDOW_SPEC_INVALID",
  "TRANSFORM_INVALID",
  "FEATURE_INVALID",
  "MATCH_MULTIPLE_CANDIDATES",
  "NON_FINITE_VALUE",
  "BATCH_EMPTY",
  "BATCH_TOO_LARGE",
  "BATCH_VALIDATION_FAILED",
  "VOCAB_MISSING",
  "ASSET_MISSING",
  "ASSET_HASH_MISMATCH",
  "ASSET_PATH_ESCAPE",
  "MANIFEST_INVALID",
  "STATIC_BATCH_UNSUPPORTED",
  "PROVIDER_REQUIRES_STATIC_BATCH",
  "DTYPE_CAST_REJECTED",
  "OUT_OF_RANGE_OUTPUT",
  "FEATURE_DEPENDENCY_CYCLE",
  "FEATURE_DEPENDENCY_UNSUPPORTED",
  "MODEL_RUN_FAILED",
  "TIMEZONE_UNSUPPORTED",
  "SERIES_TOO_SHORT",
  "SERIES_SHAPE_INVALID",
] as const;

export type TabularErrorCode = (typeof TABULAR_ERROR_CODES)[number];

/**
 * `cause` values carried by the `BATCH_VALIDATION_FAILED` envelope. They reuse
 * the top-level code set; no separate, incomplete reason string list exists
 * (design §9.4, scheme B).
 */
export type BatchValidationCause =
  | "FEATURE_INVALID"
  | "SCHEMA_TYPE_MISMATCH"
  | "NON_FINITE_VALUE"
  | "MISSING_TIME_COLUMN"
  | "INVALID_TIME"
  | "DUPLICATE_ROW_KEY"
  | "MATCH_MULTIPLE_CANDIDATES";

const CODES: ReadonlySet<string> = new Set(TABULAR_ERROR_CODES);
const CAUSES: ReadonlySet<string> = new Set<BatchValidationCause>([
  "FEATURE_INVALID",
  "SCHEMA_TYPE_MISMATCH",
  "NON_FINITE_VALUE",
  "MISSING_TIME_COLUMN",
  "INVALID_TIME",
  "DUPLICATE_ROW_KEY",
  "MATCH_MULTIPLE_CANDIDATES",
]);

/** Source side the offending row came from. */
export type RowSource = "rows" | "history" | "future";

/**
 * A rejected tabular call. `code` classifies the failure; `message` says why.
 *
 * `BATCH_VALIDATION_FAILED` is the envelope: the concrete failure lives in
 * `cause`, with `rowIndex` (original rows index, not the merged history index),
 * `feature` and `source`. Model-load and model-output errors do not use this
 * envelope and carry a top-level code directly.
 */
export class TabularError extends Error {
  readonly code: TabularErrorCode;
  readonly cause?: BatchValidationCause;
  readonly rowIndex?: number;
  readonly feature?: string;
  readonly source?: RowSource;

  constructor(
    code: TabularErrorCode,
    message: string,
    detail?: { cause?: BatchValidationCause; rowIndex?: number; feature?: string; source?: RowSource },
  ) {
    super(message);
    this.name = "TabularError";
    this.code = code;
    this.cause = detail?.cause;
    this.rowIndex = detail?.rowIndex;
    this.feature = detail?.feature;
    this.source = detail?.source;
  }
}

// Envelope wire form:
//   BATCH_VALIDATION_FAILED: cause=FEATURE_INVALID rowIndex=3 feature=revenue source=rows; <detail>
const ENVELOPE_RE =
  /^BATCH_VALIDATION_FAILED: cause=([A-Z][A-Z0-9_]*)(?:\s+rowIndex=(\d+))?(?:\s+feature=([^\s;]+))?(?:\s+source=(rows|history|future))?(?:;\s*([\s\S]*))?$/;
const CODE_RE = /^(?:[\w.$]+\([^)]*\):\s*)?([A-Z][A-Z0-9_]*):\s*([\s\S]*)$/;

/**
 * Turns a native rejection into a TabularError.
 *
 * Anything that does not carry a known prefix is rethrown untouched: a
 * TypeError from a wrong argument shape, for instance, must reach the caller
 * as-is rather than become CONFIG_INVALID.
 */
export function toTabularError(error: unknown): unknown {
  if (error instanceof TabularError) {
    return error;
  }
  if (!(error instanceof Error)) {
    return error;
  }
  const message = error.message;

  const envelope = ENVELOPE_RE.exec(message);
  if (envelope != null && CAUSES.has(envelope[1]!)) {
    return new TabularError(
      "BATCH_VALIDATION_FAILED",
      (envelope[5] ?? "").trim() || "batch validation failed",
      {
        cause: envelope[1] as BatchValidationCause,
        rowIndex: envelope[2] != null ? Number(envelope[2]) : undefined,
        feature: envelope[3],
        source: envelope[4] as RowSource | undefined,
      },
    );
  }

  const match = CODE_RE.exec(message);
  if (match == null) {
    return error;
  }
  const code = match[1]!;
  if (!CODES.has(code)) {
    return error;
  }
  const detail = match[2]!.trim();
  return new TabularError(code as TabularErrorCode, detail.length > 0 ? detail : code);
}
