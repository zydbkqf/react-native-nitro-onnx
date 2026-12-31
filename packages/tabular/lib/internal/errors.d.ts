/** Every code the native side may raise (design §9.4). */
export declare const TABULAR_ERROR_CODES: readonly ["NOT_LOADED", "ALREADY_LOADED", "LOAD_IN_PROGRESS", "RUN_IN_PROGRESS", "UNLOAD_IN_FLIGHT", "CONFIG_INVALID", "MODEL_LOAD_FAILED", "MODEL_CONTRACT_MISMATCH", "SCHEMA_REVISION_MISMATCH", "SCHEMA_TYPE_MISMATCH", "MISSING_TIME_COLUMN", "INVALID_TIME", "DUPLICATE_ROW_KEY", "WINDOW_SPEC_INVALID", "TRANSFORM_INVALID", "FEATURE_INVALID", "MATCH_MULTIPLE_CANDIDATES", "NON_FINITE_VALUE", "BATCH_EMPTY", "BATCH_TOO_LARGE", "BATCH_VALIDATION_FAILED", "VOCAB_MISSING", "ASSET_MISSING", "ASSET_HASH_MISMATCH", "ASSET_PATH_ESCAPE", "MANIFEST_INVALID", "STATIC_BATCH_UNSUPPORTED", "PROVIDER_REQUIRES_STATIC_BATCH", "DTYPE_CAST_REJECTED", "OUT_OF_RANGE_OUTPUT", "FEATURE_DEPENDENCY_CYCLE", "FEATURE_DEPENDENCY_UNSUPPORTED", "MODEL_RUN_FAILED", "TIMEZONE_UNSUPPORTED", "SERIES_TOO_SHORT", "SERIES_SHAPE_INVALID"];
export type TabularErrorCode = (typeof TABULAR_ERROR_CODES)[number];
/**
 * `cause` values carried by the `BATCH_VALIDATION_FAILED` envelope. They reuse
 * the top-level code set; no separate, incomplete reason string list exists
 * (design §9.4, scheme B).
 */
export type BatchValidationCause = "FEATURE_INVALID" | "SCHEMA_TYPE_MISMATCH" | "NON_FINITE_VALUE" | "MISSING_TIME_COLUMN" | "INVALID_TIME" | "DUPLICATE_ROW_KEY" | "MATCH_MULTIPLE_CANDIDATES";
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
export declare class TabularError extends Error {
    readonly code: TabularErrorCode;
    readonly cause?: BatchValidationCause;
    readonly rowIndex?: number;
    readonly feature?: string;
    readonly source?: RowSource;
    constructor(code: TabularErrorCode, message: string, detail?: {
        cause?: BatchValidationCause;
        rowIndex?: number;
        feature?: string;
        source?: RowSource;
    });
}
/**
 * Turns a native rejection into a TabularError.
 *
 * Anything that does not carry a known prefix is rethrown untouched: a
 * TypeError from a wrong argument shape, for instance, must reach the caller
 * as-is rather than become CONFIG_INVALID.
 */
export declare function toTabularError(error: unknown): unknown;
