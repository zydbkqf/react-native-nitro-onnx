// ------------------------------------------------------------------------------
// Public entry point for @react-native-nitro-onnx/tabular.
//
// One install, one surface: a session that owns its loaded model package, schema
// and label table. Rows stay plain records; JavaScript only hands a package
// path and records in and gets predictions out.
// ------------------------------------------------------------------------------

import { NitroModules } from "react-native-nitro-modules";
import type { OnnxTabular } from "./specs/OnnxTabular.nitro.js";
import { toTabularError } from "./internal/errors.js";

export type { TabularErrorCode, BatchValidationCause, RowSource } from "./internal/errors.js";
export { TabularError } from "./internal/errors.js";

export type {
  TabularPlatforms,
  CellValue,
  TabularBatch,
  ModelPathBase,
  ModelPath,
  InsufficientPolicy,
  CalendarUnit,
  WindowSpec,
  GroupingSpec,
  MatchSpec,
  DurationTolerance,
  PeriodAlignment,
  DenominatorPolicy,
  AggregateMissing,
  TransformSpec,
  MissingSpec,
  ContinuousFeature,
  CategoricalFeature,
  CastSpec,
  InputBindingSpec,
  OutputBindingSpec,
  CalendarSpec,
  TabularTask,
  MemoryTier,
  TabularSchema,
  TabularConfig,
  ClassificationPrediction,
  RegressionPrediction,
  ForecastingPrediction,
  TabularPrediction,
  PredictOptions,
  ForecastOptions,
  RunTiming,
  VocabResidentEstimate,
  StreamResidentEstimate,
  TabularSession,
  EvidenceState,
  ExecutionEvidence,
  OnnxTabular,
} from "./specs/OnnxTabular.nitro.js";

// In-place method wrapper for a Nitro hybrid. Two narrow jobs only:
//  1. Map a rejected Promise from a method through `toTabularError` so coded
//     native failures surface as `TabularError`.
//  2. Wrap a hybrid returned synchronously by a method the same way.
// It deliberately does NOT:
//  - unwrap a Promise and wrap the hybrid it resolves to (async results such as
//    predictions are returned raw);
//  - catch a synchronous native exception thrown by `method.apply`; those remain
//    a plain `Error`.
// Methods are shadowed on the object itself rather than through a Proxy: a Proxy
// hides the JSI NativeState and fails when the hybrid is passed back to native.
function wrapHybrid<T extends object>(object: T): T {
  const prototype = Object.getPrototypeOf(object);
  const descriptors = Object.assign(
    {},
    prototype ? Object.getOwnPropertyDescriptors(prototype) : {},
    Object.getOwnPropertyDescriptors(object),
  );
  for (const [key, descriptor] of Object.entries(descriptors)) {
    if (key === "constructor" || typeof descriptor.value !== "function") {
      continue;
    }
    const method = descriptor.value as (...args: unknown[]) => unknown;
    Object.defineProperty(object, key, {
      configurable: true,
      writable: true,
      value: (...args: unknown[]) => {
        const result = method.apply(object, args);
        if (result instanceof Promise) {
          // Map the rejection reason only; the resolved value passes through raw.
          // `toTabularError` returns a mapped Error, which must be rethrown so the
          // rejection keeps rejecting instead of resolving to the Error object.
          return result.catch((error) => {
            throw toTabularError(error);
          });
        }
        if (result !== null && typeof result === "object" && !Array.isArray(result)) {
          return wrapHybrid(result);
        }
        return result;
      },
    });
  }
  return object;
}

/** The shared module: sessions hang off it. */
export function getOnnxTabular(): OnnxTabular {
  const raw = NitroModules.createHybridObject<OnnxTabular>("OnnxTabular");
  return wrapHybrid(raw);
}
