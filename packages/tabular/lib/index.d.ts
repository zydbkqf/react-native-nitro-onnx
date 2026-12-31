import type { OnnxTabular } from "./specs/OnnxTabular.nitro.js";
export type { TabularErrorCode, BatchValidationCause, RowSource } from "./internal/errors.js";
export { TabularError } from "./internal/errors.js";
export type { TabularPlatforms, CellValue, TabularBatch, ModelPathBase, ModelPath, InsufficientPolicy, CalendarUnit, WindowSpec, GroupingSpec, MatchSpec, DurationTolerance, PeriodAlignment, DenominatorPolicy, AggregateMissing, TransformSpec, MissingSpec, ContinuousFeature, CategoricalFeature, CastSpec, InputBindingSpec, OutputBindingSpec, CalendarSpec, TabularTask, MemoryTier, TabularSchema, TabularConfig, ClassificationPrediction, RegressionPrediction, ForecastingPrediction, TabularPrediction, PredictOptions, ForecastOptions, RunTiming, VocabResidentEstimate, StreamResidentEstimate, TabularSession, EvidenceState, ExecutionEvidence, OnnxTabular, } from "./specs/OnnxTabular.nitro.js";
/** The shared module: sessions hang off it. */
export declare function getOnnxTabular(): OnnxTabular;
