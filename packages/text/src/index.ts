// ------------------------------------------------------------------------------
// Public entry point (design §8.0).
//
// The facade owns everything the native layer cannot do by itself: default
// argument filling, UTF-16 well-formedness, and turning the "CODE: detail"
// message prefix back into a typed error. It hands nothing through untouched
// that a caller could observe breaking a contract.
// ------------------------------------------------------------------------------

import { NitroModules } from "react-native-nitro-modules";

import type {
  ActivationKind as ActivationSpec,
  ClassificationLabel as ClassificationLabelSpec,
  ClassificationResult as ClassificationResultSpec,
  ClassifyOptions as ClassifyOptionsSpec,
  CompleterConfig as CompleterConfigSpec,
  DtypeOverrideEntry as DtypeOverrideEntrySpec,
  EncodeKindOptions as EncodeKindOptionsSpec,
  EpPreference as EpPreferenceSpec,
  EmbeddingResult as EmbeddingResultSpec,
  EntityResult as EntityResultSpec,
  ModelDType as ModelDTypeSpec,
  ModelPrefix as ModelPrefixSpec,
  NerOptions as NerOptionsSpec,
  SummarizerConfig as SummarizerConfigSpec,
  SummaryOptions as SummaryOptionsSpec,
  SentenceSegmenterConfig as SentenceSegmenterConfigSpec,
  SentenceSpan as SentenceSpanSpec,
  ReadabilityConfig as ReadabilityConfigSpec,
  ReadabilityReport as ReadabilityReportSpec,
  TextReadabilityAnalyzer as TextReadabilityAnalyzerSpec,
  KeywordConfig as KeywordConfigSpec,
  TextKeywordExtractor as TextKeywordExtractorSpec,
  PunctuatorConfig as PunctuatorConfigSpec,
  TextPunctuator as TextPunctuatorSpec,
  TextSentenceSegmenter as TextSentenceSegmenterSpec,
  TextSummarizer as TextSummarizerSpec,
  TokenIdBatch as TokenIdBatchSpec,
  PoolingKind as PoolingSpec,
  SimilarityOptions as SimilarityOptionsSpec,
  TextClassifier as TextClassifierSpec,
  TextEncoder as TextEncoderSpec,
  TextNer as TextNerSpec,
  TextPos as TextPosSpec,
  TextModelConfig as TextModelConfigSpec,
  TextReranker as TextRerankerSpec,
  TextSemanticMatcher as TextSemanticMatcherSpec,
  RankedDocument as RankedDocumentSpec,
  DependencyParserConfig as DependencyParserConfigSpec,
  DependencyTree as DependencyTreeSpec,
  TextDependencyParser as TextDependencyParserSpec,
  LemmatizerConfig as LemmatizerConfigSpec,
  TextLemmatizer as TextLemmatizerSpec,
  LemmaToken as LemmaTokenSpec,
  LexiconIndexInfo as LexiconIndexInfoSpec,
  InflectorConfig as InflectorConfigSpec,
  TextInflector as TextInflectorSpec,
  RewriteConfig as RewriteConfigSpec,
  TextRewriter as TextRewriterSpec,
  RewriteResult as RewriteResultSpec,
  RewriteGuard as RewriteGuardSpec,
  Seq2SeqSpecialTokens as Seq2SeqSpecialTokensSpec,
  MorphToken as MorphTokenSpec,
  MorphAnalysis as MorphAnalysisSpec,
  ParadigmEntry as ParadigmEntrySpec,
  UdFeatures as UdFeaturesSpec,
  CjkSpellConfig as CjkSpellConfigSpec,
  TextCjkSpellChecker as TextCjkSpellCheckerSpec,
  CjkSuggestion as CjkSuggestionSpec,
  TextGrammarChecker as TextGrammarCheckerSpec,
  GrammarReport as GrammarReportSpec,
  GrammarSuggestion as GrammarSuggestionSpec,
  CompleterScorer,
  NgramJiebaConfig,
  CjkCheckOptions as CjkCheckOptionsSpec,
  ScoreMode as ScoreModeSpec,
  PremiseSide as PremiseSideSpec,
  TextPrefixKind as TextPrefixKindSpec,
  ClassificationResult,
  EmbeddingResult,
  EntityResult,
  SummaryResult,
  SummarizerConfig,
  SummaryOptions,
  TokenIdBatch,
  ModelDType,
  NerAggregation as NerAggregationSpec,
  NerOptions,
  NerLabelScheme as spectypes_NerLabelScheme,
  PosScheme as spectypes_PosScheme,
  TextPrefixKind,
  TextTask as TextTaskSpec,
  CompletionCandidate,
  DecodeInput,
  HunspellDictionary,
  LanguageDetectionResponse,
  SentenceDetectOptions,
  SentenceLanguage,
  SentenceLanguageProvenance,
  SentenceLanguageResult,
  SentenceLanguageStatus,
  LanguageDetectorConfig,
  EncodedBatch,
  JiebaDictionary,
  ModelPath,
  OnnxText as OnnxTextSpec,
  PosToken,
  SpellCandidate,
  SpellCheckerConfig,
  TextComponent,
  TextCompleter as TextCompleterSpec,
  TextLanguageDetector as TextLanguageDetectorSpec,
  TextSpellChecker as TextSpellCheckerSpec,
  TextTokenizer as TextTokenizerSpec,
  Truncation,
  ExecutionEvidence,
} from "./specs/OnnxText.nitro";
import type { ComponentCapability, PunctuationResult, PunctuatorConfig } from "./specs/OnnxText.nitro";

import { TextError, toTextError } from "./internal/errors";
import { assertIdBatch } from "./internal/idBatch";
import { assertWellFormed, assertWellFormedList } from "./internal/unicode";

export type { TextComponent } from "./specs/OnnxText.nitro";
export type {
  AssetVerification,
  BuildAvailability,
  CapabilityComponent,
  CapabilityDimension,
  ComponentCapability,
  ComponentStatus,
  DimensionCapability,
  LanguageCapability,
  PendingDimension,
  UnitCapabilityState,
  VerificationFailure,
} from "./specs/OnnxText.nitro";
export type { JiebaDictionary, ModelPath, Truncation } from "./specs/OnnxText.nitro";
export type { EvidenceState, ExecutionEvidence } from "./specs/OnnxText.nitro";
export type { EncodedBatch, PosToken } from "./specs/OnnxText.nitro";
export type { CompletionCandidate, CompleterScorer, NgramJiebaConfig } from "./specs/OnnxText.nitro";
export type { LanguageDetectionResponse, LanguageDetectionResult, LanguageDetectorConfig } from "./specs/OnnxText.nitro";
export type {
  SentenceDetectOptions,
  SentenceLanguage,
  SentenceLanguageProvenance,
  SentenceLanguageResult,
  SentenceLanguageStatus,
} from "./specs/OnnxText.nitro";
export type { HunspellDictionary, SpellCandidate, SpellCheckerConfig } from "./specs/OnnxText.nitro";
export type { ClassificationLabel, ClassificationResult, EmbeddingResult } from "./specs/OnnxText.nitro";
export type { EntityResult, NerOptions, NerAggregation } from "./specs/OnnxText.nitro";
export type { SummaryResult, SummarySentence } from "./specs/OnnxText.nitro";
export type { SummarizerConfig, SummaryOptions } from "./specs/OnnxText.nitro";
export type { SentenceSegmenterConfig as SentenceSegmenterNativeConfig, SentenceSpan } from "./specs/OnnxText.nitro";
export type { ReadabilityUnit, KeywordSource } from "./specs/OnnxText.nitro";
export type { TokenIdBatch } from "./specs/OnnxText.nitro";
export type {
  PunctuationEdit,
  PunctuationResult,
  PunctuatorConfig,
  PunctuatorOutputs,
} from "./specs/OnnxText.nitro";
export type { ModelDType, ActivationKind, PoolingKind, TextPrefixKind, TextTask } from "./specs/OnnxText.nitro";
export { TextError } from "./internal/errors";
import { applyPunctuationEdits } from "./internal/punctuationEdits";
export { applyPunctuationEdits };
export type { TextErrorCode } from "./internal/errors";

// ------------------------------------------------------------------------------
// Public config: the same shape as the design, with the parts the native
// boundary cannot express restored (`padding.side`, and `addSpecialTokens`
// defaulting to true).
// ------------------------------------------------------------------------------

export interface PaddingConfig {
  /** P0 fixes right padding; `left` is not accepted and is a type error. */
  side: "right";
  /** Defaults to the tokenizer's own pad token. */
  tokenId?: number;
}

export interface TextTokenizerConfig {
  tokenizer: ModelPath;
  truncation?: Truncation;
  maxTokenLength?: number;
  padding: PaddingConfig;
  /**
   * Optional. Without it `segment()` segments with the packaged `dict-jieba`
   * unit; CONFIG_INVALID only when the build ships no bundle. An explicit value
   * always wins, so an app with its own dictionary is never second-guessed.
   */
  jieba?: JiebaDictionary;
  addSpecialTokens?: boolean;
  /** `auto` passes the tokenizer's own token type ids through (§3.1). */
  typeIds?: "none" | "zeros" | "auto";
  /** Pair only; defaults to `only_second`, which protects the query (§3.2). */
  pairTruncation?: "only_second" | "longest_first";
}

export interface EncodeOptions {
  includeTokens?: boolean;
}

export interface DecodeOptions {
  skipSpecialTokens?: boolean;
}

export interface SegmentOptions {
  hmm?: boolean;
}

export interface CompleterConfig {
  /** Dictionary lines are `word [freq [tag]]`; blank lines and `#` start-of-line comments are skipped. */
  dictionary: ModelPath;
  /** Default cap for `complete()` when it omits `limit`; defaults to 10. */
  maxCandidates?: number;
  /** How far the n-gram scorer may look back; ignored by `frequency`. */
  contextWindow?: number;
  /** Defaults to `frequency`, which reproduces the P0 behaviour exactly. */
  scorer?: CompleterScorer;
  /** Required by `scorer: 'ngram'`; rejected by `frequency`. */
  ngram?: NgramConfig;
  /** Only `ngram.tokenization: 'jieba-word'` needs this. */
  jieba?: NgramJiebaConfig;
}

export interface CompleteOptions {
  /** 0 returns [] without consulting the trie; defaults to `maxCandidates`. */
  limit?: number;
  /** Left context for the n-gram scorer; rejected under `scorer: 'frequency'`. */
  context?: string;
}

// ------------------------------------------------------------------------------
// Model tasks (design §6.2, §8.2, §8.3)
//
// The design's discriminated union is restored here: `task` decides which
// fields are required, so a caller cannot pass `pooling` to a classifier and
// cannot forget it for an embedding model.
// ------------------------------------------------------------------------------

export interface ModelInputsConfig {
  inputIds: string;
  attentionMask?: string;
  /** Only for graphs that declare a token_type_ids input. */
  typeIds?: string;
}

export interface ModelOutputsConfig {
  tokenEmbeddings?: string;
  /** A sentence vector the model already pooled itself. */
  pooledEmbedding?: string;
  logits?: string;
}

export interface ModelPrefixConfig {
  /** Applied when the call does not pick query/passage. Named `default`. */
  default?: string;
  query?: string;
  passage?: string;
}

export type DtypeOverride = Partial<Record<string, ModelDType>>;

/** A provider option forwarded verbatim to ONNX Runtime, e.g. QNN's "backend_path". */
export interface ProviderOptionConfig {
  key: string;
  value: string;
}

/**
 * Ordered EP preference, first entry wins. CPU is appended last when the list
 * does not name it, so an unavailable accelerator degrades instead of failing.
 */
export interface EpPreferenceConfig {
  name: string;
  /**
   * Whether the EP must successfully append to the session; otherwise load
   * fails with ProviderUnavailable. Note the text guard strips XNNPACK entries
   * before they reach core, so `required: true` on a stripped XNNPACK entry is
   * not honored — the session falls back to CPU by design.
   */
  required?: boolean;
  options?: ProviderOptionConfig[];
}

interface ModelConfigBase {
  tokenizer: TextTokenizerConfig;
  model: ModelPath;
  inputs: ModelInputsConfig;
  /** Required for `ner` / `pos`; optional for `classification`. */
  id2label?: string[];
  labelScheme?: "bio" | "bioes";
  tagset?: "ud" | "penn";
  /** Required when `dynamicSequence` is true (design §6.2.1). */
  maxSequenceLength?: number;
  maxBatchSize: number;
  /** Model-level cap; may be stricter than the tokenizer's own. */
  truncation?: Truncation;
  dynamicBatch: boolean;
  dynamicSequence: boolean;
  dtypeOverride?: DtypeOverride;

  /**
   * Ordered EP preferences. When supplied (non-empty) this list wins over the
   * `provider` shorthand; the shorthand applies only when this list is absent
   * or explicitly empty. CPU is appended last when the list does not name it.
   * XNNPACK entries are stripped by the text guard (see `required`).
   */
  executionProviders?: EpPreferenceConfig[];
  /** Shorthand for a single execution provider, e.g. "coreml" or "qnn". */
  provider?: string;
  /** Intra-op thread count; omitted or 0 leaves ORT's default. */
  intraOpThreads?: number;
  /** Inter-op thread count; same rules as `intraOpThreads`. */
  interOpThreads?: number;
  /** Profiling trace prefix; absent/empty keeps profiling off. */
  profilingFilePrefix?: string;
}

export interface EmbeddingModelConfig extends ModelConfigBase {
  task: "embedding";
  outputs: Pick<ModelOutputsConfig, "tokenEmbeddings" | "pooledEmbedding">;
  /** Required unless the model returns a pooled vector and `pooling` is 'none'. */
  pooling: "cls" | "mean" | "max" | "none";
  /** Defaults to true. */
  normalize?: boolean;
  prefix?: ModelPrefixConfig;
}

export interface ClassificationModelConfig extends ModelConfigBase {
  task: "classification";
  outputs: Pick<ModelOutputsConfig, "logits">;
  /** Defaults to 'softmax'; 'none' returns raw logits. */
  activation?: "none" | "softmax" | "sigmoid";
}

export interface NerModelConfig extends ModelConfigBase {
  task: "ner";
  outputs: Pick<ModelOutputsConfig, "logits">;
  /** Required for `ner`: without a table the BIO decode has nothing to say. */
  id2label: string[];
  /** Defaults to 'bio'; 'bioes' also accepts B/I/E/S. */
  labelScheme?: "bio" | "bioes";
  /** Defaults to 'softmax'. */
  activation?: "none" | "softmax" | "sigmoid";
}

export interface PosModelConfig extends ModelConfigBase {
  task: "pos";
  outputs: Pick<ModelOutputsConfig, "logits">;
  /** Required: one tag per class, in the model's class order. */
  id2label: string[];
  /** Defaults to 'ud'. */
  tagset?: "ud" | "penn";
  /** Defaults to 'softmax'. */
  activation?: "none" | "softmax" | "sigmoid";
}

/** Score transform for `task: "rerank"`; `logit` is the only raw scale (§3.4). */
export type ScoreMode = "logit" | "sigmoid" | "softmax1";

export interface RerankModelConfig extends ModelConfigBase {
  task: "rerank";
  outputs: Pick<ModelOutputsConfig, "logits">;
  /** Required: `C == 1` takes logit/sigmoid, `C == 2` takes softmax1. */
  scoreMode: ScoreMode;
}

/** `task: "nli"` (§8.3): three named columns, no pooling, no score mode. */
export interface NliModelConfig extends ModelConfigBase {
  task: "nli";
  outputs: Pick<ModelOutputsConfig, "logits">;
  /** Required: exactly one entry each for entailment / neutral / contradiction. */
  id2label: string[];
  /** Which side of the pair the reference goes on; defaults to 'first'. */
  premiseSide?: "first" | "second";
}

export type TextModelConfig =
  | EmbeddingModelConfig
  | ClassificationModelConfig
  | NerModelConfig
  | PosModelConfig
  | RerankModelConfig
  | NliModelConfig;

export interface EmbeddingOptions {
  kind?: TextPrefixKind;
}

export interface SimilarityConfig {
  kindA?: TextPrefixKind;
  kindB?: TextPrefixKind;
}

export interface ClassifyOptions {
  topK?: number;
  /** Every label instead of the top K. */
  all?: boolean;
}

// ------------------------------------------------------------------------------
// Objects
// ------------------------------------------------------------------------------

export interface TextTokenizer {
  load(config: TextTokenizerConfig): Promise<void>;
  isLoaded(): boolean;
  encode(texts: string[], options?: EncodeOptions): Promise<EncodedBatch>;
  decode(batch: DecodeInput, options?: DecodeOptions): Promise<string[]>;
  segment(texts: string[], options?: SegmentOptions): Promise<PosToken[][]>;
  unload(): Promise<void>;
}

export interface DetectOptions {
  topK?: number;
}

export interface CheckOptions {
  maxCandidates?: number;
}

export interface TextLanguageDetector {
  load(config: LanguageDetectorConfig): Promise<void>;
  isLoaded(): boolean;
  /** Document-level: one language ranking for the whole text. */
  detect(text: string, options?: DetectOptions): Promise<LanguageDetectionResponse>;
  /**
   * Sentence-level: one row per caller-supplied span. Segmentation belongs to
   * `TextSentenceSegmenter`; this keeps the detector free of the tokenizer layer
   * (P2-gaps §7.1), at the cost of one extra call at the use site.
   */
  detectSentences(
    text: string,
    segments: SentenceSpanSpec[],
    options?: SentenceDetectOptions
  ): Promise<SentenceLanguageResult>;
  unload(): Promise<void>;
}

export interface TextSpellChecker {
  load(config: SpellCheckerConfig): Promise<void>;
  isLoaded(): boolean;
  check(text: string, options?: CheckOptions): Promise<SpellCandidate[]>;
  unload(): Promise<void>;
}

export interface TextCompleter {
  load(config: CompleterConfig): Promise<void>;
  isLoaded(): boolean;
  complete(prefix: string, options?: CompleteOptions): Promise<CompletionCandidate[]>;
  unload(): Promise<void>;
}

export interface TextEncoder {
  load(config: EmbeddingModelConfig): Promise<void>;
  isLoaded(): boolean;
  encode(texts: string[], options?: EmbeddingOptions): Promise<EmbeddingResult>;
  /** Ids entry point for builds without the tokenizer component. */
  encodeIds(batch: TokenIdBatch, options?: EmbeddingOptions): Promise<EmbeddingResult>;
  similarity(a: string, b: string, options?: SimilarityConfig): Promise<number>;
  executionEvidence(): ExecutionEvidence[];
  unload(): Promise<void>;
}

export interface TextClassifier {
  load(config: ClassificationModelConfig): Promise<void>;
  isLoaded(): boolean;
  classify(texts: string[], options?: ClassifyOptions): Promise<ClassificationResult[]>;
  /** Ids entry point for builds without the tokenizer component. */
  classifyIds(batch: TokenIdBatch, options?: ClassifyOptions): Promise<ClassificationResult[]>;
  executionEvidence(): ExecutionEvidence[];
  unload(): Promise<void>;
}

export interface TextNer {
  load(config: NerModelConfig): Promise<void>;
  isLoaded(): boolean;
  extractEntities(texts: string[], options?: NerOptions): Promise<EntityResult[][]>;
  extractEntitiesIds(batch: TokenIdBatch, options?: NerOptions): Promise<EntityResult[][]>;
  executionEvidence(): ExecutionEvidence[];
  unload(): Promise<void>;
}

export interface TextPos {
  load(config: PosModelConfig): Promise<void>;
  isLoaded(): boolean;
  tag(texts: string[]): Promise<PosToken[][]>;
  tagIds(batch: TokenIdBatch): Promise<PosToken[][]>;
  executionEvidence(): ExecutionEvidence[];
  unload(): Promise<void>;
}

export interface TextSummarizer {
  load(config: SummarizerConfig): Promise<void>;
  isLoaded(): boolean;
  summarize(text: string, options?: SummaryOptions): Promise<SummaryResult>;
  unload(): Promise<void>;
}

/** `builtin` (default), `off`, or a table path that fully replaces the builtin table. */
export type AbbreviationsSource = "builtin" | "off" | ModelPath;

export interface SentenceSegmenterConfig {
  /** Primary BCP-47 tag; the table lookup ignores region and script. */
  language: string;
  /** Defaults to `builtin`. */
  abbreviations?: AbbreviationsSource;
}

export interface TextSentenceSegmenter {
  load(config: SentenceSegmenterConfig): Promise<void>;
  isLoaded(): boolean;
  /** UTF-16 half-open spans per input; `text.slice(start, end)` is the sentence. */
  segment(texts: string[]): Promise<SentenceSpanSpec[][]>;
  availableBuiltinLanguages(): string[];
  unload(): Promise<void>;
}

export interface ReadabilityMetric {
  /** `null` means not applicable for this language / mode; 0 is a real value. */
  value: number | null;
  unit: import("./specs/OnnxText.nitro").ReadabilityUnit;
}

export interface ReadabilityReport {
  metrics: Record<string, ReadabilityMetric>;
}

export interface ReadabilityConfig {
  language: "en" | "zh" | "auto";
  /** Defaults to `none`; `en` only allows `none`. */
  wordSegmentation?: "none" | "jieba";
  /**
   * Optional; defaults to the packaged `dict-jieba` unit. Required only when
   * `wordSegmentation` is `"jieba"` and the build carries no bundle.
   */
  jieba?: JiebaDictionary;
  /** Optional syllable dictionary; absent uses the builtin rule counter. */
  syllableDictionary?: ModelPath;
  /** Required for `language: "auto"`; the FASTTEXT lid model. */
  lid?: ModelPath;
}

export interface TextReadabilityAnalyzer {
  load(config: ReadabilityConfig): Promise<void>;
  isLoaded(): boolean;
  analyze(text: string): Promise<ReadabilityReport>;
  unload(): Promise<void>;
}

export interface Keyword {
  keyword: string;
  /** Normalised inside this call; not a probability. */
  score: number;
  start: number;
  end: number;
  frequency: number;
  source: "textrank" | "tf-idf";
}

export interface KeywordConfig {
  language?: string;
  /** Defaults to 10; 0 returns [] before any graph work. */
  topK?: number;
  /** Replaces the builtin stopword table. */
  stopwords?: ModelPath;
}

export interface TextKeywordExtractor {
  load(config: KeywordConfig): Promise<void>;
  isLoaded(): boolean;
  extract(text: string): Promise<Keyword[]>;
  extractMany(documents: string[]): Promise<Keyword[][]>;
  unload(): Promise<void>;
}

export interface DependencyParserConfig {
  /** v1 accepts only `en`. */
  language?: string;
  model: ModelPath;
  /** Word-level tokenizer the model was exported with. */
  tokenizer: ModelPath;
  /** `vocabs.json` with `rel_vocab` and `pos_vocab`. */
  labels: ModelPath;
  /** Word cap per sentence; default 512. */
  maxTokens?: number;
  /** Sentences per run; default 8. */
  maxBatchSize?: number;
  /** Ordered EP preferences; the list wins over the `provider` shorthand, which applies only when the list is absent or empty. */
  executionProviders?: EpPreferenceConfig[];
  /** Shorthand for a single execution provider, e.g. "coreml" or "qnn". */
  provider?: string;
  /** Intra-op thread count; omitted or 0 leaves ORT's default. */
  intraOpThreads?: number;
  /** Inter-op thread count; same rules as `intraOpThreads`. */
  interOpThreads?: number;
}

export interface DependencyToken {
  /** 1-based inside the sentence. */
  index: number;
  text: string;
  /** UTF-16 span in the original input; slicing yields `text`. */
  start: number;
  end: number;
  /** 0 = ROOT, otherwise 1-based inside the same sentence. */
  head: number;
  deprel: string;
  /** `null` when the model has no UPOS head. */
  upos: string | null;
}

export interface DependencyTree {
  start: number;
  end: number;
  tokens: DependencyToken[];
}

export interface TextDependencyParser {
  load(config: DependencyParserConfig): Promise<void>;
  isLoaded(): boolean;
  /** Outer index = input, inner index = sentence. */
  parse(texts: string[]): Promise<DependencyTree[][]>;
  executionEvidence(): ExecutionEvidence[];
  unload(): Promise<void>;
}

export interface GrammarSuggestion {
  /** Fixed `rule` in v1: the model never produces spans. */
  source: string;
  ruleId: string;
  /** UTF-16 absolute offset in the original input, end-exclusive. */
  start: number;
  end: number;
  message: string;
}

export interface GrammarSentenceCheck {
  start: number;
  end: number;
  /** Argmax label resolved through `id2label`. */
  label: string;
  score: number;
  isProbability: boolean;
  suggestions: GrammarSuggestion[];
}

export interface GrammarReport {
  sentences: GrammarSentenceCheck[];
}

export interface TextGrammarChecker {
  /** `task: 'classification'`, `outputs.logits` and `id2label` are mandatory. */
  load(config: TextModelConfig): Promise<void>;
  isLoaded(): boolean;
  check(text: string): Promise<GrammarReport>;
  executionEvidence(): ExecutionEvidence[];
  unload(): Promise<void>;
}

export interface OnnxText {
  availableComponents(): TextComponent[];
  capabilities(): ComponentCapability[];
  createTokenizer(): TextTokenizer;
  createEncoder(): TextEncoder;
  createClassifier(): TextClassifier;
  createNer(): TextNer;
  createPos(): TextPos;
  createSummarizer(): TextSummarizer;
  createCompleter(): TextCompleter;
  createLanguageDetector(): TextLanguageDetector;
  createSpellChecker(): TextSpellChecker;
  createSentenceSegmenter(): TextSentenceSegmenter;
  createReadabilityAnalyzer(): TextReadabilityAnalyzer;
  createKeywordExtractor(): TextKeywordExtractor;
  createPunctuator(): TextPunctuator;
  createReranker(): TextReranker;
  createSemanticMatcher(): TextSemanticMatcher;
  createDependencyParser(): TextDependencyParser;
  createLemmatizer(): TextLemmatizer;
  createInflector(): TextInflector;
  createRewriter(): TextRewriter;
  createCjkSpellChecker(): TextCjkSpellChecker;
  createGrammarChecker(): TextGrammarChecker;
}

export interface RankedDocument {
  /** Original `documents` index; stable across internal chunking. */
  index: number;
  score: number;
  /** `scoreMode !== "logit"`; a probability form, not a cross-model unit. */
  isProbability: boolean;
}

export interface RerankOptions {
  /** Absent returns every document; 0 returns [] before any inference. */
  topK?: number;
}

export type MatchLabel = "equivalent" | "partial" | "contradiction" | "unrelated";
export type MatchThresholdSource = "call" | "catalog" | "builtin";
export type PairTruncationPolicy = "truncate-answer" | "truncate-longest" | "error";

export interface MatchThresholds {
  contradiction: number;
  equivalent: number;
  partial: number;
}

export interface EffectiveMatchThresholds extends MatchThresholds {
  source: MatchThresholdSource;
}

export interface MatchTruncation {
  answer: boolean;
  reference: boolean;
}

export interface ReferenceJudgement {
  index: number;
  entailment: number;
  contradiction: number;
  /** Same value as `entailment`; named to line up with the top-level score. */
  score: number;
  truncation: MatchTruncation;
}

export interface MatchProvenance {
  /** Empty until a model catalog ships with this package. */
  catalogId: string;
  catalogEntryDigest: string;
  catalogEntryDigestVersion: number;
  nliArtifactDigest: string;
  tokenizerDigest: string;
}

export interface SemanticMatchResult {
  label: MatchLabel;
  score: number;
  algorithm: string;
  thresholds: EffectiveMatchThresholds;
  truncation: MatchTruncation;
  truncationPolicy: PairTruncationPolicy;
  /** Undefined when nothing was judged (blank answer); never a stand-in index. */
  bestReferenceIndex?: number;
  perReference: ReferenceJudgement[];
  provenance: MatchProvenance;
}

export interface SemanticMatcherConfig {
  references: string[];
  nli: NliModelConfig;
  thresholds?: MatchThresholds;
  truncationPolicy?: PairTruncationPolicy;
}

export interface TextSemanticMatcher {
  load(config: SemanticMatcherConfig): Promise<void>;
  isLoaded(): boolean;
  setReferences(references: string[]): Promise<void>;
  match(answer: string): Promise<SemanticMatchResult>;
  executionEvidence(): ExecutionEvidence[];
  unload(): Promise<void>;
}

export interface TextReranker {
  load(config: RerankModelConfig): Promise<void>;
  isLoaded(): boolean;
  rerank(query: string, documents: string[], options?: RerankOptions): Promise<RankedDocument[]>;
  executionEvidence(): ExecutionEvidence[];
  unload(): Promise<void>;
}

export interface TextPunctuator {
  load(config: PunctuatorConfig): Promise<void>;
  isLoaded(): boolean;
  restore(text: string): Promise<PunctuationResult>;
  executionEvidence(): ExecutionEvidence[];
  unload(): Promise<void>;
}

export type LemmaSource = "dict" | "rule" | "identity";

export interface LemmaToken {
  /** Word-splitter token; punctuation and whitespace never produce one. */
  text: string;
  lemma: string;
  /** UTF-16 half-open span; `text.slice(start, end)` equals `text`. */
  start: number;
  end: number;
  source: LemmaSource;
}

export interface LemmatizerConfig {
  /** v1 only supports `"en"`; anything else is LANGUAGE_UNAVAILABLE at load. */
  language: string;
  /** UTF-8 `word<TAB>lemma` list; irregular forms are ordinary entries. */
  dictionary: ModelPath;
}

/**
 * Identity of the loaded dictionary and of the normalization that produced its
 * keys. Lemmas from two devices are comparable only when `indexRevision`
 * matches; see `TextLemmatizer.indexInfo()`.
 */
export interface LexiconIndexInfo {
  /** Always `"nfc-then-lower"` today; a different order means a different index. */
  normalizationOrder: string;
  unicodeVersion: string;
  /** SHA-256 over the simple lowercase mapping table; 64 hex characters. */
  lowercaseMappingDigest: string;
  /**
   * SHA-256 of the dictionary bytes; 64 hex characters. `TextInflector` folds the
   * shipped headword list in here too - it decides tie-breaks, so two builds whose
   * analyses differ must not share an identity.
   */
  dictionaryDigest: string;
  /** First 16 hex characters over the four fields above. */
  indexRevision: string;
  /**
   * Whether a word list is part of this identity. The inflector reports `false`
   * when its bundle carries the paradigm table alone - the tie-break then ran
   * without a headword list, which is a statement about the data, not a warning.
   * The lemmatizer reports `true`: its dictionary is the list.
   */
  headwordList: boolean;
}

export interface TextLemmatizer {
  load(config: LemmatizerConfig): Promise<void>;
  isLoaded(): boolean;
  /**
   * Index identity, or `null` when no dictionary has been loaded successfully.
   * `null` is not "empty dictionary": an empty file loads and then has a real
   * digest, which is a different statement from "nothing was loaded".
   */
  indexInfo(): LexiconIndexInfo | null;
  lemmatize(text: string): Promise<LemmaToken[]>;
  unload(): Promise<void>;
}

/** Which path produced a reading: provenance, not a confidence ranking. */
export type { MorphSource, UdUpos } from "./specs/OnnxText.nitro";

/** Feature names this package speaks; anything else is a caller mistake. */
const UD_FEATURE_NAMES = [
  "Animacy",
  "Aspect",
  "Case",
  "Definite",
  "Degree",
  "Gender",
  "Mood",
  "Number",
  "NumType",
  "Person",
  "Polarity",
  "Poss",
  "PronType",
  "Reflex",
  "Tense",
  "Variant",
  "VerbForm",
  "Voice",
] as const;

/**
 * The UdFeature subset this package speaks: the common features, not the full UD
 * FEATS inventory. A key that is absent means "does not apply"; a key present with
 * `""` means "applies with no value" - the two are different statements, which is
 * why this is a struct rather than a `Record` with optional lookups.
 */
export interface UdFeatures {
  Animacy?: string;
  Aspect?: string;
  Case?: string;
  Definite?: string;
  Degree?: string;
  Gender?: string;
  Mood?: string;
  Number?: string;
  NumType?: string;
  Person?: string;
  Polarity?: string;
  Poss?: string;
  PronType?: string;
  Reflex?: string;
  Tense?: string;
  Variant?: string;
  VerbForm?: string;
  Voice?: string;
}

export interface MorphAnalysis {
  lemma: string;
  upos: import("./specs/OnnxText.nitro").UdUpos;
  /** Only what this reading fixes; `{}` for an uninflected base form. */
  features: UdFeatures;
  source: import("./specs/OnnxText.nitro").MorphSource;
}

export interface MorphToken {
  /** Word-splitter token; punctuation and whitespace never produce one. */
  text: string;
  /** UTF-16 half-open span; `text.slice(start, end)` equals `text`. */
  start: number;
  end: number;
  /**
   * Zero or more readings. Empty is "not recognised", not "no inflection": a
   * synthetic `upos: "X"` would turn "I do not know" into an assertion.
   */
  analyses: MorphAnalysis[];
}

export interface ParadigmForm {
  form: string;
  /** The slot this form fills; `{}` for the citation form of an adjective. */
  features: UdFeatures;
  source: import("./specs/OnnxText.nitro").MorphSource;
}

export interface ParadigmEntry {
  pos: import("./specs/OnnxText.nitro").UdUpos;
  /**
   * `dict` the table records this lemma under this POS; `rule` the rules can fill
   * every slot but nothing says the string is a word of that class.
   */
  basis: import("./specs/OnnxText.nitro").MorphSource;
  /** Citation form first, then the POS's slots in a fixed order. */
  forms: ParadigmForm[];
}

export interface InflectorConfig {
  /**
   * v1 ships a paradigm table for `"en"` only. Any other value fails with
   * LANGUAGE_UNAVAILABLE: the string is well-formed, the package declares no
   * data for that language.
   */
  language?: string;
  /** Defaults to the packaged `dict/en/paradigm.bin`. */
  paradigm?: ModelPath;
}

export interface Seq2SeqSpecialTokens {
  /** First decoder input. A wrong id still generates text - it is just the wrong sentence. */
  decoderStart: number;
  eos: number;
  pad: number;
}

export interface RewriteConfig {
  /** Encoder graph. */
  encoder: ModelPath;
  /** Decoder graph without past (`decoder_input_ids`, `encoder_hidden_states`). */
  decoder: ModelPath;
  /** The artifact's own tokenizer.json. */
  tokenizer: ModelPath;
  /** From the model catalog; none of the three has a default. */
  specialTokens: Seq2SeqSpecialTokens;
  /** Declared vocabulary. A graph that returns another width is refused. */
  vocabSize: number;
  /** Encoder cap in tokens; longer input is INPUT_TOO_LONG, never truncated. */
  maxLength: number;
  /** Greedy budget; reaching it returns the input with `truncated: true`. */
  maxNewTokens: number;
  /** Task prefix such as `"grammar: "`, from the catalog. */
  promptPrefix?: string;
  /** Peak activation bytes; omitted or 0 leaves it uncapped. */
  memoryBudgetBytes?: number;
  /** Ordered EP preferences applied to both encoder and decoder; the list wins
   * over the `provider` shorthand, which applies only when the list is absent or empty. */
  executionProviders?: EpPreferenceConfig[];
  /** Shorthand for a single execution provider, e.g. "coreml" or "qnn". */
  provider?: string;
  /** Intra-op thread count; omitted or 0 leaves ORT's default. */
  intraOpThreads?: number;
  /** Inter-op thread count; same rules as `intraOpThreads`. */
  interOpThreads?: number;
  /**
   * Optional ONNX Runtime profiling trace prefix. Absent or keeps profiling off;
   * when set, node-level execution evidence can be read back.
   */
  profilingFilePrefix?: string;
}

/**
 * What the output guard did to a decode that finished.
 *
 * `trailing-ellipsis` means the artifact ended the sentence with a `...` the
 * source did not have and the package removed it — measured on the
 * `t5-efficient` builds in `benchmarks/seq2seq-gec`. A source that already ends
 * in an ellipsis is left alone, and there is no `over-corrected` member: no
 * lexical rule separates a wrong change from a right one.
 */
export type RewriteGuard = RewriteGuardSpec;

export interface RewriteResult {
  /** Rewritten sentence, or the input when `truncated` / `decodeFailed`. */
  text: string;
  truncated: boolean;
  decodeFailed: boolean;
  /** `none` on both fallbacks: there the text is the input, nothing guarded. */
  guard: RewriteGuard;
}

export interface TextRewriter {
  load(config: RewriteConfig): Promise<void>;
  isLoaded(): boolean;
  /**
   * One sentence per call. There is no prompt, sampling, temperature or top-k:
   * this is a fixed task, not a text generator.
   *
   * Cancellation and the memory cap throw REQUEST_CANCELLED and
   * MEMORY_LIMIT_EXCEEDED; neither returns a partial sentence, because a caller
   * cannot distinguish "nothing needed changing" from "we stopped early".
   */
  rewrite(text: string): Promise<RewriteResult>;
  /** Cancels the rewrite in flight; only one runs at a time. */
  cancel(): void;
  executionEvidence(): ExecutionEvidence[];
  unload(): Promise<void>;
}

export interface TextInflector {
  load(config: InflectorConfig): Promise<void>;
  isLoaded(): boolean;
  /** Index identity, or `null` until a paradigm table loads successfully. */
  indexInfo(): LexiconIndexInfo | null;
  analyze(text: string): Promise<MorphToken[]>;
  /**
   * Forms for one lemma. The feature combination names the slot; combinations
   * that name no English slot throw FEATURE_UNAVAILABLE rather than guessing.
   *
   * Adjective comparison is the one slot pair this build refuses for lack of data:
   * `Degree: "Cmp"` / `"Sup"` on a lemma the shipped table does not compare throws
   * FEATURE_UNAVAILABLE. Whether "beautiful" takes -er turns on syllable count and
   * stress, which the spelling does not carry, and `paradigm()` omits the same ADJ
   * entry. Irregulars the table stores ("good" -> "better") still answer.
   *
   * Existence is still not checked - LEMMA_NOT_FOUND is never raised. The shipped
   * headword list settles ambiguous analyses, but it is not a lemma validator, and
   * an unknown ASCII word is inflected by the regular rules. Input that is not a
   * word at all is CONFIG_INVALID.
   */
  generate(lemma: string, features: UdFeatures): Promise<string[]>;
  /**
   * Whole inflection table for one lemma, one entry per POS.
   *
   * Queried by lemma: `paradigm("better")` is empty, because the table records
   * "better" as the comparative of `good` and never as a lemma of its own. Input
   * that is not a word is CONFIG_INVALID, the same check as `generate()`.
   *
   * Merged per slot, so each entry agrees with `generate(lemma, ...)` for the same
   * slot - including the refusals: a lemma without a stored ADJ entry has no ADJ
   * entry here and FEATURE_UNAVAILABLE there.
   * slot; `basis` says whether the lemma is backed by the table under that POS,
   * which is a different question from what each form's `source` says.
   */
  paradigm(lemma: string): Promise<ParadigmEntry[]>;
  unload(): Promise<void>;
}

/** Canonical UD value: first letter upper, rest lower, multi-values sorted. */
function canonicalFeatureValue(value: string): string {
  return value
    .split(",")
    .map((part) => {
      const trimmed = part.trim();
      if (trimmed === "") return "";
      const lower = trimmed.toLowerCase();
      return lower.charAt(0).toUpperCase() + lower.slice(1);
    })
    .filter((part, index, all) => all.indexOf(part) === index)
    .sort()
    .join(",");
}

/**
 * Validates and normalises the feature object. Unknown keys are rejected instead
 * of dropped: silently ignoring `{Tense: "Past", tense: "Pres"}` would answer a
 * question nobody asked.
 */
function toSpecFeatures(features: UdFeatures): UdFeaturesSpec {
  if (features == null || typeof features !== "object" || Array.isArray(features)) {
    throw new TextError("CONFIG_INVALID", "features must be an object");
  }
  const out: Record<string, string> = {};
  for (const [name, value] of Object.entries(features)) {
    if (!(UD_FEATURE_NAMES as readonly string[]).includes(name)) {
      throw new TextError("CONFIG_INVALID", `unknown UD feature: ${name}`);
    }
    if (typeof value !== "string") {
      throw new TextError("CONFIG_INVALID", `${name} must be a string`);
    }
    out[name] = canonicalFeatureValue(value);
  }
  return out as UdFeaturesSpec;
}

export type CjkErrorType = "homophone" | "shape" | "word";
export type CjkSpellRanking = "lexicon" | "lexicon+ngram";
export type NgramTokenization = "word:en" | "word:zh" | "char" | "jieba-word";

/** Shared with the completer; `*.ngm` carries its own tokenization metadata. */
export interface NgramConfig {
  model: ModelPath;
  tokenization: NgramTokenization;
}

export interface CjkSpellCandidate {
  text: string;
  /** Ranking score only; not a probability, not comparable across calls. */
  score: number;
}

export interface CjkSuggestion {
  /** UTF-16 half-open span of the replaced text. */
  start: number;
  end: number;
  original: string;
  /** Truncated to the effective `maxCandidates`; score desc then UTF-8 bytes. */
  candidates: CjkSpellCandidate[];
  /** Highest-priority source among the surviving candidates. */
  errorType: CjkErrorType;
  /** Best candidate score in this span. */
  score: number;
}

// Mirrors the spec's CjkSpellConfig. The duplication is deliberate - the public
// surface does not import from src/specs - which means an edit here has to be
// made in both places; see CjkSpellConfig in src/specs/OnnxText.nitro.ts.
export interface CjkSpellConfig {
  /** v1 only supports `"zh-Hans"`; defaulted and validated at load. */
  language?: string;
  /**
   * `word<ws>freq[<ws>tag]` UTF-8 list; the optional tag column is ignored.
   * Omitted means the packaged jieba dictionary (word list + frequencies).
   */
  lexicon?: ModelPath;
  /** `type<TAB>from<TAB>to<TAB>weight`; type = homophone / shape / word.
   * Omitted means the packaged zh-Hans confusion set. */
  confusion?: ModelPath;
  /** `char<TAB>syllable` table; supplies homophone candidates on its own.
   * Omitted means the packaged pinyin table. */
  pinyin?: ModelPath;
  /** Homophone candidates for a single character the lexicon does not know.
   * Defaults to `false`: measured at 41.9 flagged characters per 1000 on
   * name-heavy text, 0 on prose. Enable for "is this glyph right" workflows. */
  unknownCharacterCandidates?: boolean;
  /** `lexicon+ngram` needs the NGRAM component, which this build lacks. */
  ranking: CjkSpellRanking;
  ngram?: NgramConfig;
  /** Defaults to 5; 0 returns [] after text validation. */
  maxCandidates?: number;
}

export interface CjkCheckOptions {
  /** Overrides the config value; never the smaller of the two. */
  maxCandidates?: number;
}

export interface TextCjkSpellChecker {
  load(config: CjkSpellConfig): Promise<void>;
  isLoaded(): boolean;
  check(text: string, options?: CjkCheckOptions): Promise<CjkSuggestion[]>;
  unload(): Promise<void>;
}

// ------------------------------------------------------------------------------
// Wrapper around the native tokenizer
// ------------------------------------------------------------------------------

const MODEL_PATH_BASES = ["resource", "bundle", "asset", "absolute"] as const;

function assertModelPath(path: ModelPath, name: string): void {
  if (path == null || typeof path.path !== "string" || path.path.length === 0) {
    throw new TextError("CONFIG_INVALID", `${name}.path is required`);
  }
  if (!MODEL_PATH_BASES.includes(path.base)) {
    throw new TextError("CONFIG_INVALID", `${name}.base is not a known source: ${String(path.base)}`);
  }
}

/**
 * The state is decided before the arguments, at both layers.
 *
 * Every native `load()` takes its `LoadClaim` before it reads the config
 * (`cpp/LoadState.hpp`, `scripts/check-load-order.mjs`), and this facade has to
 * agree: without the check below, `load({ language: "zh-Hant" })` on a loaded
 * checker would come back as CONFIG_INVALID from the validator here and never
 * reach the object that would have said ALREADY_LOADED. `isLoaded()` is
 * synchronous and reads the same state; `Loading` and `Unloading` are not
 * exposed, so those two answers still come from the native call, which is where
 * the claim lives. The summarizer is the one object without the check: its
 * `load()` re-commits config and is idempotent.
 *
 * What this cannot see: a load() that is already in flight or an unload that is
 * already running. An invalid config handed to an object in one of those windows
 * is still reported as CONFIG_INVALID here instead of LOAD_IN_PROGRESS - the
 * window is one synchronous call wide and closing it would mean exposing the
 * state machine through the spec.
 */
function assertNotLoaded(native: { isLoaded(): boolean }): void {
  if (native.isLoaded()) {
    throw new TextError("ALREADY_LOADED", "already loaded");
  }
}

class TokenizerHandle implements TextTokenizer {
  readonly #native: TextTokenizerSpec;

  constructor(native: TextTokenizerSpec) {
    this.#native = native;
  }

  async load(config: TextTokenizerConfig): Promise<void> {
    assertNotLoaded(this.#native);
    this.#validateConfig(config);
    // `side` never crosses the boundary: P0 has exactly one legal value, so
    // checking it here is the whole contract and C++ only needs the pad id.
    const { tokenizer, truncation, maxTokenLength, padding, typeIds, jieba, pairTruncation } = config;
    const addSpecialTokens = config.addSpecialTokens ?? true;
    try {
      await this.#native.load({
        tokenizer,
        truncation,
        maxTokenLength,
        padding: { tokenId: padding?.tokenId },
        jieba,
        addSpecialTokens,
        typeIds,
        pairTruncation,
      });
    } catch (error) {
      throw toTextError(error);
    }
  }

  isLoaded(): boolean {
    return this.#native.isLoaded();
  }

  async encode(texts: string[], options?: EncodeOptions): Promise<EncodedBatch> {
    assertWellFormedList(texts, "texts");
    try {
      return await this.#native.encode(texts, this.#normalizeEncode(options));
    } catch (error) {
      throw toTextError(error);
    }
  }

  async decode(batch: DecodeInput, options?: DecodeOptions): Promise<string[]> {
    try {
      return await this.#native.decode(batch, {
        skipSpecialTokens: options?.skipSpecialTokens ?? true,
      });
    } catch (error) {
      throw toTextError(error);
    }
  }

  async segment(texts: string[], options?: SegmentOptions): Promise<PosToken[][]> {
    assertWellFormedList(texts, "texts");
    try {
      return await this.#native.segment(texts, { hmm: options?.hmm ?? true });
    } catch (error) {
      throw toTextError(error);
    }
  }

  async unload(): Promise<void> {
    try {
      await this.#native.unload();
    } catch (error) {
      throw toTextError(error);
    }
  }

  #normalizeEncode(options?: EncodeOptions): EncodeOptions {
    return { includeTokens: options?.includeTokens ?? false };
  }

  #validateConfig(config: TextTokenizerConfig): void {
    if (config == null || typeof config !== "object") {
      throw new TextError("CONFIG_INVALID", "config is required");
    }
    const path = config.tokenizer;
    if (path == null || typeof path.path !== "string" || path.path.length === 0) {
      throw new TextError("CONFIG_INVALID", "tokenizer.path is required");
    }

    const padding = config.padding;
    if (padding != null && padding.side !== "right") {
      // Unreachable through the type system; kept because JSON configs and
      // `as any` both bypass it, and the value would otherwise silently mean
      // something C++ cannot honour.
      throw new TextError("CONFIG_INVALID", "padding.side must be 'right'");
    }
    if (padding?.tokenId != null) {
      if (!Number.isInteger(padding.tokenId) || padding.tokenId < 0) {
        throw new TextError("CONFIG_INVALID", "padding.tokenId must be a non-negative integer");
      }
    }
    if (config.maxTokenLength != null) {
      if (!Number.isInteger(config.maxTokenLength) || config.maxTokenLength <= 0) {
        throw new TextError("CONFIG_INVALID", "maxTokenLength must be a positive integer");
      }
    }
    if (config.truncation != null && config.truncation !== "none" && config.truncation !== "longest") {
      throw new TextError("CONFIG_INVALID", `unknown truncation: ${String(config.truncation)}`);
    }
    if (config.typeIds != null && config.typeIds !== "none" && config.typeIds !== "zeros" && config.typeIds !== "auto") {
      throw new TextError("CONFIG_INVALID", `unknown typeIds mode: ${String(config.typeIds)}`);
    }
    if (config.jieba != null) {
      // cppjieba opens dictionaries through ifstream, so a base that cannot
      // produce a path is a config error, not a missing file (errata 32).
      for (const key of ["dict", "hmm", "userDict"] as const) {
        const entry = config.jieba[key];
        if (entry == null) {
          if (key === "userDict") continue;
          throw new TextError("CONFIG_INVALID", `jieba.${key} is required`);
        }
        assertModelPath(entry, `jieba.${key}`);
      }
    }
  }
}


// ------------------------------------------------------------------------------
// Wrapper around the native completer
// ------------------------------------------------------------------------------

class CompleterHandle implements TextCompleter {
  readonly #native: TextCompleterSpec;

  constructor(native: TextCompleterSpec) {
    this.#native = native;
  }

  async load(config: CompleterConfig): Promise<void> {
    assertNotLoaded(this.#native);
    this.#validateConfig(config);
    try {
      await this.#native.load({
        dictionary: config.dictionary,
        maxCandidates: config.maxCandidates,
        contextWindow: config.contextWindow,
        scorer: config.scorer,
        ngram: config.ngram,
        jieba: config.jieba,
      } as CompleterConfigSpec);
    } catch (error) {
      throw toTextError(error);
    }
  }

  isLoaded(): boolean {
    return this.#native.isLoaded();
  }

  async complete(prefix: string, options?: CompleteOptions): Promise<CompletionCandidate[]> {
    // An empty prefix is legal (design §8.8), so only well-formedness is checked.
    assertWellFormed(prefix, "prefix");
    if (options?.limit != null && (!Number.isSafeInteger(options.limit) || options.limit < 0)) {
      throw new TextError("CONFIG_INVALID", "limit must be a non-negative integer");
    }
    if (options?.context != null) assertWellFormed(options.context, "context");
    try {
      return await this.#native.complete(prefix, options == null ? undefined : {
        limit: options.limit,
        context: options.context,
      });
    } catch (error) {
      throw toTextError(error);
    }
  }

  async unload(): Promise<void> {
    try {
      await this.#native.unload();
    } catch (error) {
      throw toTextError(error);
    }
  }

  #validateConfig(config: CompleterConfig): void {
    if (config == null || typeof config !== "object") {
      throw new TextError("CONFIG_INVALID", "config is required");
    }
    assertModelPath(config.dictionary, "dictionary");
    if (config.maxCandidates != null && (!Number.isInteger(config.maxCandidates) || config.maxCandidates <= 0)) {
      throw new TextError("CONFIG_INVALID", "maxCandidates must be a positive integer");
    }
    if (config.contextWindow != null && (!Number.isSafeInteger(config.contextWindow) || config.contextWindow < 0)) {
      throw new TextError("CONFIG_INVALID", "contextWindow must be a non-negative integer");
    }
    if (config.scorer != null && config.scorer !== "frequency" && config.scorer !== "ngram") {
      throw new TextError("CONFIG_INVALID", "scorer must be 'frequency' or 'ngram'");
    }
    if (config.scorer === "ngram" && config.ngram == null) {
      throw new TextError("CONFIG_INVALID", "scorer 'ngram' needs an ngram model");
    }
    if (config.scorer !== "ngram" && config.ngram != null) {
      throw new TextError("CONFIG_INVALID", "ngram is only used by scorer 'ngram'");
    }
    if (config.jieba != null && config.ngram?.tokenization !== "jieba-word") {
      throw new TextError("CONFIG_INVALID", "jieba is only used by tokenization 'jieba-word'");
    }
  }
}


// ------------------------------------------------------------------------------
// Wrapper around the native language detector
// ------------------------------------------------------------------------------

class LanguageDetectorHandle implements TextLanguageDetector {
  readonly #native: TextLanguageDetectorSpec;

  constructor(native: TextLanguageDetectorSpec) {
    this.#native = native;
  }

  async load(config: LanguageDetectorConfig): Promise<void> {
    assertNotLoaded(this.#native);
    if (config == null || typeof config !== "object") {
      throw new TextError("CONFIG_INVALID", "config is required");
    }
    assertModelPath(config.model, "model");
    if (config.minLength != null && (!Number.isInteger(config.minLength) || config.minLength < 0)) {
      throw new TextError("CONFIG_INVALID", "minLength must be a non-negative integer");
    }
    try {
      await this.#native.load({ model: config.model, minLength: config.minLength });
    } catch (error) {
      throw toTextError(error);
    }
  }

  isLoaded(): boolean {
    return this.#native.isLoaded();
  }

  async detect(text: string, options?: DetectOptions): Promise<LanguageDetectionResponse> {
    assertWellFormed(text, "text");
    if (options?.topK != null && (!Number.isInteger(options.topK) || options.topK <= 0)) {
      throw new TextError("CONFIG_INVALID", "topK must be a positive integer");
    }
    try {
      return await this.#native.detect(text, options?.topK == null ? undefined : { topK: options.topK });
    } catch (error) {
      throw toTextError(error);
    }
  }

  async detectSentences(
    text: string,
    segments: SentenceSpanSpec[],
    options?: SentenceDetectOptions
  ): Promise<SentenceLanguageResult> {
    assertWellFormed(text, "text");
    // Shape only. Whether a span fits the text, overlaps its predecessor or is
    // empty depends on the text in UTF-16 units; the native side owns those
    // rules so there is one implementation of them (P2-gaps §7.1).
    if (!Array.isArray(segments)) {
      throw new TextError("INVALID_INPUT", "segments must be an array");
    }
    for (let index = 0; index < segments.length; index++) {
      const span = segments[index];
      if (span == null || !Number.isInteger(span.start) || !Number.isInteger(span.end)) {
        throw new TextError("INVALID_INPUT", `segments[${index}] must hold integer offsets`);
      }
    }
    if (options?.minLength != null && (!Number.isInteger(options.minLength) || options.minLength < 0)) {
      throw new TextError("CONFIG_INVALID", "minLength must be a non-negative integer");
    }
    try {
      return await this.#native.detectSentences(
        text,
        segments,
        options?.minLength == null ? undefined : { minLength: options.minLength }
      );
    } catch (error) {
      throw toTextError(error);
    }
  }

  async unload(): Promise<void> {
    try {
      await this.#native.unload();
    } catch (error) {
      throw toTextError(error);
    }
  }
}

// ------------------------------------------------------------------------------
// Wrapper around the native spell checker
// ------------------------------------------------------------------------------

class SpellCheckerHandle implements TextSpellChecker {
  readonly #native: TextSpellCheckerSpec;

  constructor(native: TextSpellCheckerSpec) {
    this.#native = native;
  }

  async load(config: SpellCheckerConfig): Promise<void> {
    assertNotLoaded(this.#native);
    if (config == null || typeof config !== "object") {
      throw new TextError("CONFIG_INVALID", "config is required");
    }
    // Omitted means the packaged en_US pair. An explicit empty array is still a
    // config error: it is what a filter that selected nothing produces, and
    // silently loading the default would hide the bug.
    if (config.dictionaries != null) {
      if (!Array.isArray(config.dictionaries) || config.dictionaries.length === 0) {
        throw new TextError(
          "CONFIG_INVALID",
          "dictionaries was passed but is empty; omit it to use the packaged en_US pair",
        );
      }
      // dic and aff are an explicit pair; a missing half is a config error rather
      // than a guess about the filename (design §6.3).
      config.dictionaries.forEach((dictionary, index) => {
        if (dictionary == null || typeof dictionary !== "object") {
          throw new TextError("CONFIG_INVALID", `dictionaries[${index}] is required`);
        }
        assertModelPath(dictionary.dic, `dictionaries[${index}].dic`);
        assertModelPath(dictionary.aff, `dictionaries[${index}].aff`);
      });
    }
    if (typeof config.language !== "string" || config.language.length === 0) {
      throw new TextError("CONFIG_INVALID", "language is required");
    }
    if (config.maxCandidates != null && (!Number.isInteger(config.maxCandidates) || config.maxCandidates <= 0)) {
      throw new TextError("CONFIG_INVALID", "maxCandidates must be a positive integer");
    }
    try {
      await this.#native.load({
        dictionaries: config.dictionaries,
        language: config.language,
        maxCandidates: config.maxCandidates,
      });
    } catch (error) {
      throw toTextError(error);
    }
  }

  isLoaded(): boolean {
    return this.#native.isLoaded();
  }

  async check(text: string, options?: CheckOptions): Promise<SpellCandidate[]> {
    assertWellFormed(text, "text");
    if (options?.maxCandidates != null && (!Number.isInteger(options.maxCandidates) || options.maxCandidates <= 0)) {
      throw new TextError("CONFIG_INVALID", "maxCandidates must be a positive integer");
    }
    try {
      return await this.#native.check(
        text,
        options?.maxCandidates == null ? undefined : { maxCandidates: options.maxCandidates },
      );
    } catch (error) {
      throw toTextError(error);
    }
  }

  async unload(): Promise<void> {
    try {
      await this.#native.unload();
    } catch (error) {
      throw toTextError(error);
    }
  }
}

// ------------------------------------------------------------------------------
// Model config translation
//
// The public types are the design's union; the boundary struct is flat. All the
// filling in between happens here so the native side only ever re-validates.
// ------------------------------------------------------------------------------

function isPositiveInteger(value: number): boolean {
  return Number.isInteger(value) && value > 0;
}

function isNonNegativeInteger(value: number): boolean {
  return Number.isInteger(value) && value >= 0;
}

function assertPositiveInteger(value: number | undefined, name: string): void {
  if (value == null) return;
  if (!Number.isInteger(value) || value <= 0) {
    throw new TextError("CONFIG_INVALID", `${name} must be a positive integer`);
  }
}

function assertReferences(references: string[]): void {
  // §8.5: `load([])` and `setReferences([])` must reach the same verdict; an
  // empty reference list is a configuration error on both paths.
  if (!Array.isArray(references) || references.length === 0) {
    throw new TextError("CONFIG_INVALID", "references must hold at least one candidate");
  }
  references.forEach((reference, index) => {
    assertWellFormed(reference, `references[${index}]`);
    if (reference.trim().length === 0) {
      throw new TextError("CONFIG_INVALID", `references[${index}] is empty or whitespace`);
    }
  });
}

function assertMatcherConfig(config: SemanticMatcherConfig): void {
  if (config == null || typeof config !== "object") {
    throw new TextError("CONFIG_INVALID", "config is required");
  }
  assertReferences(config.references);
  if (config.nli == null || typeof config.nli !== "object") {
    throw new TextError("CONFIG_INVALID", "nli is required");
  }
  if (config.nli.task !== "nli") {
    throw new TextError("CONFIG_INVALID", "nli.task must be 'nli'");
  }
  // The underlying config carries `premiseSide`; passing it through a matcher
  // whose NLI contract is anything else would be silently ignored.
  assertModelConfig(config.nli as unknown as TextModelConfig);
  const thresholds = config.thresholds;
  if (thresholds != null) {
    for (const key of ["contradiction", "equivalent", "partial"] as const) {
      const value = thresholds[key];
      if (typeof value !== "number" || !Number.isFinite(value) || value < 0 || value > 1) {
        throw new TextError("CONFIG_INVALID", `thresholds.${key} must be within [0, 1]`);
      }
    }
    // A lower band above the higher one makes `partial` unreachable: the
    // equivalent branch returns first, and the config looks like it works.
    if (thresholds.partial > thresholds.equivalent) {
      throw new TextError("CONFIG_INVALID", "thresholds.partial must not exceed thresholds.equivalent");
    }
  }
}

function assertModelConfig(config: TextModelConfig): void {
  if (config == null || typeof config !== "object") {
    throw new TextError("CONFIG_INVALID", "config is required");
  }
  assertModelPath(config.model, "model");
  if (config.task !== "nli" && (config as { premiseSide?: unknown }).premiseSide != null) {
    // The C++ contract check rejects this too; catching it here names the field
    // that is wrong instead of the whole config.
    throw new TextError("CONFIG_INVALID", "premiseSide only applies to task 'nli'");
  }
  if (config.inputs == null || typeof config.inputs.inputIds !== "string" || config.inputs.inputIds.length === 0) {
    throw new TextError("CONFIG_INVALID", "inputs.inputIds is required");
  }
  // Required by the bridge, not just by the contract: `TextModelConfig` in C++
  // takes a plain `double`/`bool` for these, so leaving one out fails inside the
  // JSI converter ("Value is undefined, expected a number") with no field name.
  // Rejecting them here keeps the error a CONFIG_INVALID with a name.
  if (typeof config.maxBatchSize !== "number") {
    throw new TextError("CONFIG_INVALID", "maxBatchSize is required");
  }
  if (typeof config.dynamicBatch !== "boolean") {
    throw new TextError("CONFIG_INVALID", "dynamicBatch is required");
  }
  if (typeof config.dynamicSequence !== "boolean") {
    throw new TextError("CONFIG_INVALID", "dynamicSequence is required");
  }
  assertPositiveInteger(config.maxBatchSize, "maxBatchSize");
  assertPositiveInteger(config.maxSequenceLength, "maxSequenceLength");
  if (config.dynamicSequence && config.maxSequenceLength == null) {
    throw new TextError("CONFIG_INVALID", "maxSequenceLength is required when dynamicSequence is true");
  }
  if (!config.dynamicBatch && config.maxBatchSize < 2 && config.task === "embedding") {
    // similarity() needs two rows in one run; a fixed batch of 1 can never
    // satisfy it and the native contract check says the same thing.
    throw new TextError("CONFIG_INVALID", "embedding needs maxBatchSize >= 2");
  }
  if (config.task === "embedding") {
    if (config.pooling == null) {
      throw new TextError("CONFIG_INVALID", "pooling is required for task 'embedding'");
    }
    const outputs = config.outputs ?? {};
    if (outputs.tokenEmbeddings == null && outputs.pooledEmbedding == null) {
      throw new TextError("CONFIG_INVALID", "task 'embedding' needs tokenEmbeddings or pooledEmbedding");
    }
    if (outputs.tokenEmbeddings == null && config.pooling !== "none") {
      throw new TextError("CONFIG_INVALID", `pooling '${config.pooling}' needs tokenEmbeddings`);
    }
    if (config.prefix != null) {
      for (const key of ["default", "query", "passage"] as const) {
        const prefix = config.prefix[key];
        if (prefix != null) assertWellFormed(prefix, `prefix.${key}`);
      }
    }
  } else if (config.task === "classification") {
    if (config.outputs?.logits == null) {
      throw new TextError("CONFIG_INVALID", "task 'classification' needs outputs.logits");
    }
  } else if (config.task === "rerank") {
    if (config.outputs?.logits == null) {
      throw new TextError("CONFIG_INVALID", "task 'rerank' needs outputs.logits");
    }
    if (config.scoreMode !== "logit" && config.scoreMode !== "sigmoid" && config.scoreMode !== "softmax1") {
      throw new TextError("CONFIG_INVALID", "task 'rerank' needs scoreMode 'logit' | 'sigmoid' | 'softmax1'");
    }
    // `pooling` is not part of RerankModelConfig, but a JS caller can still pass it.
    if ((config as { pooling?: unknown }).pooling != null) {
      throw new TextError("CONFIG_INVALID", "pooling does not apply to task 'rerank'");
    }
    if (config.tokenizer.typeIds === "zeros") {
      // §3.1: zeros wipes the B side's type id, so the model silently scores worse.
      throw new TextError("CONFIG_INVALID", "typeIds 'zeros' is not allowed for pair tasks");
    }
  } else if (config.task === "nli") {
    if (config.outputs?.logits == null) {
      throw new TextError("CONFIG_INVALID", "task 'nli' needs outputs.logits");
    }
    // §8.3: the three classes are resolved by name, case-insensitively, on the
    // native side. JS only checks that something was handed over; duplicating
    // the parsing here would give two places to disagree.
    if (config.id2label == null || config.id2label.length === 0) {
      throw new TextError("CONFIG_INVALID", "task 'nli' needs id2label");
    }
    if (config.id2label.some((label) => typeof label !== "string")) {
      throw new TextError("CONFIG_INVALID", "id2label must hold strings");
    }
    if ((config as { pooling?: unknown }).pooling != null) {
      throw new TextError("CONFIG_INVALID", "pooling does not apply to task 'nli'");
    }
    if ((config as { scoreMode?: unknown }).scoreMode != null) {
      throw new TextError("CONFIG_INVALID", "scoreMode does not apply to task 'nli'");
    }
    if (config.tokenizer.typeIds === "zeros") {
      // Same reason as rerank: a pair task needs the B side to be identifiable.
      throw new TextError("CONFIG_INVALID", "typeIds 'zeros' is not allowed for pair tasks");
    }
    if (!config.dynamicBatch && config.maxBatchSize < 2) {
      // §8.3 judges both directions, so a fixed batch of one can never hold a
      // pair; the engine says the same thing, this just says it earlier.
      throw new TextError("CONFIG_INVALID", "nli needs maxBatchSize >= 2 or dynamicBatch");
    }
  } else if (config.task === "ner" || config.task === "pos") {
    if (config.outputs?.logits == null) {
      throw new TextError("CONFIG_INVALID", `task '${config.task}' needs outputs.logits`);
    }
    if (config.id2label == null || config.id2label.length === 0) {
      throw new TextError("CONFIG_INVALID", `task '${config.task}' needs id2label`);
    }
    if (config.id2label.some((label) => typeof label !== "string")) {
      throw new TextError("CONFIG_INVALID", "id2label must hold strings");
    }
  } else {
    // Unreachable through the union; JSON configs and `as any` both get here.
    throw new TextError("CONFIG_INVALID", `task '${String((config as { task?: unknown }).task)}' is not implemented yet`);
  }
}

function toSpecEpPreferences(
  config: { executionProviders?: EpPreferenceConfig[]; provider?: string },
): EpPreferenceSpec[] | undefined {
  return config.executionProviders == null
    ? undefined
    : config.executionProviders.map((preference) => ({
        name: preference.name,
        required: preference.required,
        options:
          preference.options == null
            ? undefined
            : preference.options.map((option) => ({ key: option.key, value: option.value })),
      }));
}

function toSpecModelConfig(config: TextModelConfig): TextModelConfigSpec {
  const dtypeOverride: DtypeOverrideEntrySpec[] | undefined =
    config.dtypeOverride == null
      ? undefined
      : Object.entries(config.dtypeOverride)
          .filter(([, dtype]) => dtype != null)
          .map(([name, dtype]) => ({ name, dtype: dtype as ModelDTypeSpec }));

  const executionProviders = toSpecEpPreferences(config);

  const prefix: ModelPrefixSpec | undefined =
    config.task === "embedding" && config.prefix != null
      ? { common: config.prefix.default, query: config.prefix.query, passage: config.prefix.passage }
      : undefined;

  const embedding = config.task === "embedding" ? config : undefined;
  // ner and pos are token classification too: same logits output and activation.
  const tokenTask = config.task === "ner" || config.task === "pos" ? config : undefined;
  const classification = config.task === "classification" ? config : undefined;
  const rerank = config.task === "rerank" ? config : undefined;
  const nli = config.task === "nli" ? config : undefined;
  if (config.task !== "rerank" && (config as { scoreMode?: unknown }).scoreMode != null) {
    throw new TextError("CONFIG_INVALID", "scoreMode belongs to task 'rerank' only");
  }

  return {
    task: config.task as TextTaskSpec,
    // A build without the tokenizer takes ids instead, so the field is absent.
    tokenizer:
      config.tokenizer == null
        ? undefined
        : {
            tokenizer: config.tokenizer.tokenizer,
            truncation: config.tokenizer.truncation,
            maxTokenLength: config.tokenizer.maxTokenLength,
            padding: { tokenId: config.tokenizer.padding?.tokenId },
            jieba: config.tokenizer.jieba,
            addSpecialTokens: config.tokenizer.addSpecialTokens ?? true,
            typeIds: config.tokenizer.typeIds,
            pairTruncation: config.tokenizer.pairTruncation,
          },
    model: config.model,
    inputs: {
      inputIds: config.inputs.inputIds,
      attentionMask: config.inputs.attentionMask,
      typeIds: config.inputs.typeIds,
    },
    outputs: {
      tokenEmbeddings: embedding?.outputs?.tokenEmbeddings,
      pooledEmbedding: embedding?.outputs?.pooledEmbedding,
      logits: (classification ?? tokenTask ?? rerank ?? nli)?.outputs?.logits,
    },
    pooling: embedding == null ? undefined : (embedding.pooling as PoolingSpec),
    normalize: embedding?.normalize,
    prefix,
    scoreMode: (rerank?.scoreMode ?? undefined) as ScoreModeSpec | undefined,
    // Dropped until P2.1: without this line `premiseSide: 'second'` reached the
    // contract as nullopt and the pair was silently judged the other way round.
    premiseSide: nli?.premiseSide as PremiseSideSpec | undefined,
    id2label: config.id2label,
    labelScheme: config.labelScheme as spectypes_NerLabelScheme | undefined,
    tagset: config.tagset as spectypes_PosScheme | undefined,
    activation: (config.task === "ner" || config.task === "pos"
      ? config.activation ?? "softmax"
      : config.task === "classification"
        ? config.activation
        : undefined) as ActivationSpec | undefined,
    maxSequenceLength: config.maxSequenceLength,
    maxBatchSize: config.maxBatchSize,
    truncation: config.truncation,
    dynamicBatch: config.dynamicBatch,
    dynamicSequence: config.dynamicSequence,
    dtypeOverride,
    executionProviders,
    provider: config.provider,
    intraOpThreads: config.intraOpThreads,
    interOpThreads: config.interOpThreads,
    profilingFilePrefix: config.profilingFilePrefix,
  } as TextModelConfigSpec;
}

// ------------------------------------------------------------------------------
// Wrapper around the native encoder
// ------------------------------------------------------------------------------

class EncoderHandle implements TextEncoder {
  readonly #native: TextEncoderSpec;

  constructor(native: TextEncoderSpec) {
    this.#native = native;
  }

  async load(config: EmbeddingModelConfig): Promise<void> {
    assertNotLoaded(this.#native);
    assertModelConfig(config);
    try {
      await this.#native.load(toSpecModelConfig(config));
    } catch (error) {
      throw toTextError(error);
    }
  }

  isLoaded(): boolean {
    return this.#native.isLoaded();
  }

  async encode(texts: string[], options?: EmbeddingOptions): Promise<EmbeddingResult> {
    assertWellFormedList(texts, "texts");
    if (options?.kind != null && options.kind !== "query" && options.kind !== "passage") {
      throw new TextError("CONFIG_INVALID", `unknown prefix kind: ${String(options.kind)}`);
    }
    try {
      return await this.#native.encode(
        texts,
        options?.kind == null ? undefined : ({ kind: options.kind as TextPrefixKindSpec } as EncodeKindOptionsSpec),
      );
    } catch (error) {
      throw toTextError(error);
    }
  }

  async encodeIds(batch: TokenIdBatch, options?: EmbeddingOptions): Promise<EmbeddingResult> {
    try {
      return await this.#native.encodeIds(batch as TokenIdBatchSpec, options as EncodeKindOptionsSpec | undefined);
    } catch (error) {
      throw toTextError(error);
    }
  }

  async similarity(a: string, b: string, options?: SimilarityConfig): Promise<number> {
    assertWellFormed(a, "a");
    assertWellFormed(b, "b");
    try {
      return await this.#native.similarity(
        a,
        b,
        options == null
          ? undefined
          : ({ kindA: options.kindA as TextPrefixKindSpec, kindB: options.kindB as TextPrefixKindSpec } as SimilarityOptionsSpec),
      );
    } catch (error) {
      throw toTextError(error);
    }
  }

  async unload(): Promise<void> {
    try {
      await this.#native.unload();
    } catch (error) {
      throw toTextError(error);
    }
  }

  executionEvidence(): ExecutionEvidence[] {
    return this.#native.executionEvidence();
  }
}

// ------------------------------------------------------------------------------
// Wrapper around the native classifier
// ------------------------------------------------------------------------------

class ClassifierHandle implements TextClassifier {
  readonly #native: TextClassifierSpec;

  constructor(native: TextClassifierSpec) {
    this.#native = native;
  }

  async load(config: ClassificationModelConfig): Promise<void> {
    assertNotLoaded(this.#native);
    assertModelConfig(config);
    try {
      await this.#native.load(toSpecModelConfig(config));
    } catch (error) {
      throw toTextError(error);
    }
  }

  isLoaded(): boolean {
    return this.#native.isLoaded();
  }

  async classify(texts: string[], options?: ClassifyOptions): Promise<ClassificationResult[]> {
    assertWellFormedList(texts, "texts");
    assertPositiveInteger(options?.topK, "topK");
    try {
      const nativeOptions: ClassifyOptionsSpec | undefined =
        options == null ? undefined : { topK: options.topK, all: options.all ?? false };
      return await this.#native.classify(texts, nativeOptions);
    } catch (error) {
      throw toTextError(error);
    }
  }

  async classifyIds(batch: TokenIdBatch, options?: ClassifyOptions): Promise<ClassificationResult[]> {
    assertPositiveInteger(options?.topK, "topK");
    try {
      const nativeOptions: ClassifyOptionsSpec | undefined =
        options == null ? undefined : { topK: options.topK, all: options.all ?? false };
      return await this.#native.classifyIds(batch as TokenIdBatchSpec, nativeOptions);
    } catch (error) {
      throw toTextError(error);
    }
  }

  async unload(): Promise<void> {
    try {
      await this.#native.unload();
    } catch (error) {
      throw toTextError(error);
    }
  }

  executionEvidence(): ExecutionEvidence[] {
    return this.#native.executionEvidence();
  }
}

// ------------------------------------------------------------------------------
// Wrappers around the native token classifiers
// ------------------------------------------------------------------------------

class NerHandle implements TextNer {
  readonly #native: TextNerSpec;

  constructor(native: TextNerSpec) {
    this.#native = native;
  }

  async load(config: NerModelConfig): Promise<void> {
    assertNotLoaded(this.#native);
    assertModelConfig(config);
    try {
      await this.#native.load(toSpecModelConfig(config));
    } catch (error) {
      throw toTextError(error);
    }
  }

  isLoaded(): boolean {
    return this.#native.isLoaded();
  }

  async extractEntities(texts: string[], options?: NerOptions): Promise<EntityResult[][]> {
    assertWellFormedList(texts, "texts");
    if (options?.aggregation != null && !["simple", "first", "max"].includes(options.aggregation)) {
      throw new TextError("CONFIG_INVALID", `unknown aggregation: ${String(options.aggregation)}`);
    }
    try {
      const nativeOptions: NerOptionsSpec | undefined =
        options?.aggregation == null ? undefined : { aggregation: options.aggregation as NerAggregationSpec };
      return await this.#native.extractEntities(texts, nativeOptions);
    } catch (error) {
      throw toTextError(error);
    }
  }

  async extractEntitiesIds(batch: TokenIdBatch, options?: NerOptions): Promise<EntityResult[][]> {
    assertIdBatch(batch, true);
    if (options?.aggregation != null && !["simple", "first", "max"].includes(options.aggregation)) {
      throw new TextError("CONFIG_INVALID", `unknown aggregation: ${String(options.aggregation)}`);
    }
    try {
      const nativeOptions: NerOptionsSpec | undefined =
        options?.aggregation == null ? undefined : { aggregation: options.aggregation as NerAggregationSpec };
      return await this.#native.extractEntitiesIds(batch as TokenIdBatchSpec, nativeOptions);
    } catch (error) {
      throw toTextError(error);
    }
  }

  async unload(): Promise<void> {
    try {
      await this.#native.unload();
    } catch (error) {
      throw toTextError(error);
    }
  }

  executionEvidence(): ExecutionEvidence[] {
    return this.#native.executionEvidence();
  }
}

class PosHandle implements TextPos {
  readonly #native: TextPosSpec;

  constructor(native: TextPosSpec) {
    this.#native = native;
  }

  async load(config: PosModelConfig): Promise<void> {
    assertNotLoaded(this.#native);
    assertModelConfig(config);
    try {
      await this.#native.load(toSpecModelConfig(config));
    } catch (error) {
      throw toTextError(error);
    }
  }

  isLoaded(): boolean {
    return this.#native.isLoaded();
  }

  async tag(texts: string[]): Promise<PosToken[][]> {
    assertWellFormedList(texts, "texts");
    try {
      return await this.#native.tag(texts);
    } catch (error) {
      throw toTextError(error);
    }
  }

  async tagIds(batch: TokenIdBatch): Promise<PosToken[][]> {
    assertIdBatch(batch, true);
    try {
      return await this.#native.tagIds(batch as TokenIdBatchSpec);
    } catch (error) {
      throw toTextError(error);
    }
  }

  async unload(): Promise<void> {
    try {
      await this.#native.unload();
    } catch (error) {
      throw toTextError(error);
    }
  }

  executionEvidence(): ExecutionEvidence[] {
    return this.#native.executionEvidence();
  }
}

class SummarizerHandle implements TextSummarizer {
  readonly #native: TextSummarizerSpec;

  constructor(native: TextSummarizerSpec) {
    this.#native = native;
  }

  async load(config: SummarizerConfig): Promise<void> {
    if (config.maxSentences != null && !isPositiveInteger(config.maxSentences)) {
      throw new TextError("CONFIG_INVALID", "maxSentences must be a positive integer");
    }
    if (config.maxLength != null && !isNonNegativeInteger(config.maxLength)) {
      throw new TextError("CONFIG_INVALID", "maxLength must be a non-negative integer");
    }
    try {
      await this.#native.load({
        maxSentences: config.maxSentences,
        maxLength: config.maxLength,
      } as SummarizerConfigSpec);
    } catch (error) {
      throw toTextError(error);
    }
  }

  isLoaded(): boolean {
    return this.#native.isLoaded();
  }

  async summarize(text: string, options?: SummaryOptions): Promise<SummaryResult> {
    assertWellFormed(text, "text");
    if (options?.maxSentences != null && !isPositiveInteger(options.maxSentences)) {
      throw new TextError("CONFIG_INVALID", "maxSentences must be a positive integer");
    }
    if (options?.maxLength != null && !isNonNegativeInteger(options.maxLength)) {
      throw new TextError("CONFIG_INVALID", "maxLength must be a non-negative integer");
    }
    try {
      return await this.#native.summarize(text, options as SummaryOptionsSpec | undefined);
    } catch (error) {
      throw toTextError(error);
    }
  }

  async unload(): Promise<void> {
    try {
      await this.#native.unload();
    } catch (error) {
      throw toTextError(error);
    }
  }
}

// ------------------------------------------------------------------------------
// Facade
// ------------------------------------------------------------------------------

// ------------------------------------------------------------------------------
// Wrapper around the native sentence segmenter
// ------------------------------------------------------------------------------

class SentenceSegmenterHandle implements TextSentenceSegmenter {
  readonly #native: TextSentenceSegmenterSpec;

  constructor(native: TextSentenceSegmenterSpec) {
    this.#native = native;
  }

  async load(config: SentenceSegmenterConfig): Promise<void> {
    assertNotLoaded(this.#native);
    if (config == null || typeof config !== "object") {
      throw new TextError("CONFIG_INVALID", "config is required");
    }
    if (typeof config.language !== "string" || config.language.trim().length === 0) {
      throw new TextError("CONFIG_INVALID", "language is required");
    }
    const abbreviations = config.abbreviations ?? "builtin";
    let nativeConfig: SentenceSegmenterConfigSpec;
    if (abbreviations === "builtin" || abbreviations === "off") {
      nativeConfig = { language: config.language, mode: abbreviations };
    } else {
      assertModelPath(abbreviations, "abbreviations");
      nativeConfig = { language: config.language, mode: "custom", table: abbreviations };
    }
    try {
      await this.#native.load(nativeConfig);
    } catch (error) {
      throw toTextError(error);
    }
  }

  isLoaded(): boolean {
    return this.#native.isLoaded();
  }

  async segment(texts: string[]): Promise<SentenceSpanSpec[][]> {
    assertWellFormedList(texts, "texts");
    try {
      return await this.#native.segment(texts);
    } catch (error) {
      throw toTextError(error);
    }
  }

  availableBuiltinLanguages(): string[] {
    return this.#native.availableBuiltinLanguages();
  }

  async unload(): Promise<void> {
    try {
      await this.#native.unload();
    } catch (error) {
      throw toTextError(error);
    }
  }
}

// ------------------------------------------------------------------------------
// Wrapper around the native readability analyzer
// ------------------------------------------------------------------------------

class ReadabilityAnalyzerHandle implements TextReadabilityAnalyzer {
  readonly #native: TextReadabilityAnalyzerSpec;

  constructor(native: TextReadabilityAnalyzerSpec) {
    this.#native = native;
  }

  async load(config: ReadabilityConfig): Promise<void> {
    assertNotLoaded(this.#native);
    if (config == null || typeof config !== "object") {
      throw new TextError("CONFIG_INVALID", "config is required");
    }
    if (config.language !== "en" && config.language !== "zh" && config.language !== "auto") {
      throw new TextError("CONFIG_INVALID", "language must be en, zh or auto");
    }
    const wordSegmentation = config.wordSegmentation ?? "none";
    if (wordSegmentation !== "none" && wordSegmentation !== "jieba") {
      throw new TextError("CONFIG_INVALID", "wordSegmentation must be none or jieba");
    }
    if (config.language === "en" && wordSegmentation === "jieba") {
      throw new TextError("CONFIG_INVALID", "en only allows wordSegmentation none");
    }
    if (wordSegmentation === "jieba" && config.jieba != null) {
      assertModelPath(config.jieba.dict, "jieba.dict");
      assertModelPath(config.jieba.hmm, "jieba.hmm");
      if (config.jieba.userDict != null) {
        assertModelPath(config.jieba.userDict, "jieba.userDict");
      }
    }
    if (config.syllableDictionary != null) {
      assertModelPath(config.syllableDictionary, "syllableDictionary");
    }
    if (config.lid != null) {
      assertModelPath(config.lid, "lid");
    }
    const nativeConfig: ReadabilityConfigSpec = {
      language: config.language,
      wordSegmentation,
      jieba: config.jieba,
      syllableDictionary: config.syllableDictionary,
      lid: config.lid,
    };
    try {
      await this.#native.load(nativeConfig);
    } catch (error) {
      throw toTextError(error);
    }
  }

  isLoaded(): boolean {
    return this.#native.isLoaded();
  }

  async analyze(text: string): Promise<ReadabilityReport> {
    assertWellFormed(text, "text");
    try {
      return await this.#native.analyze(text);
    } catch (error) {
      throw toTextError(error);
    }
  }

  async unload(): Promise<void> {
    try {
      await this.#native.unload();
    } catch (error) {
      throw toTextError(error);
    }
  }
}

// ------------------------------------------------------------------------------
// Wrapper around the native keyword extractor
// ------------------------------------------------------------------------------

class PunctuatorHandle implements TextPunctuator {
  readonly #native: TextPunctuatorSpec;

  constructor(native: TextPunctuatorSpec) {
    this.#native = native;
  }

  async load(config: PunctuatorConfig): Promise<void> {
    assertNotLoaded(this.#native);
    if (config == null || typeof config !== "object") {
      throw new TextError("CONFIG_INVALID", "config is required");
    }
    assertModelPath(config.model, "model");
    if (config.vocab != null) assertModelPath(config.vocab, "vocab");
    if (config.tokenizer != null) {
      assertModelPath(config.tokenizer.tokenizer, "tokenizer.tokenizer");
    }
    if (config.inputs == null || typeof config.inputs.inputIds !== "string" || config.inputs.inputIds.length === 0) {
      throw new TextError("CONFIG_INVALID", "inputs.inputIds is required");
    }
    if (config.outputs == null || typeof config.outputs.logits !== "string" || config.outputs.logits.length === 0) {
      throw new TextError("CONFIG_INVALID", "outputs.logits is required");
    }
    if (config.labelMap != null) {
      if (!Array.isArray(config.labelMap) || config.labelMap.length !== 5 ||
          !config.labelMap.every((v) => Number.isInteger(v) && v >= 0 && v <= 4)) {
        throw new TextError("CONFIG_INVALID", "labelMap must be five integers in 0..4");
      }
    }
    if (config.aggregation != null && !["simple", "first", "max"].includes(config.aggregation)) {
      throw new TextError("CONFIG_INVALID", `unknown aggregation: ${String(config.aggregation)}`);
    }
    if (config.tokenizer == null) {
      if (config.labelMap != null) {
        throw new TextError("CONFIG_INVALID", "labelMap is only valid for the WordPiece variant");
      }
      if (config.aggregation != null) {
        throw new TextError("CONFIG_INVALID", "aggregation is only valid for the WordPiece variant");
      }
    } else if (config.labelMap == null) {
      throw new TextError("CONFIG_INVALID", "labelMap is required for the WordPiece variant");
    }
    // Optional: the native layer falls back to the packaged dict-jieba unit and
    // rejects the load itself when this build ships no bundle. Only a partially
    // specified dictionary is a caller error, and it is caught here.
    if (config.jieba != null) {
      assertModelPath(config.jieba.dict, "jieba.dict");
      assertModelPath(config.jieba.hmm, "jieba.hmm");
      if (config.jieba.userDict != null) assertModelPath(config.jieba.userDict, "jieba.userDict");
    }
    if (config.maxChars != null && (!Number.isSafeInteger(config.maxChars) || config.maxChars <= 0)) {
      throw new TextError("CONFIG_INVALID", "maxChars must be a positive integer");
    }
    const nativeConfig: PunctuatorConfigSpec = {
      model: config.model,
      vocab: config.vocab,
      tokenizer: config.tokenizer,
      inputs: config.inputs,
      outputs: config.outputs,
      labelMap: config.labelMap,
      aggregation: config.aggregation,
      jieba: config.jieba,
      maxChars: config.maxChars,
      executionProviders: toSpecEpPreferences(config),
      provider: config.provider,
      intraOpThreads: config.intraOpThreads,
      interOpThreads: config.interOpThreads,
    };
    try {
      await this.#native.load(nativeConfig);
    } catch (error) {
      throw toTextError(error);
    }
  }

  isLoaded(): boolean {
    return this.#native.isLoaded();
  }

  async restore(text: string): Promise<PunctuationResult> {
    assertWellFormed(text, "text");
    try {
      const result: PunctuationResult = await this.#native.restore(text);
      // The native side assembles `text` with the same frozen merge rule; a
      // mismatch means the two implementations drifted, not a caller error.
      if (applyPunctuationEdits(text, result.edits) !== result.text) {
        throw new TextError("INFERENCE_FAILED", "restore() text does not match its edits");
      }
      return result;
    } catch (error) {
      throw toTextError(error);
    }
  }

  async unload(): Promise<void> {
    try {
      await this.#native.unload();
    } catch (error) {
      throw toTextError(error);
    }
  }

  executionEvidence(): ExecutionEvidence[] {
    return this.#native.executionEvidence();
  }
}

class KeywordExtractorHandle implements TextKeywordExtractor {
  readonly #native: TextKeywordExtractorSpec;

  constructor(native: TextKeywordExtractorSpec) {
    this.#native = native;
  }

  async load(config: KeywordConfig): Promise<void> {
    assertNotLoaded(this.#native);
    if (config == null || typeof config !== "object") {
      throw new TextError("CONFIG_INVALID", "config is required");
    }
    if (config.topK != null && (!Number.isSafeInteger(config.topK) || config.topK < 0)) {
      throw new TextError("CONFIG_INVALID", "topK must be a non-negative integer");
    }
    if (config.stopwords != null) {
      assertModelPath(config.stopwords, "stopwords");
    }
    const nativeConfig: KeywordConfigSpec = {
      language: config.language,
      topK: config.topK,
      stopwords: config.stopwords,
    };
    try {
      await this.#native.load(nativeConfig);
    } catch (error) {
      throw toTextError(error);
    }
  }

  isLoaded(): boolean {
    return this.#native.isLoaded();
  }

  async extract(text: string): Promise<Keyword[]> {
    assertWellFormed(text, "text");
    try {
      return await this.#native.extract(text);
    } catch (error) {
      throw toTextError(error);
    }
  }

  async extractMany(documents: string[]): Promise<Keyword[][]> {
    assertWellFormedList(documents, "documents");
    try {
      return await this.#native.extractMany(documents);
    } catch (error) {
      throw toTextError(error);
    }
  }

  async unload(): Promise<void> {
    try {
      await this.#native.unload();
    } catch (error) {
      throw toTextError(error);
    }
  }
}

class LemmatizerHandle implements TextLemmatizer {
  readonly #native: TextLemmatizerSpec;

  constructor(native: TextLemmatizerSpec) {
    this.#native = native;
  }

  async load(config: LemmatizerConfig): Promise<void> {
    assertNotLoaded(this.#native);
    if (config == null || typeof config !== "object") {
      throw new TextError("CONFIG_INVALID", "config is required");
    }
    if (config.language !== "en") {
      // The value is well-formed, so a language with no shipped dictionary is not
      // a typo: LANGUAGE_UNAVAILABLE is what the native object raises, and what
      // TextInflector already raises for its paradigm table.
      throw new TextError("LANGUAGE_UNAVAILABLE", "v1 only supports language 'en'");
    }
    assertModelPath(config.dictionary, "dictionary");
    const nativeConfig: LemmatizerConfigSpec = {
      language: config.language,
      dictionary: config.dictionary,
    };
    try {
      await this.#native.load(nativeConfig);
    } catch (error) {
      throw toTextError(error);
    }
  }

  isLoaded(): boolean {
    return this.#native.isLoaded();
  }

  indexInfo(): LexiconIndexInfo | null {
    const info: LexiconIndexInfoSpec | null = this.#native.indexInfo();
    if (info == null) return null;
    return {
      normalizationOrder: info.normalizationOrder,
      unicodeVersion: info.unicodeVersion,
      lowercaseMappingDigest: info.lowercaseMappingDigest,
      dictionaryDigest: info.dictionaryDigest,
      indexRevision: info.indexRevision,
      headwordList: info.headwordList,
    };
  }

  async lemmatize(text: string): Promise<LemmaToken[]> {
    assertWellFormed(text, "text");
    let tokens: LemmaTokenSpec[];
    try {
      tokens = await this.#native.lemmatize(text);
    } catch (error) {
      throw toTextError(error);
    }
    return tokens.map((token) => ({
      text: token.text,
      lemma: token.lemma,
      start: token.start,
      end: token.end,
      source: token.source,
    }));
  }

  async unload(): Promise<void> {
    try {
      await this.#native.unload();
    } catch (error) {
      throw toTextError(error);
    }
  }
}

class RewriterHandle implements TextRewriter {
  readonly #native: TextRewriterSpec;

  constructor(native: TextRewriterSpec) {
    this.#native = native;
  }

  async load(config: RewriteConfig): Promise<void> {
    assertNotLoaded(this.#native);
    if (config == null || typeof config !== "object") {
      throw new TextError("CONFIG_INVALID", "config is required");
    }
    assertModelPath(config.encoder, "encoder");
    assertModelPath(config.decoder, "decoder");
    assertModelPath(config.tokenizer, "tokenizer");
    const ids = config.specialTokens;
    if (ids == null || typeof ids !== "object") {
      throw new TextError("CONFIG_INVALID", "specialTokens are required: decoderStart, eos and pad have no defaults");
    }
    for (const [name, value] of [
      ["specialTokens.decoderStart", ids.decoderStart],
      ["specialTokens.eos", ids.eos],
      ["specialTokens.pad", ids.pad],
    ] as const) {
      if (!Number.isInteger(value) || value < 0) {
        throw new TextError("CONFIG_INVALID", `${name} must be a non-negative integer`);
      }
    }
    const positive = (name: string, value: number) => {
      if (!Number.isInteger(value) || value < 1) {
        throw new TextError("CONFIG_INVALID", `${name} must be a positive integer`);
      }
    };
    positive("vocabSize", config.vocabSize);
    positive("maxLength", config.maxLength);
    positive("maxNewTokens", config.maxNewTokens);
    if (config.memoryBudgetBytes != null && (!Number.isInteger(config.memoryBudgetBytes) || config.memoryBudgetBytes < 0)) {
      throw new TextError("CONFIG_INVALID", "memoryBudgetBytes must be a non-negative integer");
    }
    const nativeConfig: RewriteConfigSpec = {
      encoder: config.encoder,
      decoder: config.decoder,
      tokenizer: config.tokenizer,
      specialTokens: ids as Seq2SeqSpecialTokensSpec,
      vocabSize: config.vocabSize,
      maxLength: config.maxLength,
      maxNewTokens: config.maxNewTokens,
      promptPrefix: config.promptPrefix,
      memoryBudgetBytes: config.memoryBudgetBytes,
      executionProviders: toSpecEpPreferences(config),
      provider: config.provider,
      intraOpThreads: config.intraOpThreads,
      interOpThreads: config.interOpThreads,
      profilingFilePrefix: config.profilingFilePrefix,
    };
    try {
      await this.#native.load(nativeConfig);
    } catch (error) {
      throw toTextError(error);
    }
  }

  isLoaded(): boolean {
    return this.#native.isLoaded();
  }

  async rewrite(text: string): Promise<RewriteResult> {
    assertWellFormed(text, "text");
    if (text.trim() === "") {
      throw new TextError("EMPTY_TEXT", "rewrite() needs a sentence");
    }
    let result: RewriteResultSpec;
    try {
      result = await this.#native.rewrite(text);
    } catch (error) {
      throw toTextError(error);
    }
    return {
      text: result.text,
      truncated: result.truncated,
      decodeFailed: result.decodeFailed,
      guard: result.guard,
    };
  }

  cancel(): void {
    try {
      this.#native.cancel();
    } catch (error) {
      throw toTextError(error);
    }
  }

  async unload(): Promise<void> {
    try {
      await this.#native.unload();
    } catch (error) {
      throw toTextError(error);
    }
  }

  executionEvidence(): ExecutionEvidence[] {
    return this.#native.executionEvidence();
  }
}

class InflectorHandle implements TextInflector {
  readonly #native: TextInflectorSpec;

  constructor(native: TextInflectorSpec) {
    this.#native = native;
  }

  async load(config: InflectorConfig): Promise<void> {
    assertNotLoaded(this.#native);
    if (config == null || typeof config !== "object") {
      throw new TextError("CONFIG_INVALID", "config is required");
    }
    const language = config.language ?? "en";
    if (language !== "en") {
      // Not a typo: the value is well-formed and the package simply ships no
      // data for it, which is what LANGUAGE_UNAVAILABLE says.
      throw new TextError("LANGUAGE_UNAVAILABLE", `v1 ships a paradigm table for 'en' only, got '${language}'`);
    }
    if (config.paradigm != null) {
      assertModelPath(config.paradigm, "paradigm");
    }
    const nativeConfig: InflectorConfigSpec = { language, paradigm: config.paradigm };
    try {
      await this.#native.load(nativeConfig);
    } catch (error) {
      throw toTextError(error);
    }
  }

  isLoaded(): boolean {
    return this.#native.isLoaded();
  }

  indexInfo(): LexiconIndexInfo | null {
    const info: LexiconIndexInfoSpec | null = this.#native.indexInfo();
    if (info == null) return null;
    return {
      normalizationOrder: info.normalizationOrder,
      unicodeVersion: info.unicodeVersion,
      lowercaseMappingDigest: info.lowercaseMappingDigest,
      dictionaryDigest: info.dictionaryDigest,
      indexRevision: info.indexRevision,
      headwordList: info.headwordList,
    };
  }

  async analyze(text: string): Promise<MorphToken[]> {
    assertWellFormed(text, "text");
    let tokens: MorphTokenSpec[];
    try {
      tokens = await this.#native.analyze(text);
    } catch (error) {
      throw toTextError(error);
    }
    return tokens.map((token) => ({
      text: token.text,
      start: token.start,
      end: token.end,
      analyses: token.analyses.map((analysis) => this.#toAnalysis(analysis)),
    }));
  }

  #toAnalysis(analysis: MorphAnalysisSpec): MorphAnalysis {
    return {
      lemma: analysis.lemma,
      upos: analysis.upos,
      features: this.#toFeatures(analysis.features),
      source: analysis.source,
    };
  }

  // Rebuild the struct field by field instead of spreading: absent stays absent
  // (the native side omits it), while `""` must survive as a value.
  #toFeatures(spec: UdFeaturesSpec): UdFeatures {
    const features: UdFeatures = {};
    const names: [keyof UdFeatures, string | undefined][] = [
      ["Animacy", spec.Animacy],
      ["Aspect", spec.Aspect],
      ["Case", spec.Case],
      ["Definite", spec.Definite],
      ["Degree", spec.Degree],
      ["Gender", spec.Gender],
      ["Mood", spec.Mood],
      ["Number", spec.Number],
      ["NumType", spec.NumType],
      ["Person", spec.Person],
      ["Polarity", spec.Polarity],
      ["Poss", spec.Poss],
      ["PronType", spec.PronType],
      ["Reflex", spec.Reflex],
      ["Tense", spec.Tense],
      ["Variant", spec.Variant],
      ["VerbForm", spec.VerbForm],
      ["Voice", spec.Voice],
    ];
    for (const [name, value] of names) {
      if (value !== undefined) features[name] = value;
    }
    return features;
  }

  async generate(lemma: string, features: UdFeatures): Promise<string[]> {
    assertWellFormed(lemma, "lemma");
    const nativeFeatures = toSpecFeatures(features);
    try {
      return await this.#native.generate(lemma, nativeFeatures);
    } catch (error) {
      throw toTextError(error);
    }
  }

  async paradigm(lemma: string): Promise<ParadigmEntry[]> {
    assertWellFormed(lemma, "lemma");
    let entries: ParadigmEntrySpec[];
    try {
      entries = await this.#native.paradigm(lemma);
    } catch (error) {
      throw toTextError(error);
    }
    return entries.map((entry) => ({
      pos: entry.pos,
      basis: entry.basis,
      forms: entry.forms.map((form) => ({
        form: form.form,
        features: this.#toFeatures(form.features),
        source: form.source,
      })),
    }));
  }

  async unload(): Promise<void> {
    try {
      await this.#native.unload();
    } catch (error) {
      throw toTextError(error);
    }
  }
}

class CjkSpellHandle implements TextCjkSpellChecker {
  readonly #native: TextCjkSpellCheckerSpec;

  constructor(native: TextCjkSpellCheckerSpec) {
    this.#native = native;
  }

  async load(config: CjkSpellConfig): Promise<void> {
    assertNotLoaded(this.#native);
    if (config == null || typeof config !== "object") {
      throw new TextError("CONFIG_INVALID", "config is required");
    }
    if (config.language != null && config.language !== "zh-Hans") {
      throw new TextError("CONFIG_INVALID", "v1 only supports language 'zh-Hans'");
    }
    if (config.ranking !== "lexicon" && config.ranking !== "lexicon+ngram") {
      throw new TextError("CONFIG_INVALID", "ranking must be 'lexicon' or 'lexicon+ngram'");
    }
    if (config.maxCandidates != null && (!Number.isSafeInteger(config.maxCandidates) || config.maxCandidates < 0)) {
      throw new TextError("CONFIG_INVALID", "maxCandidates must be a non-negative integer");
    }
    if (config.lexicon != null) {
      assertModelPath(config.lexicon, "lexicon");
    }
    // The packaged tables count as a candidate source, so "both absent" is not a
    // config error by itself any more: native answers it, and only a build with
    // no bundle and no paths ends in CONFIG_INVALID. Deciding it here would mean
    // duplicating the manifest question into JS.
    if (config.confusion != null) {
      assertModelPath(config.confusion, "confusion");
    }
    if (config.pinyin != null) {
      assertModelPath(config.pinyin, "pinyin");
    }
    if (config.ngram != null) {
      assertModelPath(config.ngram.model, "ngram.model");
    }
    if (config.unknownCharacterCandidates != null &&
        typeof config.unknownCharacterCandidates !== "boolean") {
      throw new TextError("CONFIG_INVALID", "unknownCharacterCandidates must be a boolean");
    }
    // Native rejects `lexicon+ngram` with FEATURE_UNAVAILABLE: no fallback to
    // lexicon-only scores is allowed (§5.7).
    const nativeConfig: CjkSpellConfigSpec = {
      language: config.language,
      lexicon: config.lexicon,
      confusion: config.confusion,
      pinyin: config.pinyin,
      ranking: config.ranking,
      ngram: config.ngram,
      maxCandidates: config.maxCandidates,
      unknownCharacterCandidates: config.unknownCharacterCandidates,
    };
    try {
      await this.#native.load(nativeConfig);
    } catch (error) {
      throw toTextError(error);
    }
  }

  isLoaded(): boolean {
    return this.#native.isLoaded();
  }

  async check(text: string, options?: CjkCheckOptions): Promise<CjkSuggestion[]> {
    if (options?.maxCandidates != null && (!Number.isSafeInteger(options.maxCandidates) || options.maxCandidates < 0)) {
      throw new TextError("CONFIG_INVALID", "maxCandidates must be a non-negative integer");
    }
    assertWellFormed(text, "text");
    const nativeOptions: CjkCheckOptionsSpec | undefined =
      options?.maxCandidates == null ? undefined : { maxCandidates: options.maxCandidates };
    let suggestions: CjkSuggestionSpec[];
    try {
      suggestions = await this.#native.check(text, nativeOptions);
    } catch (error) {
      throw toTextError(error);
    }
    return suggestions.map((suggestion) => ({
      start: suggestion.start,
      end: suggestion.end,
      original: suggestion.original,
      candidates: suggestion.candidates.map((candidate) => ({
        text: candidate.text,
        score: candidate.score,
      })),
      errorType: suggestion.errorType,
      score: suggestion.score,
    }));
  }

  async unload(): Promise<void> {
    try {
      await this.#native.unload();
    } catch (error) {
      throw toTextError(error);
    }
  }
}

class RerankerHandle implements TextReranker {
  readonly #native: TextRerankerSpec;

  constructor(native: TextRerankerSpec) {
    this.#native = native;
  }

  async load(config: RerankModelConfig): Promise<void> {
    assertNotLoaded(this.#native);
    assertModelConfig(config);
    try {
      await this.#native.load(toSpecModelConfig(config));
    } catch (error) {
      throw toTextError(error);
    }
  }

  isLoaded(): boolean {
    return this.#native.isLoaded();
  }

  async rerank(query: string, documents: string[], options?: RerankOptions): Promise<RankedDocument[]> {
    // §5.11 order: options first, then the query, then each document. `topK: 0`
    // must not mask an empty query (`rerank('', docs, {topK: 0})` -> EMPTY_TEXT).
    const topK = options?.topK;
    if (topK != null && (!Number.isSafeInteger(topK) || topK < 0)) {
      throw new TextError("CONFIG_INVALID", "topK must be a non-negative integer");
    }
    assertWellFormed(query, "query");
    if (query.trim().length === 0) {
      throw new TextError("EMPTY_TEXT", "query must not be empty");
    }
    assertWellFormedList(documents, "documents");
    let result: RankedDocumentSpec[];
    try {
      result = await this.#native.rerank(query, documents, topK == null ? undefined : { topK });
    } catch (error) {
      throw toTextError(error);
    }
    return result.map((entry) => ({
      index: entry.index,
      score: entry.score,
      isProbability: entry.isProbability,
    }));
  }

  async unload(): Promise<void> {
    try {
      await this.#native.unload();
    } catch (error) {
      throw toTextError(error);
    }
  }

  executionEvidence(): ExecutionEvidence[] {
    return this.#native.executionEvidence();
  }
}

class SemanticMatcherHandle implements TextSemanticMatcher {
  readonly #native: TextSemanticMatcherSpec;

  constructor(native: TextSemanticMatcherSpec) {
    this.#native = native;
  }

  async load(config: SemanticMatcherConfig): Promise<void> {
    assertNotLoaded(this.#native);
    assertMatcherConfig(config);
    try {
      await this.#native.load({
        references: config.references,
        nli: toSpecModelConfig(config.nli),
        thresholds: config.thresholds,
        truncationPolicy: config.truncationPolicy,
      });
    } catch (error) {
      throw toTextError(error);
    }
  }

  isLoaded(): boolean {
    return this.#native.isLoaded();
  }

  async setReferences(references: string[]): Promise<void> {
    assertReferences(references);
    try {
      await this.#native.setReferences(references);
    } catch (error) {
      throw toTextError(error);
    }
  }

  async match(answer: string): Promise<SemanticMatchResult> {
    assertWellFormed(answer, "answer");
    try {
      const result = await this.#native.match(answer);
      return {
        label: result.label,
        score: result.score,
        algorithm: result.algorithm,
        thresholds: result.thresholds,
        truncation: result.truncation,
        truncationPolicy: result.truncationPolicy,
        bestReferenceIndex: result.bestReferenceIndex,
        perReference: result.perReference,
        provenance: result.provenance,
      };
    } catch (error) {
      throw toTextError(error);
    }
  }

  async unload(): Promise<void> {
    try {
      await this.#native.unload();
    } catch (error) {
      throw toTextError(error);
    }
  }

  executionEvidence(): ExecutionEvidence[] {
    return this.#native.executionEvidence();
  }
}

class DependencyParserHandle implements TextDependencyParser {
  readonly #native: TextDependencyParserSpec;

  constructor(native: TextDependencyParserSpec) {
    this.#native = native;
  }

  async load(config: DependencyParserConfig): Promise<void> {
    assertNotLoaded(this.#native);
    if (config.language != null && config.language !== "en") {
      throw new TextError("CONFIG_INVALID", "v1 only supports language 'en'");
    }
    if (config.maxTokens != null && (!Number.isSafeInteger(config.maxTokens) || config.maxTokens < 1)) {
      throw new TextError("CONFIG_INVALID", "maxTokens must be a positive integer");
    }
    if (config.maxBatchSize != null && (!Number.isSafeInteger(config.maxBatchSize) || config.maxBatchSize < 1)) {
      throw new TextError("CONFIG_INVALID", "maxBatchSize must be a positive integer");
    }
    const nativeConfig: DependencyParserConfigSpec = {
      language: config.language,
      model: config.model,
      tokenizer: config.tokenizer,
      labels: config.labels,
      maxTokens: config.maxTokens,
      maxBatchSize: config.maxBatchSize,
      executionProviders: toSpecEpPreferences(config),
      provider: config.provider,
      intraOpThreads: config.intraOpThreads,
      interOpThreads: config.interOpThreads,
    };
    try {
      await this.#native.load(nativeConfig);
    } catch (error) {
      throw toTextError(error);
    }
  }

  isLoaded(): boolean {
    return this.#native.isLoaded();
  }

  async parse(texts: string[]): Promise<DependencyTree[][]> {
    assertWellFormedList(texts, "texts");
    let result: DependencyTreeSpec[][];
    try {
      result = await this.#native.parse(texts);
    } catch (error) {
      throw toTextError(error);
    }
    return result.map((trees) =>
      trees.map((tree) => ({
        start: tree.start,
        end: tree.end,
        tokens: tree.tokens.map((token) => ({
          index: token.index,
          text: token.text,
          start: token.start,
          end: token.end,
          head: token.head,
          deprel: token.deprel,
          upos: token.upos ?? null,
        })),
      })),
    );
  }

  async unload(): Promise<void> {
    try {
      await this.#native.unload();
    } catch (error) {
      throw toTextError(error);
    }
  }

  executionEvidence(): ExecutionEvidence[] {
    return this.#native.executionEvidence();
  }
}

class GrammarCheckerHandle implements TextGrammarChecker {
  readonly #native: TextGrammarCheckerSpec;

  constructor(native: TextGrammarCheckerSpec) {
    this.#native = native;
  }

  async load(config: TextModelConfig): Promise<void> {
    assertNotLoaded(this.#native);
    assertModelConfig(config);
    try {
      await this.#native.load(toSpecModelConfig(config));
    } catch (error) {
      throw toTextError(error);
    }
  }

  isLoaded(): boolean {
    return this.#native.isLoaded();
  }

  async check(text: string): Promise<GrammarReport> {
    assertWellFormed(text, "text");
    let report: GrammarReportSpec;
    try {
      report = await this.#native.check(text);
    } catch (error) {
      throw toTextError(error);
    }
    return {
      sentences: report.sentences.map((sentence) => ({
        start: sentence.start,
        end: sentence.end,
        label: sentence.label,
        score: sentence.score,
        isProbability: sentence.isProbability,
        suggestions: sentence.suggestions.map((suggestion: GrammarSuggestionSpec) => ({
          source: suggestion.source,
          ruleId: suggestion.ruleId,
          start: suggestion.start,
          end: suggestion.end,
          message: suggestion.message,
        })),
      })),
    };
  }

  async unload(): Promise<void> {
    try {
      await this.#native.unload();
    } catch (error) {
      throw toTextError(error);
    }
  }

  executionEvidence(): ExecutionEvidence[] {
    return this.#native.executionEvidence();
  }
}

class OnnxTextFacade implements OnnxText {
  readonly #native: OnnxTextSpec;

  constructor(native: OnnxTextSpec) {
    this.#native = native;
  }

  availableComponents(): TextComponent[] {
    return this.#native.availableComponents();
  }

  capabilities(): ComponentCapability[] {
    return this.#native.capabilities();
  }

  createTokenizer(): TextTokenizer {
    return new TokenizerHandle(this.#native.createTokenizer());
  }

  createEncoder(): TextEncoder {
    return new EncoderHandle(this.#native.createEncoder());
  }

  createClassifier(): TextClassifier {
    return new ClassifierHandle(this.#native.createClassifier());
  }

  createNer(): TextNer {
    return new NerHandle(this.#native.createNer());
  }

  createPos(): TextPos {
    return new PosHandle(this.#native.createPos());
  }

  createSummarizer(): TextSummarizer {
    return new SummarizerHandle(this.#native.createSummarizer());
  }

  createCompleter(): TextCompleter {
    return new CompleterHandle(this.#native.createCompleter());
  }

  createLanguageDetector(): TextLanguageDetector {
    return new LanguageDetectorHandle(this.#native.createLanguageDetector());
  }

  createSpellChecker(): TextSpellChecker {
    return new SpellCheckerHandle(this.#native.createSpellChecker());
  }

  createSentenceSegmenter(): TextSentenceSegmenter {
    return new SentenceSegmenterHandle(this.#native.createSentenceSegmenter());
  }

  createReadabilityAnalyzer(): TextReadabilityAnalyzer {
    return new ReadabilityAnalyzerHandle(this.#native.createReadabilityAnalyzer());
  }

  createKeywordExtractor(): TextKeywordExtractor {
    return new KeywordExtractorHandle(this.#native.createKeywordExtractor());
  }

  createPunctuator(): TextPunctuator {
    return new PunctuatorHandle(this.#native.createPunctuator());
  }

  createReranker(): TextReranker {
    return new RerankerHandle(this.#native.createReranker());
  }

  createSemanticMatcher(): TextSemanticMatcher {
    return new SemanticMatcherHandle(this.#native.createSemanticMatcher());
  }

  createDependencyParser(): TextDependencyParser {
    return new DependencyParserHandle(this.#native.createDependencyParser());
  }

  createLemmatizer(): TextLemmatizer {
    return new LemmatizerHandle(this.#native.createLemmatizer());
  }

  createInflector(): TextInflector {
    return new InflectorHandle(this.#native.createInflector());
  }

  createRewriter(): TextRewriter {
    return new RewriterHandle(this.#native.createRewriter());
  }

  createCjkSpellChecker(): TextCjkSpellChecker {
    return new CjkSpellHandle(this.#native.createCjkSpellChecker());
  }

  createGrammarChecker(): TextGrammarChecker {
    return new GrammarCheckerHandle(this.#native.createGrammarChecker());
  }
}

let cached: OnnxTextFacade | undefined;

/**
 * The single entry point. The native object is created once per runtime and
 * reused; creating it is cheap but there is no reason to do it per call.
 */
export function getOnnxText(): OnnxText {
  if (cached == null) {
    cached = new OnnxTextFacade(NitroModules.createHybridObject<OnnxTextSpec>("OnnxText"));
  }
  return cached;
}
