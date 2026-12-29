// ------------------------------------------------------------------------------
// Nitro TypeScript specifications for @react-native-nitro-onnx/text.
//
// Contract (dev/P0-design.md §8): every data-returning method is async, the
// factory creates objects synchronously, and all numeric arrays cross the
// boundary as ArrayBuffer with a fixed dtype and shape. Stage 1 covers the
// tokenizer path only; the model tasks (encoder / classifier / ner / pos) and
// the dictionary-backed objects are added to this file as their stages land.
//
// Strings arrive already validated by the JS wrapper: the native side only
// re-checks UTF-8 legality, because a lone surrogate cannot survive the JSI
// string conversion (design §4.4, §19.3).
// ------------------------------------------------------------------------------

import type { HybridObject } from "react-native-nitro-modules";

/** Both platforms implement text objects in C++. */
export type TextPlatforms = { ios: "c++"; android: "c++" };

/**
 * Node-level placement verdict for one requested EP, inferred from the ORT
 * profiling trace. Mirrors the core `EpExecutionState` values as stable strings.
 * `cpu-only`/`ep-only`/`mixed` require every node to be attributed and the
 * partition to match that case; another non-CPU EP or an unattributed node falls
 * back to `operator-assignment-not-verified`.
 */
export type EvidenceState =
  | "cpu-only"
  | "ep-only"
  | "mixed"
  // reserved: not produced by the current build.
  | "unsupported"
  // reserved: not produced by the current build.
  | "execution-failed"
  | "operator-assignment-not-verified"
  | "not-collected";

/** Per-EP node-level execution evidence reported by `executionEvidence()`. */
export interface ExecutionEvidence {
  /** Canonical ONNX Runtime provider name, e.g. `"CoreMLExecutionProvider"`. */
  provider: string;
  /** Classified placement state for this provider. */
  state: EvidenceState;
  /** Node events in the trace, including nodes with no usable provider. 0 when no evidence was collected. */
  totalNodes: number;
  /** Nodes attributed to a specific provider (totalNodes minus unattributed nodes). 0 when no evidence was collected. */
  attributedNodes: number;
  /** Why the evidence is unavailable; empty when the state is a successful placement. */
  reason: string;
}

// ------------------------------------------------------------------------------
// Resource paths (design §7.1)
// ------------------------------------------------------------------------------

/**
 * Where a resource lives. `resource` resolves inside the app bundle without a
 * path, `bundle` is iOS-only, `asset` is Android-only, `absolute` is a real
 * filesystem path (needed when an EP wants a path rather than a buffer).
 */
export type ModelPathBase = "resource" | "bundle" | "asset" | "absolute";

export interface ModelPath {
  path: string;
  base: ModelPathBase;
  /**
   * Copy into a temporary file before use. Only for EPs that take a path, and
   * only when the base cannot be turned into one directly (design §7.2).
   */
  materialize?: boolean;
}

/** Single-sequence truncation; there is no pair input in P0 (design §6.1). */
export type Truncation = "none" | "longest";

/**
 * Pair truncation (P1-extend §3.2). `only_second` protects the query half;
 * `longest_first` alternates from the longer side and is opt-in.
 */
export type PairTruncation = "only_second" | "longest_first";

// ------------------------------------------------------------------------------
// Tokenizer
// ------------------------------------------------------------------------------

/**
 * Padding is fixed to the right side in P0, so the side never crosses the
 * boundary: nitrogen cannot express a single-literal struct field (it reads
 * `"right"` as either a string or a one-case enum), and a two-case union would
 * let an unsupported value reach C++. The public config keeps `side: "right"`
 * and the JS wrapper drops it after validating it.
 */
export interface NativePaddingConfig {
  /** Defaults to the tokenizer's own pad token; required only when padding happens. */
  tokenId?: number;
}

/**
 * Nitrogen rejects an inline union on an optional field, so it gets a name.
 * `auto` (P1-extend §3.1) passes the tokenizer's own type ids through; `zeros`
 * synthesises all-zero and is forbidden for pair tasks.
 */
export type TypeIdsMode = "none" | "zeros" | "auto";

/**
 * cppjieba reads dictionaries through `std::ifstream`, so these must resolve to
 * real files: `absolute` is used as-is, iOS `resource`/`bundle` resolve to the
 * bundle path, and an Android `asset` is copied into the app cache once and
 * reused (design §6.1, errata 32).
 */
export interface JiebaDictionary {
  dict: ModelPath;
  hmm: ModelPath;
  /** Optional user dictionary (word, freq, tag per line). */
  userDict?: ModelPath;
}

export interface TextTokenizerConfig {
  tokenizer: ModelPath;

  /** `none` rejects an over-long batch with INPUT_TOO_LONG (design §6.1). */
  truncation?: Truncation;
  /** Caps this tokenizer's own encode(); it knows nothing about model limits. */
  maxTokenLength?: number;

  padding: NativePaddingConfig;

  /**
   * Optional. Without it `segment()` segments with the packaged `dict-jieba`
   * unit; CONFIG_INVALID only when the build ships no bundle. An explicit value
   * always wins, so an app with its own dictionary is never second-guessed.
   */
  jieba?: JiebaDictionary;

  /** Defaults to true (applied by the JS wrapper, design §8.0). */
  addSpecialTokens?: boolean;
  /** `zeros` when the model's graph declares a token_type_ids input. */
  typeIds?: TypeIdsMode;
  /** Pair only; defaults to `only_second` (P1-extend §3.2). */
  pairTruncation?: PairTruncation;
}

export interface EncodeOptions {
  /** Also return the token strings; for debugging and golden tests only. */
  includeTokens?: boolean;
}

/**
 * All-padded layout (design §5). Every numeric buffer is sized
 * `batchSize * sequenceLength`, except `offsets` which is doubled for
 * start/end pairs and `lengths` which is one per row.
 */
export interface EncodedBatch {
  /** int32, [batchSize, sequenceLength] */
  inputIds: ArrayBuffer;
  /** uint8, [batchSize, sequenceLength] */
  attentionMask: ArrayBuffer;
  /** int32, [batchSize, sequenceLength]; present only when the config asked for it */
  typeIds?: ArrayBuffer;
  /** batchSize * sequenceLength entries; padding positions are "" */
  tokens?: string[];

  /** int32, [batchSize, sequenceLength, 2]; specials and padding are [-1, -1] */
  offsets: ArrayBuffer;
  /**
   * int32, [batchSize, sequenceLength]; -1 for specials, padding and prefixes.
   *
   * Real words are numbered from 0 on each row (dev/P1-extend.md §4.2), the same
   * convention `TokenIdBatch.wordIds` uses: the sentinel is -1, so 0 stays
   * available for the first word and this buffer feeds `extractEntitiesIds` /
   * `tagIds` without conversion. A 32-bit signed array holds -1, which is what
   * makes "no word" expressible without stealing a real index.
   */
  wordIds: ArrayBuffer;
  /** uint8, [batchSize, sequenceLength] */
  specialTokensMask: ArrayBuffer;
  /** int32, [batchSize]; real length including specials, excluding padding */
  lengths: ArrayBuffer;

  batchSize: number;
  sequenceLength: number;
}

/** The subset `decode` needs; a full EncodedBatch is also accepted. */
export interface DecodeInput {
  inputIds: ArrayBuffer;
  lengths: ArrayBuffer;
  batchSize: number;
  sequenceLength: number;
}

export interface DecodeOptions {
  /** Defaults to true; specials are recognized by the tokenizer's own ids. */
  skipSpecialTokens?: boolean;
}

export interface SegmentOptions {
  /** Jieba's HMM out-of-vocabulary discovery; defaults to true. */
  hmm?: boolean;
}

/** `tagset` is fixed to ictclas for `segment()` (design §8.1, §8.6). */
export type PosTagset = "ictclas" | "ud" | "penn";

export interface PosToken {
  /** Always equals `input.slice(start, end)` in UTF-16 units. */
  text: string;
  start: number;
  end: number;
  tag: string;
  tagset: PosTagset;
  score?: number;
}

export interface TextTokenizer extends HybridObject<TextPlatforms> {
  load(config: TextTokenizerConfig): Promise<void>;
  isLoaded(): boolean;
  encode(texts: string[], options?: EncodeOptions): Promise<EncodedBatch>;
  decode(batch: DecodeInput, options?: DecodeOptions): Promise<string[]>;
  /** Rejects FEATURE_UNAVAILABLE when the build has no JIEBA (design §8.0.1). */
  segment(texts: string[], options?: SegmentOptions): Promise<PosToken[][]>;
  unload(): Promise<void>;
}

// ------------------------------------------------------------------------------
// Language detection (design §8.9)
// ------------------------------------------------------------------------------

export interface LanguageDetectorConfig {
  /** A supervised fastText model such as `lid.176.ftz`. */
  model: ModelPath;
  /**
   * Extended grapheme clusters (visible characters), not code points and not
   * UTF-16 units. Defaults to 10; `0` disables the gate. `detect()` marks a
   * shorter input lowConfidence, `detectSentences()` skips the model for it.
   */
  minLength?: number;
}

export interface LanguageDetectionResult {
  /** BCP-47 primary subtag; `und` when the label is outside the map. */
  code: string;
  /** The model probability, untouched. */
  score: number;
  lowConfidence: boolean;
}

export interface LanguageDetectionResponse {
  results: LanguageDetectionResult[];
}

export interface DetectOptions {
  topK?: number;
}

/**
 * Why a sentence row holds what it holds. The three states exist because `null`
 * alone cannot carry the reason: a gate that skipped the model and a model that
 * returned no label are different facts (P2-gaps §7.3).
 */
export type SentenceLanguageStatus = "predicted" | "below-min-length" | "no-prediction";

/**
 * One row of a sentence-level run.
 *
 * `status` says whether the model ran; `language` holds the answer only when it
 * did. A run that produced no label reports `no-prediction`, while a label that
 * is merely outside the code map still travels as `und` with its score — so
 * "unknown language" and "no judgement" stay distinguishable.
 */
export interface SentenceLanguage {
  /** Always `text.slice(start, end)` of the input; the native side fills it. */
  text: string;
  start: number;
  end: number;
  status: SentenceLanguageStatus;
  language: string | null;
  /** The model probability for `language`; `null` exactly when `language` is. */
  confidence: number | null;
}

export interface SentenceDetectOptions {
  /**
   * Sentence-level override in extended grapheme clusters; `0` disables the
   * gate. Missing means the value from `load()` applies (default 10).
   */
  minLength?: number;
}

/** Component identity for the whole run, not per sentence (P2-gaps §7.0). */
export interface SentenceLanguageProvenance {
  /** SHA-256 of the model bytes that were loaded; never empty. */
  modelArtifactDigest: string;
  /** Effective gate, after the per-call override. */
  minLength: number;
  /** Rules used to count grapheme clusters, e.g. `unicode-18.0.0`. */
  graphemeRevision: string;
  /** Detector algorithm version, currently `lid-v1`. */
  algorithm: string;
}

export interface SentenceLanguageResult {
  sentences: SentenceLanguage[];
  provenance: SentenceLanguageProvenance;
}

export interface TextLanguageDetector extends HybridObject<TextPlatforms> {
  load(config: LanguageDetectorConfig): Promise<void>;
  isLoaded(): boolean;
  detect(text: string, options?: DetectOptions): Promise<LanguageDetectionResponse>;
  /**
   * Per-sentence detection over caller-supplied spans. Segmentation stays with
   * `TextSentenceSegmenter`, so this object never imports the tokenizer layer;
   * spans are validated here and INVALID_INPUT names the offending index.
   */
  detectSentences(
    text: string,
    segments: SentenceSpan[],
    options?: SentenceDetectOptions
  ): Promise<SentenceLanguageResult>;
  unload(): Promise<void>;
}

// ------------------------------------------------------------------------------
// Sentence segmentation (P1-E7)
// ------------------------------------------------------------------------------

/**
 * Native-side abbreviation source. The public facade takes
 * `'builtin' | 'off' | ModelPath` and maps a ModelPath to
 * `mode: 'custom'` + `table`, because nitrogen cannot express a union of
 * literals and an object in one optional field.
 */
export type AbbreviationsMode = "builtin" | "off" | "custom";

export interface SentenceSegmenterConfig {
  /** Primary BCP-47 tag; region/script are ignored by the table lookup. */
  language: string;
  /** Defaults to `builtin`; `custom` requires `table`. */
  mode?: AbbreviationsMode;
  /** Required when `mode` is `custom`; fully replaces the builtin table. */
  table?: ModelPath;
}

/** UTF-16 code-unit span, half-open; same contract as the tokenizer offsets. */
export interface SentenceSpan {
  start: number;
  end: number;
}

export interface TextSentenceSegmenter extends HybridObject<TextPlatforms> {
  load(config: SentenceSegmenterConfig): Promise<void>;
  isLoaded(): boolean;
  segment(texts: string[]): Promise<SentenceSpan[][]>;
  /**
   * Builtin table languages only (lowercase primary tags, v1: `["en"]`).
   * Constant information, so it is synchronous like `availableComponents()`.
   */
  availableBuiltinLanguages(): string[];
  unload(): Promise<void>;
}

// ------------------------------------------------------------------------------
// Spell checking (design §8.7)
// ------------------------------------------------------------------------------

export interface HunspellDictionary {
  /** Explicit pair: no filename inference, no automatic matching. */
  dic: ModelPath;
  aff: ModelPath;
}

export interface SpellCheckerConfig {
  /**
   * Omit to use the packaged `en_US` pair (`dict-spell-en`). Pass one or more
   * pairs to override it; an empty array is CONFIG_INVALID rather than "none",
   * because a filter that produces zero pairs is a bug the caller should see.
   */
  dictionaries?: HunspellDictionary[];
  /** BCP-47 primary tag used only to label results. */
  language: string;
  maxCandidates?: number;
}

export interface SpellCandidate {
  word: string;
  /** Damerau-Levenshtein distance over code points. */
  distance: number;
  score: number;
}

export interface CheckOptions {
  maxCandidates?: number;
}

export interface TextSpellChecker extends HybridObject<TextPlatforms> {
  load(config: SpellCheckerConfig): Promise<void>;
  isLoaded(): boolean;
  /** Word-level only: whitespace in the input is INVALID_INPUT. */
  check(text: string, options?: CheckOptions): Promise<SpellCandidate[]>;
  unload(): Promise<void>;
}

// ------------------------------------------------------------------------------
// Completion (design §8.8)
// ------------------------------------------------------------------------------

export type CompleterScorer = "frequency" | "ngram";

export interface NgramJiebaConfig {
  dict: ModelPath;
  hmm: ModelPath;
  userDict?: ModelPath;
}

export interface CompleterConfig {
  /** Dictionary file: `word [freq [tag]]` per line, blank lines and `#` ignored. */
  dictionary: ModelPath;
  /** Default candidate cap when `complete()` omits `limit`. */
  maxCandidates?: number;
  /** Context window the scorer may look back; P0 scores on the prefix alone. */
  contextWindow?: number;
  /** Defaults to `frequency`, which is exactly the P0 behaviour. */
  scorer?: CompleterScorer;
  /** Required when `scorer` is `ngram`; rejected otherwise. */
  ngram?: NgramConfig;
  /** Only `tokenization: 'jieba-word'` needs this; extra fields are rejected. */
  jieba?: NgramJiebaConfig;
}

export interface CompletionCandidate {
  /** The full entry, prefix included — never just the completion suffix. */
  text: string;
  /** Frequency normalised to [0, 1]; ties fall back to dictionary order. */
  score: number;
  /** Raw n-gram log10 score; absent for candidates n-gram cannot tokenize. */
  lmScore?: number;
}

export interface CompleteOptions {
  /** 0 returns [] without consulting the trie or the n-gram model. */
  limit?: number;
  /** Left context for the n-gram scorer; rejected under `scorer: 'frequency'`. */
  context?: string;
}

export interface TextCompleter extends HybridObject<TextPlatforms> {
  load(config: CompleterConfig): Promise<void>;
  isLoaded(): boolean;
  /** Empty prefix is legal and yields the most frequent entries. */
  complete(prefix: string, options?: CompleteOptions): Promise<CompletionCandidate[]>;
  unload(): Promise<void>;
}

// ------------------------------------------------------------------------------
// Model tasks (design §6.2, §8.2, §8.3)
//
// The discriminated union that §6.2.2 shows for callers is enforced in the TS
// facade, not here: nitrogen cannot express "this field is required only for
// this task", so the boundary struct is flat and every task-specific field is
// optional. Native re-validates the whole contract against the model metadata
// (design §6.4) and rejects a mismatching combination instead of guessing.
// ------------------------------------------------------------------------------

export type TextTask = "embedding" | "classification" | "ner" | "pos" | "rerank" | "nli";

export type PremiseSide = "first" | "second";

export type PoolingKind = "cls" | "mean" | "max" | "none";

export type ActivationKind = "none" | "softmax" | "sigmoid";

/**
 * Score transform for `task: "rerank"` (P1-extend §3.4). Required there, illegal
 * elsewhere: `C == 1` takes `logit` / `sigmoid`, `C == 2` takes `softmax1`.
 */
export type ScoreMode = "logit" | "sigmoid" | "softmax1";

export type ModelDType = "float32" | "float16" | "int8" | "int32" | "int64";

export type NerLabelScheme = "bio" | "bioes";

/** `ictclas` belongs to tokenizer `segment()`; a POS model speaks one of these. */
export type PosScheme = "ud" | "penn";

/** Tensor names the graph expects, in the model's own spelling. */
export interface ModelInputs {
  inputIds: string;
  attentionMask?: string;
  /** Present only for graphs that declare a token_type_ids input. */
  typeIds?: string;
}

/**
 * Output names per task (design §6.5). Which field is legal depends on `task`
 * and, for `embedding`, on `pooling`; the native load-time check is the source
 * of truth.
 */
export interface ModelOutputs {
  /** `[B, S, H]`, the token-level hidden state. */
  tokenEmbeddings?: string;
  /** `[B, H]`, a sentence vector the model already produced. */
  pooledEmbedding?: string;
  /** `[B, C]` for classification, `[B, S, C]` for ner / pos. */
  logits?: string;
}

/**
 * Optional asymmetric prefixes for retrieval models (e5, bge, ...).
 *
 * `common` is `default` in the design: `default` is a C++ keyword, so it cannot
 * be a field name in the generated header. The facade keeps the public spelling.
 */
export interface ModelPrefix {
  common?: string;
  query?: string;
  passage?: string;
}

/**
 * `Record<string, dtype>` is not expressible in nitrogen, so the override
 * travels as parallel arrays and the facade flattens the object into them.
 */
export interface DtypeOverrideEntry {
  name: string;
  dtype: ModelDType;
}

/** A provider option forwarded verbatim to ONNX Runtime, e.g. QNN's "backend_path". */
export interface ProviderOption {
  key: string;
  value: string;
}

/**
 * Preference order, first entry wins. CPU is appended last when the list does
 * not name it, so an unavailable accelerator degrades instead of failing.
 * XNNPACK is dropped for text models: on Transformer/quantized text graphs its
 * only claimed nodes are attention Softmax, and that path segfaults on the
 * real BERT-NER (see P3-end §6.3). Other providers pass through unchanged.
 */
export interface EpPreference {
  name: string;
  /**
   * Whether the EP must successfully append to the session; otherwise load
   * fails with ProviderUnavailable. The text guard strips XNNPACK entries
   * before they reach core, so `required: true` on a stripped XNNPACK entry
   * is not honored — the session falls back to CPU by design.
   */
  required?: boolean;
  options?: ProviderOption[];
}

export interface TextModelConfig {
  task: TextTask;

  /**
   * The model task owns its tokenizer; there is no shared tokenizer object.
   * Absent when the build has no tokenizer component: the callers then drive
   * the task through `*Ids()` with their own ids.
   */
  tokenizer?: TextTokenizerConfig;
  model: ModelPath;
  inputs: ModelInputs;
  outputs: ModelOutputs;

  /** Required for `embedding`, ignored by the other tasks (design §6.5). */
  pooling?: PoolingKind;
  /** Embedding only; defaults to true. */
  normalize?: boolean;
  /** Embedding only. */
  prefix?: ModelPrefix;

  /** Classification optional (empty label = numeric id only); ner / pos required. */
  id2label?: string[];
  labelScheme?: NerLabelScheme;
  tagset?: PosScheme;

  /** Classification only; defaults to `softmax` (design §6.2). */
  activation?: ActivationKind;

  /** Required for `task: "rerank"`, illegal for every other task (§3.4). */
  scoreMode?: ScoreMode;

  /**
   * `task: "nli"` only, illegal elsewhere: which side of the pair the reference
   * (the premise) goes on. Defaults to `first`. The direction matters because
   * the answer is judged in both orders, and a policy that protects "the
   * second slot" would protect the answer in one direction and the reference
   * in the other (§8.6).
   */
  premiseSide?: PremiseSide;

  /** Required when `dynamicSequence` is true (design §6.2.1). */
  maxSequenceLength?: number;
  maxBatchSize: number;
  /** Model-level cap; may be stricter than the tokenizer's own truncation. */
  truncation?: Truncation;

  dynamicBatch: boolean;
  dynamicSequence: boolean;

  dtypeOverride?: DtypeOverrideEntry[];

  /**
   * Ordered EP preferences. When supplied (non-empty) this list wins over the
   * `provider` shorthand; the shorthand applies only when this list is absent
   * or explicitly empty. CPU is appended last when the list does not name it.
   */
  executionProviders?: EpPreference[];
  /** Shorthand for a single execution provider, e.g. "coreml" or "qnn". */
  provider?: string;

  /**
   * Intra-op thread count for the session. Absent or 0 keeps the ONNX Runtime
   * default; negative and fractional values are rejected at load.
   */
  intraOpThreads?: number;
  /** Inter-op thread count for the session. Same rules as `intraOpThreads`. */
  interOpThreads?: number;

  /**
   * Optional ONNX Runtime profiling trace prefix. Absent or empty keeps
   * profiling off; when set, node-level execution evidence can be read back.
   */
  profilingFilePrefix?: string;
}

/** Query / passage marker for prefix selection (design §8.2). Nitrogen cannot
 * take an inline union in a struct field, so the marker has its own type. */
export type TextPrefixKind = "query" | "passage";

export interface EncodeKindOptions {
  kind?: TextPrefixKind;
}

export interface SimilarityOptions {
  kindA?: TextPrefixKind;
  kindB?: TextPrefixKind;
}

/** float32, `[count, dimension]`, already normalized when `normalize` is true. */
export interface EmbeddingResult {
  data: ArrayBuffer;
  count: number;
  dimension: number;
}

/**
 * Pre-tokenised input for a build without the tokenizer component (`*Ids()`),
 * or for a host that wants to keep tokenisation outside the module.
 * `ids` rows must all be the same length: the caller pads, not the module.
 * `wordIds` is required for ner / pos: subwords of one word share its index,
 * `-1` means "no word" (specials, padding), real words are numbered from 0 -
 * the same convention `TextTokenizer.encode().wordIds` reports. See the note
 * there for why the sentinel is not 0.
 */
export interface TokenIdBatch {
  /** int32 [batch, sequence] */
  ids: number[][];
  /** 0/1 [batch, sequence]; absent means all ones */
  attentionMask?: number[][];
  /** [batch, sequence]; ner / pos only, `-1` marks a special or padding position */
  wordIds?: number[][];
  /** int32 [batch, sequence, 2] UTF-16 offsets; ner / pos only */
  offsets?: ArrayBuffer;
  /** Original text per row; ner / pos only, results are slices of it */
  texts?: string[];
}

export interface TextEncoder extends HybridObject<TextPlatforms> {
  load(config: TextModelConfig): Promise<void>;
  isLoaded(): boolean;
  encode(texts: string[], options?: EncodeKindOptions): Promise<EmbeddingResult>;
  /** Ids entry point; rejects UNSUPPORTED_TASK when the tokenizer is compiled in. */
  encodeIds(batch: TokenIdBatch, options?: EncodeKindOptions): Promise<EmbeddingResult>;
  /** One session run for both texts, never two (design §8.2). */
  similarity(a: string, b: string, options?: SimilarityOptions): Promise<number>;
  /**
   * Node-level execution evidence per requested EP. Ends profiling first
   * (idempotent), then reads the trace back. Not-collected when profiling was
   * disabled; distinct from endpoint attribution.
   */
  executionEvidence(): ExecutionEvidence[];
  unload(): Promise<void>;
}

export interface ClassificationLabel {
  id: number;
  /** Empty when the model was loaded without `id2label`. */
  label: string;
  /** Probability when `isProbability`, otherwise the raw logit. */
  score: number;
}

export interface ClassificationResult {
  labels: ClassificationLabel[];
  isProbability: boolean;
}

export interface ClassifyOptions {
  topK?: number;
  /** Return every one of the C labels instead of the top K. */
  all?: boolean;
}

export interface TextClassifier extends HybridObject<TextPlatforms> {
  load(config: TextModelConfig): Promise<void>;
  isLoaded(): boolean;
  classify(texts: string[], options?: ClassifyOptions): Promise<ClassificationResult[]>;
  /** Ids entry point; rejects UNSUPPORTED_TASK when the tokenizer is compiled in. */
  classifyIds(batch: TokenIdBatch, options?: ClassifyOptions): Promise<ClassificationResult[]>;
  /** Node-level per-EP execution evidence; finishes profiling first. */
  executionEvidence(): ExecutionEvidence[];
  unload(): Promise<void>;
}

export type NerAggregation = "simple" | "first" | "max";

export interface NerOptions {
  /** How one word's subword logits are merged before argmax (design §8.4). */
  aggregation?: NerAggregation;
}

/** One entity; `text === input.slice(start, end)` in UTF-16 units. */
export interface EntityResult {
  label: string;
  text: string;
  start: number;
  end: number;
  score: number;
}

export interface TextNer extends HybridObject<TextPlatforms> {
  load(config: TextModelConfig): Promise<void>;
  isLoaded(): boolean;
  extractEntities(texts: string[], options?: NerOptions): Promise<EntityResult[][]>;
  /**
   * Ids entry point; rejects UNSUPPORTED_TASK when the tokenizer is compiled in.
   * The JS layer validates the batch first, so a malformed batch still answers
   * INVALID_INPUT about fields the call would never reach.
   */
  extractEntitiesIds(batch: TokenIdBatch, options?: NerOptions): Promise<EntityResult[][]>;
  /** Node-level per-EP execution evidence; finishes profiling first. */
  executionEvidence(): ExecutionEvidence[];
  unload(): Promise<void>;
}

export interface SummarizerConfig {
  /** Defaults to 3. */
  maxSentences?: number;
  /** UTF-16 code unit budget; 0 or absent means unlimited. */
  maxLength?: number;
}

export interface SummaryOptions {
  /** Overrides the value from load(). */
  maxSentences?: number;
  maxLength?: number;
}

/** One extracted sentence; `text === input.slice(start, end)` in UTF-16 units. */
export interface SummarySentence {
  text: string;
  /** Normalised TextRank score, the best sentence is 1.0. */
  score: number;
  start: number;
  end: number;
}

export interface SummaryResult {
  sentences: SummarySentence[];
}

export interface TextSummarizer extends HybridObject<TextPlatforms> {
  load(config: SummarizerConfig): Promise<void>;
  isLoaded(): boolean;
  summarize(text: string, options?: SummaryOptions): Promise<SummaryResult>;
  unload(): Promise<void>;
}

export interface TextPos extends HybridObject<TextPlatforms> {
  load(config: TextModelConfig): Promise<void>;
  isLoaded(): boolean;
  /** Word-level only: subword results are never returned (design §8.6). */
  tag(texts: string[]): Promise<PosToken[][]>;
  /**
   * Ids entry point; rejects UNSUPPORTED_TASK when the tokenizer is compiled in.
   * The JS layer validates the batch first, so a malformed batch still answers
   * INVALID_INPUT about fields the call would never reach.
   */
  tagIds(batch: TokenIdBatch): Promise<PosToken[][]>;
  /** Node-level per-EP execution evidence; finishes profiling first. */
  executionEvidence(): ExecutionEvidence[];
  unload(): Promise<void>;
}

// ------------------------------------------------------------------------------
// Readability (P1-E8)
// ------------------------------------------------------------------------------

export type ReadabilityLanguage = "en" | "zh" | "auto";
export type ReadabilityWordSegmentation = "none" | "jieba";
export type ReadabilityUnit = "characters" | "words" | "sentences" | "score" | "grade" | "syllables";

/** `value === null` means not applicable for this language / mode; 0 is a value. */
export interface ReadabilityMetric {
  value: number | null;
  unit: ReadabilityUnit;
}

export interface ReadabilityConfig {
  language: ReadabilityLanguage;
  /** Defaults to `none`. `en` only allows `none`. */
  wordSegmentation?: ReadabilityWordSegmentation;
  /**
   * Optional; defaults to the packaged `dict-jieba` unit. Required only when
   * wordSegmentation is `jieba` and the build carries no bundle.
   */
  jieba?: JiebaDictionary;
  /** Optional rule-backed dictionary; absent means the builtin rule counter. */
  syllableDictionary?: ModelPath;
  /** Required when language is `auto`; read through the FASTTEXT component. */
  lid?: ModelPath;
}

export interface ReadabilityReport {
  metrics: Record<string, ReadabilityMetric>;
}

export interface TextReadabilityAnalyzer extends HybridObject<TextPlatforms> {
  load(config: ReadabilityConfig): Promise<void>;
  isLoaded(): boolean;
  analyze(text: string): Promise<ReadabilityReport>;
  unload(): Promise<void>;
}

// ------------------------------------------------------------------------------
// Keyword extraction (P1 §5.5)
// ------------------------------------------------------------------------------

export type KeywordSource = "textrank" | "tf-idf";

export interface Keyword {
  keyword: string;
  /** Normalised within this call; not a probability, not comparable across calls. */
  score: number;
  /** UTF-16 half-open span of one v1 candidate. */
  start: number;
  end: number;
  frequency: number;
  source: KeywordSource;
}

export interface KeywordConfig {
  /** Optional; reserved for language-aware stopword defaults. */
  language?: string;
  /** 10 by default; 0 short-circuits to [] before the TEXTRANK check. */
  topK?: number;
  /** Optional UTF-8 list, one term per line; replaces the builtin table. */
  stopwords?: ModelPath;
}

export interface TextKeywordExtractor extends HybridObject<TextPlatforms> {
  load(config: KeywordConfig): Promise<void>;
  isLoaded(): boolean;
  extract(text: string): Promise<Keyword[]>;
  extractMany(documents: string[]): Promise<Keyword[][]>;
  unload(): Promise<void>;
}

// ------------------------------------------------------------------------------
// Punctuation restoration (P1 §5.2, §3.9)
// ------------------------------------------------------------------------------

/** Insertion only: the original characters never move or change. */
export interface PunctuationEdit {
  /** UTF-16 code unit index in the original text, on a grapheme cluster boundary. */
  position: number;
  text: string;
  /** Contract label (none / comma / period / question / exclamation); WordPiece variant only. */
  label?: string;
}

export interface PunctuationResult {
  /** `restore(text, edits)` applied — assembled with the same frozen merge rule. */
  text: string;
  /** Ascending by position; same position in generation order. */
  edits: PunctuationEdit[];
}

export interface PunctuatorOutputs {
  /**
   * `[B, T, C]`. The WordPiece DistilBERT variant carries five raw classes that
   * remap through `labelMap` onto the frozen 5-label contract
   * (0 none / 1 comma / 2 period / 3 question / 4 exclamation); the legacy
   * char-level CT-Transformer variant keeps four labels.
   */
  logits: string;
}

export interface PunctuatorConfig {
  model: ModelPath;
  /**
   * Legacy char-level variant: single code-point vocabulary, must come from the
   * same export as the model. Absent for the WordPiece variant, which uses
   * `tokenizer` instead.
   */
  vocab?: ModelPath;
  /** WordPiece variant: tokenizer.json, subword-packed per real word. */
  tokenizer?: TextTokenizerConfig;
  /** Every text input the graph declares; `inputIds` is required. */
  inputs: ModelInputs;
  outputs: PunctuatorOutputs;

  /**
   * Required for the WordPiece variant: raw checkpoint class -> frozen contract
   * label id, five entries in 0..4. Raw order for `ldenoue/distilbert-punctuator`
   * is `[3, 4, 1, 0, 2]` (QUESTIONMARK / EXLAMATIONMARK / COMMA / O / PERIOD).
   */
  labelMap?: number[];
  /** WordPiece variant only: subword aggregation; defaults to `first`. */
  aggregation?: NerAggregation;

  /**
   * Word boundaries come from cppjieba on the legacy char-level variant.
   * Optional: defaults to the packaged `dict-jieba` unit; pass it to override
   * that with your own dictionaries.
   */
  jieba?: JiebaDictionary;
  /** Chunk budget in code points; 480 by default, must be positive. */
  maxChars?: number;

  /** Ordered EP preferences; the list wins over the `provider` shorthand, which applies only when the list is absent or empty. */
  executionProviders?: EpPreference[];
  /** Shorthand for a single execution provider, e.g. "coreml" or "qnn". */
  provider?: string;

  /**
   * Intra-op thread count for the session. Absent or 0 keeps the ONNX Runtime
   * default; negative and fractional values are rejected at load.
   */
  intraOpThreads?: number;
  /** Inter-op thread count for the session. Same rules as `intraOpThreads`. */
  interOpThreads?: number;

  /**
   * Optional ONNX Runtime profiling trace prefix. Absent or empty keeps
   * profiling off; when set, node-level execution evidence can be read back.
   */
  profilingFilePrefix?: string;
}

export interface TextPunctuator extends HybridObject<TextPlatforms> {
  load(config: PunctuatorConfig): Promise<void>;
  isLoaded(): boolean;
  restore(text: string): Promise<PunctuationResult>;
  /** Node-level per-EP execution evidence; finishes profiling first. */
  executionEvidence(): ExecutionEvidence[];
  unload(): Promise<void>;
}

// ------------------------------------------------------------------------------
// Cross-encoder rerank (P1 §5.11, §3.4)
// ------------------------------------------------------------------------------

export interface RankedDocument {
  /** Original `documents` index, never the position inside a chunk. */
  index: number;
  score: number;
  /** `scoreMode !== 'logit'`; describes the scale only, not cross-model comparability. */
  isProbability: boolean;
}

export interface RerankOptions {
  /** Absent returns every document; 0 short-circuits to [] before any inference. */
  topK?: number;
}

export interface TextReranker extends HybridObject<TextPlatforms> {
  load(config: TextModelConfig): Promise<void>;
  isLoaded(): boolean;
  /** Chunks by maxBatchSize internally; BATCH_TOO_LARGE never leaves this method. */
  rerank(query: string, documents: string[], options?: RerankOptions): Promise<RankedDocument[]>;
  /** Node-level per-EP execution evidence; finishes profiling first. */
  executionEvidence(): ExecutionEvidence[];
  unload(): Promise<void>;
}

// ------------------------------------------------------------------------------
// Semantic matching (P2 §8.3–§8.6)
// ------------------------------------------------------------------------------
//
// `match()` runs NLI on every (reference, answer) pair in both directions. The
// number below is not a calibrated probability and the label is not a model
// output: the label is computed from the NLI result and the caller's
// thresholds, so a log line saying "the model judged these equivalent" is
// always wrong.

export type MatchLabel = "equivalent" | "partial" | "contradiction" | "unrelated";

/** Where the triple in force came from; a triple is never assembled from two layers. */
export type MatchThresholdSource = "call" | "catalog" | "builtin";

/** Stated in semantic roles, never in tokenizer positions (§8.6). */
export type PairTruncationPolicy = "truncate-answer" | "truncate-longest" | "error";

export interface MatchThresholds {
  /** `[0, 1]`; 0 turns the gate into "always", 1 into "almost never". */
  contradiction: number;
  /** Must satisfy `partial <= equivalent`, else `partial` is unreachable. */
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

/** One reference's aggregate; `entailment = min(forward, backward)`. */
export interface ReferenceJudgement {
  index: number;
  entailment: number;
  /** `max` of the two directions' contradiction, taken from *this* reference. */
  contradiction: number;
  /** Identical to `entailment`; kept so this reads the same as the top-level score. */
  score: number;
  /** What happened to this reference's pair only, not the whole call. */
  truncation: MatchTruncation;
}

export interface MatchProvenance {
  /**
   * Empty when this build has no model catalog: the field exists so a result
   * can be reproduced later, and a made-up id would defeat that.
   */
  catalogId: string;
  catalogEntryDigest: string;
  catalogEntryDigestVersion: number;
  /**
   * SHA-256 of the NLI artifact's own bytes, the same buffer the session parsed.
   * Single file only: a model whose weights live in external data is refused at
   * `load()`, because a digest of one file cannot identify an artifact whose
   * initializers sit in others.
   */
  nliArtifactDigest: string;
  tokenizerDigest: string;
}

export interface SemanticMatchResult {
  label: MatchLabel;
  score: number;
  /** Result-shape version, not a model name. */
  algorithm: string;
  thresholds: EffectiveMatchThresholds;
  /** Summary: true when any reference was truncated. Details are per reference. */
  truncation: MatchTruncation;
  truncationPolicy: PairTruncationPolicy;
  /**
   * Absent when nothing was judged (blank answer): the bridge has no `null` for
   * struct fields, and 0 would claim the first reference was the best match.
   */
  bestReferenceIndex?: number;
  perReference: ReferenceJudgement[];
  provenance: MatchProvenance;
}

export interface SemanticMatcherConfig {
  /** Mutually exclusive candidate answers; at least one, none blank. */
  references: string[];
  nli: TextModelConfig;
  /** Either absent (three layers pick) or complete; per-field overrides are refused. */
  thresholds?: MatchThresholds;
  /** Defaults to `truncate-answer`. */
  truncationPolicy?: PairTruncationPolicy;
}

export interface TextSemanticMatcher extends HybridObject<TextPlatforms> {
  load(config: SemanticMatcherConfig): Promise<void>;
  isLoaded(): boolean;
  /** Same rules as `load()`: empty or blank entries are CONFIG_INVALID. */
  setReferences(references: string[]): Promise<void>;
  match(answer: string): Promise<SemanticMatchResult>;
  /** Node-level per-EP execution evidence; finishes profiling first. */
  executionEvidence(): ExecutionEvidence[];
  unload(): Promise<void>;
}

// ------------------------------------------------------------------------------
// Dependency parsing (P1 §5.4)
// ------------------------------------------------------------------------------

export interface DependencyParserConfig {
  /** v1 accepts only `en`; any other value fails load with CONFIG_INVALID. */
  language?: string;
  model: ModelPath;
  /** Word-level tokenizer the model was exported with; no re-segmentation. */
  tokenizer: ModelPath;
  /** `vocabs.json` carrying `rel_vocab` and `pos_vocab`. */
  labels: ModelPath;
  /** Word cap per sentence; default 512, exceeding it is INPUT_TOO_LONG. */
  maxTokens?: number;
  /** Sentences per run; default 8, `BATCH_TOO_LARGE` never leaves `parse()`. */
  maxBatchSize?: number;

  /** Ordered EP preferences; the list wins over the `provider` shorthand, which applies only when the list is absent or empty. */
  executionProviders?: EpPreference[];
  /** Shorthand for a single execution provider, e.g. "coreml" or "qnn". */
  provider?: string;

  /**
   * Intra-op thread count for the session. Absent or 0 keeps the ONNX Runtime
   * default; negative and fractional values are rejected at load.
   */
  intraOpThreads?: number;
  /** Inter-op thread count for the session. Same rules as `intraOpThreads`. */
  interOpThreads?: number;

  /**
   * Optional ONNX Runtime profiling trace prefix. Absent or empty keeps
   * profiling off; when set, node-level execution evidence can be read back.
   */
  profilingFilePrefix?: string;
}

export interface DependencyToken {
  /** 1-based inside the sentence. */
  index: number;
  text: string;
  /** UTF-16 half-open span in the original input; slicing yields `text`. */
  start: number;
  end: number;
  /** 0 = ROOT, otherwise a 1-based index inside the same sentence. */
  head: number;
  /** UD v2 relation; the label resource is indexed directly, no mapping. */
  deprel: string;
  /** `null` when the graph has no UPOS head; never an empty string. */
  upos?: string;
}

export interface DependencyTree {
  /** Sentence span in the original input, UTF-16 code units. */
  start: number;
  end: number;
  tokens: DependencyToken[];
}

export interface TextDependencyParser extends HybridObject<TextPlatforms> {
  load(config: DependencyParserConfig): Promise<void>;
  isLoaded(): boolean;
  /** Outer index = input, inner index = sentence; sentences without a node produce no tree. */
  parse(texts: string[]): Promise<DependencyTree[][]>;
  /** Node-level per-EP execution evidence; finishes profiling first. */
  executionEvidence(): ExecutionEvidence[];
  unload(): Promise<void>;
}

// ------------------------------------------------------------------------------
// Lemmatization (P1 §5.3)
// ------------------------------------------------------------------------------

/** `dict` beats `rule`; `identity` keeps the surface form unchanged. */
export type LemmaSource = "dict" | "rule" | "identity";

export interface LemmaToken {
  /** Word-splitter token; punctuation and whitespace never produce one. */
  text: string;
  lemma: string;
  /** UTF-16 half-open span in the original string; slicing yields `text`. */
  start: number;
  end: number;
  source: LemmaSource;
}

export interface LemmatizerConfig {
  /** v1 only supports `en`; anything else is LANGUAGE_UNAVAILABLE at load. */
  language: string;
  /** UTF-8 `word<TAB>lemma` list; irregular forms are ordinary entries. */
  dictionary: ModelPath;
}

/**
 * Identity of the loaded dictionary and of the normalization that produced its
 * keys (P2-gaps §9.4). Lemmas from two devices are comparable only when
 * `indexRevision` agrees: a different mapping table or a different file can
 * change a lemma without changing anything else in the payload.
 */
export interface LexiconIndexInfo {
  /**
   * Always `"nfc-then-lower"` in this version. Typed as `string`, not as the
   * literal union: nitrogen cannot tell a one-member union apart from a string
   * and refuses to guess. The value still comes from native code, so a future
   * ordering shows up as a different string rather than as the same identity.
   */
  normalizationOrder: string;
  unicodeVersion: string;
  /** SHA-256 over the simple lowercase mapping table; 64 hex characters. */
  lowercaseMappingDigest: string;
  /**
   * SHA-256 of the dictionary bytes; 64 hex characters. Reordering lines changes
   * it. The inflector folds its headword list in here, so a table-only build and a
   * table-plus-list build cannot claim the same identity.
   */
  dictionaryDigest: string;
  /** First 16 hex characters over the four fields above. */
  indexRevision: string;
  /**
   * Whether a word list is part of this identity, beyond the primary table.
   *
   * The inflector answers from `dict/en/paradigm.bin` and, when the bundle ships
   * it, the headword list the tie-break consults. A host whose bundle was built
   * without that unit still loads - the list is data, not a required input - and
   * this field is the difference between "table only" and "table + list".
   * `false` is therefore a statement about the data in use, not a warning.
   *
   * The lemmatizer reports `true` whenever it has an identity at all: its
   * dictionary is the word list, and `indexInfo()` is null before a load.
   *
   * `indexRevision` already covers this: a build with the list and one without
   * fold different digests, so the revision differs. The field exists so a caller
   * does not have to re-derive that from `dictionaryDigest`.
   */
  headwordList: boolean;
}

export interface TextLemmatizer extends HybridObject<TextPlatforms> {
  load(config: LemmatizerConfig): Promise<void>;
  isLoaded(): boolean;
  /**
   * `null` when no dictionary has been loaded successfully - not "the dictionary
   * is empty": an empty file loads, and then this returns a real digest.
   */
  indexInfo(): LexiconIndexInfo | null;
  lemmatize(text: string): Promise<LemmaToken[]>;
  unload(): Promise<void>;
}

// ------------------------------------------------------------------------------
// Morphology (P2-gaps §9, G6)
// ------------------------------------------------------------------------------

/** Which path produced a reading: provenance, not a confidence ranking (§9.1). */
export type MorphSource = "dict" | "rule";

/**
 * UD v2 UPOS. No `_` and no catch-all beyond `X`: an unanalysable word returns
 * zero analyses, so "I could not decide" never has to masquerade as a label.
 */
export type UdUpos =
  | "ADJ"
  | "ADP"
  | "ADV"
  | "AUX"
  | "CCONJ"
  | "DET"
  | "INTJ"
  | "NOUN"
  | "NUM"
  | "PART"
  | "PRON"
  | "PROPN"
  | "PUNCT"
  | "SCONJ"
  | "SYM"
  | "VERB"
  | "X";

/**
 * The UdFeature subset this package speaks (§9.2): the common features, not the
 * full UD FEATS inventory. An explicit struct rather than `Record<UdFeature,
 * string>` because a keyed map with a union key loses the "absent vs present but
 * empty" distinction: absent means the feature does not apply, `""` means it
 * applies with no value. Values are canonical UD spellings (`"Past"`,
 * `"Nom,Acc"`); the JS wrapper normalises input casing and multi-value order.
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
  upos: UdUpos;
  /** Only what this reading fixes; `{}` for an uninflected base form. */
  features: UdFeatures;
  source: MorphSource;
}

export interface MorphToken {
  /** Word-splitter token; punctuation and whitespace never produce one. */
  text: string;
  /** UTF-16 half-open span in the original string; slicing yields `text`. */
  start: number;
  end: number;
  /**
   * Zero or more readings. Empty means "not recognised", not "no inflection":
   * a synthetic `upos: "X"` would turn "I do not know" into an assertion, and
   * downstream grading is worse for it (§9.1).
   */
  analyses: MorphAnalysis[];
}

/** One form in a paradigm: the surface plus the features its slot fills. */
export interface ParadigmForm {
  form: string;
  features: UdFeatures;
  source: MorphSource;
}

/**
 * The inflection table of one lemma under one POS.
 *
 * `basis` is the existence claim, `source` per form is the provenance: a lemma
 * can be backed by the table under NOUN and only derivable under VERB, and inside
 * one entry the stored slots keep `dict` while the regular ones say `rule`.
 */
export interface ParadigmEntry {
  pos: UdUpos;
  /**
   * `dict` the table records this lemma under this POS; `rule` the rules can fill
   * every slot but nothing says the string is a word of that class.
   */
  basis: MorphSource;
  /** Base form first, then the POS's slots in a fixed order. */
  forms: ParadigmForm[];
}

export interface InflectorConfig {
  /**
   * v1 only supports `en`. An unsupported language fails with
   * LANGUAGE_UNAVAILABLE, not CONFIG_INVALID: the value is well-formed, the
   * package simply declares no data for it.
   */
  language?: string;
  /** Defaults to the packaged `dict/en/paradigm.bin`. */
  paradigm?: ModelPath;
}

/*
 * The headword list (`dict/en/en_US.dic`, unit `dict-spell-en`) has no key in this
 * config on purpose: it is read from the bundle whenever the bundle declares the
 * unit, and it is not an input. A packaged build whose list is unusable fails
 * `load()` instead of analyzing without it, because the list changes which of two
 * readings wins and nothing in the identity would say the answers changed. A build
 * that ships no bundle - the desktop test host - analyzes without the list, and
 * `indexInfo().dictionaryDigest` is then the table-only combination.
 */

export interface TextInflector extends HybridObject<TextPlatforms> {
  load(config: InflectorConfig): Promise<void>;
  isLoaded(): boolean;
  /**
   * Identity of the paradigm table and of the normalisation that produced its
   * keys; `null` until a table loads. Same shape as the lemmatizer's, because
   * two devices must compare the same four fields before comparing lemmas.
   */
  indexInfo(): LexiconIndexInfo | null;
  analyze(text: string): Promise<MorphToken[]>;
  /**
   * Forms for one lemma. Requests name a slot through a feature combination;
   * combinations that name no English slot throw FEATURE_UNAVAILABLE.
   *
   * English ships no lexicon, so a lemma cannot be checked for existence:
   * LEMMA_NOT_FOUND is never raised here - an unknown ASCII word is inflected by
   * the regular rules. Input that is not a word at all (empty, digits, non-ASCII,
   * a leading or trailing hyphen) is CONFIG_INVALID.
   */
  generate(lemma: string, features: UdFeatures): Promise<string[]>;
  /**
   * Whole table for one lemma, one entry per POS (NOUN, VERB, ADJ).
   *
   * Queried by lemma, not by surface: `paradigm("better")` is empty because the
   * table assigns "better" as the comparative of `good` and never claims it as a
   * lemma of its own. Input that is not a word at all (empty, digits, non-ASCII)
   * is CONFIG_INVALID, the same check as `generate()`.
   *
   * Merged per slot: a stored form wins for its slot, and the slots the table
   * leaves alone are filled by the rules, so every entry agrees with
   * `generate(lemma, ...)` for the same slot. Adjectives are reported only when
   * the table has them: comparative rules need syllable and stress information
   * the spelling does not carry.
   */
  paradigm(lemma: string): Promise<ParadigmEntry[]>;
  unload(): Promise<void>;
}

// ------------------------------------------------------------------------------
// Rewriting (P2.3: seq2seq, GEC profile)
// ------------------------------------------------------------------------------

/**
 * The three ids the decode loop is built around, from the model catalog's
 * `specialTokens`. `decoderStart` is the dangerous one: a wrong id does not
 * crash, it generates a different sentence.
 */
export interface Seq2SeqSpecialTokens {
  decoderStart: number;
  eos: number;
  pad: number;
}

export interface RewriteConfig {
  /** Encoder graph: `input_ids`, `attention_mask` in, hidden states out. */
  encoder: ModelPath;
  /** Decoder graph, no past: `decoder_input_ids`, `encoder_hidden_states` in. */
  decoder: ModelPath;
  /** The artifact's own `tokenizer.json`; a tokenizer from another checkpoint drifts silently. */
  tokenizer: ModelPath;
  specialTokens: Seq2SeqSpecialTokens;
  /** Vocabulary the catalog declares. A graph that returns another width is refused. */
  vocabSize: number;
  /** Encoder cap in tokens; a longer prompt throws INPUT_TOO_LONG instead of being truncated. */
  maxLength: number;
  /** Greedy budget. Reaching it falls back to the original sentence and sets `truncated`. */
  maxNewTokens: number;
  /** Task prefix, e.g. "grammar: ". Comes from the catalog, not from this package. */
  promptPrefix?: string;
  /** Peak activation bytes; 0 leaves the decode uncapped. */
  memoryBudgetBytes?: number;

  /** Ordered EP preferences applied to both encoder and decoder; the list wins
   * over the `provider` shorthand, which applies only when the list is absent or empty. */
  executionProviders?: EpPreference[];
  /** Shorthand for a single execution provider, e.g. "coreml" or "qnn". */
  provider?: string;

  /**
   * Intra-op thread count applied to both encoder and decoder sessions. Absent
   * or 0 keeps the ONNX Runtime default; negative and fractional values are
   * rejected at load.
   */
  intraOpThreads?: number;
  /** Inter-op thread count for the sessions. Same rules as `intraOpThreads`. */
  interOpThreads?: number;

  /**
   * Optional ONNX Runtime profiling trace prefix. Absent or empty keeps
   * profiling off; when set, node-level execution evidence can be read back.
   */
  profilingFilePrefix?: string;
}

/**
 * What the output guard did to a decode that finished.
 *
 * One rule exists today: `trailing-ellipsis`, because the `t5-efficient`
 * checkpoints end a corrected sentence with a stray `...` the source did not
 * have. It is stripped rather than rejected — the rest of the sentence is
 * correct — and never when the source itself ends in an ellipsis, which is the
 * author's choice and not the artifact's defect.
 *
 * There is no `over-corrected` member on purpose: no lexical rule separates a
 * wrong change from a right one, so that threshold belongs to the caller.
 */
export type RewriteGuard = "none" | "trailing-ellipsis";

export interface RewriteResult {
  /** The rewritten sentence, or the original when `truncated` / `decodeFailed`. */
  text: string;
  /** The decoder ran out of budget: `text` is the input, unchanged and unjudged. */
  truncated: boolean;
  /** The ids could not be decoded back to text: `text` is the input, unchanged. */
  decodeFailed: boolean;
  /**
   * What the guard did to a finished decode. `none` on both fallbacks: there the
   * text is the original sentence and nothing was guarded, so a caller must read
   * `truncated` / `decodeFailed` for those, not this field.
   */
  guard: RewriteGuard;
}

export interface TextRewriter extends HybridObject<TextPlatforms> {
  load(config: RewriteConfig): Promise<void>;
  isLoaded(): boolean;
  /**
   * One sentence in, one sentence out. There is no prompt parameter, no
   * sampling, temperature or top-k: this is a fixed task, and a generation API
   * would be a different product.
   *
   * Cancellation and the memory cap are errors, not results: REQUEST_CANCELLED
   * and MEMORY_LIMIT_EXCEEDED are thrown and no partial sentence is returned,
   * because a caller cannot tell "nothing needed changing" from "we stopped
   * early".
   */
  rewrite(text: string): Promise<RewriteResult>;
  /**
   * Cancels the rewrite in flight. Only one run is admitted at a time
   * (RUN_IN_PROGRESS otherwise), so there is never more than one to cancel.
   */
  cancel(): void;
  /** Node-level per-EP execution evidence; finishes profiling first. */
  executionEvidence(): ExecutionEvidence[];
  unload(): Promise<void>;
}

// ------------------------------------------------------------------------------
// CJK spell correction (P1 §5.7)
// ------------------------------------------------------------------------------

export type CjkErrorType = "homophone" | "shape" | "word";
export type CjkSpellRanking = "lexicon" | "lexicon+ngram";

/** Shared by CJK spell and the completer; `*.ngm` carries its own metadata. */
export type NgramTokenization = "word:en" | "word:zh" | "char" | "jieba-word";

export interface NgramConfig {
  model: ModelPath;
  tokenization: NgramTokenization;
}

export interface CjkSpellCandidate {
  text: string;
  /** Ranking score only: not a probability, not comparable across calls. */
  score: number;
}

export interface CjkSuggestion {
  /** UTF-16 half-open span of the replaced text. */
  start: number;
  end: number;
  /** The covered original text; `slice(start, end)` must equal it. */
  original: string;
  /** Truncated to the effective `maxCandidates`; score desc then UTF-8 bytes. */
  candidates: CjkSpellCandidate[];
  /** Highest-priority source among the surviving candidates. */
  errorType: CjkErrorType;
  /** Best candidate score in this span. */
  score: number;
}

export interface CjkSpellConfig {
  /** v1 only supports `zh-Hans`; defaulted and validated at load. */
  language?: string;
  /**
   * `word<ws>freq[<ws>tag]` UTF-8 list; frequencies are positive integers. The
   * optional third field (a POS tag) is ignored.
   *
   * Optional: omitted means the packaged Chinese dictionary, which is also the
   * segmenter's `dict-jieba` - one file supplies both the word list and the
   * frequencies. A build with no bundled assets requires an explicit path.
   */
  lexicon?: ModelPath;
  /**
   * `type<TAB>from<TAB>to<TAB>weight`, type = homophone / shape / word.
   *
   * Optional: omitted means the packaged `dict-zh-confusion`. `confusion` and
   * `pinyin` cannot both be absent unless the build ships a bundled table for
   * at least one of them: with neither there is nothing to generate a candidate
   * from, and a checker that loads and then always returns an empty list is a
   * silent failure. `load()` rejects that with `CONFIG_INVALID`.
   */
  confusion?: ModelPath;
  /** `char<TAB>syllable` table; supplies homophone candidates on its own.
   * Omitted means the packaged `dict-zh-pinyin`. */
  pinyin?: ModelPath;
  /**
   * Also propose the homophone family of a single character the lexicon does
   * not know. Defaults to `false`: on name- and place-heavy text this flagged
   * 41.9 characters per 1000 against 0 for prose and technical text, and for a
   * rare character the alternatives are ordinary words (燚 -> 一/以/已/意/亦).
   * Enable it when the question is "is this glyph right", not for proofreading.
   */
  unknownCharacterCandidates?: boolean;
  /** Required declaration: `lexicon+ngram` needs the NGRAM component. */
  ranking: CjkSpellRanking;
  /** Required when ranking is `lexicon+ngram`. */
  ngram?: NgramConfig;
  /** Defaults to 5; 0 short-circuits to [] after text validation. */
  maxCandidates?: number;
}

export interface CjkCheckOptions {
  /** Overrides the config value; never the smaller of the two. */
  maxCandidates?: number;
}

export interface TextCjkSpellChecker extends HybridObject<TextPlatforms> {
  load(config: CjkSpellConfig): Promise<void>;
  isLoaded(): boolean;
  check(text: string, options?: CjkCheckOptions): Promise<CjkSuggestion[]>;
  unload(): Promise<void>;
}

// ------------------------------------------------------------------------------
// Grammar checking (design §5.8)
// ------------------------------------------------------------------------------

export interface GrammarSuggestion {
  /** Fixed `rule` in v1: the model never produces spans. Nitrogen cannot emit
   * a single-member literal union, so this stays a documented string. */
  source: string;
  ruleId: string;
  /** UTF-16 absolute offset in the original input, end-exclusive. */
  start: number;
  end: number;
  message: string;
}

export interface GrammarSentenceCheck {
  /** Sentence span, UTF-16 half-open, against the original input. */
  start: number;
  end: number;
  /** Model argmax label from `id2label`. */
  label: string;
  score: number;
  /** `activation !== 'none'`; describes the scale only. */
  isProbability: boolean;
  suggestions: GrammarSuggestion[];
}

export interface GrammarReport {
  sentences: GrammarSentenceCheck[];
}

export interface TextGrammarChecker extends HybridObject<TextPlatforms> {
  /** `task: 'classification'`, `outputs.logits` and `id2label` are mandatory. */
  load(config: TextModelConfig): Promise<void>;
  isLoaded(): boolean;
  check(text: string): Promise<GrammarReport>;
  /** Node-level per-EP execution evidence; finishes profiling first. */
  executionEvidence(): ExecutionEvidence[];
  unload(): Promise<void>;
}

// ------------------------------------------------------------------------------
// Build-time capabilities (design §8.0.1)
// ------------------------------------------------------------------------------

export type TextComponent =
  | "runtime"
  | "tokenizers"
  | "jieba"
  | "fasttext"
  | "hunspell"
  | "textrank"
  | "completion"
  | "punct"
  | "ngram";

// ------------------------------------------------------------------------------
// Capability report (design §9.5)
// ------------------------------------------------------------------------------

/** A capability area, not a compiled component: `tokenizer` answers "can I tokenize". */
export type CapabilityComponent =
  | "tokenizer"
  | "segment"
  | "keyword"
  | "spell"
  | "lid"
  | "inflector"
  | "rewrite";

/** Fixed per component by the declaration; free-form names are rejected by the schema. */
export type CapabilityDimension =
  | "tokenize"
  | "segment"
  | "extract"
  | "check"
  | "suggest"
  | "detect"
  | "analyze"
  | "generate"
  | "paradigm"
  | "rewrite";

/** L2: what this build contains. `disabled` means "rebuild", not "retry". */
export type BuildAvailability = "enabled" | "disabled";

/** L3: what has actually been confirmed about the bytes in this process. */
export type AssetVerification = "unverified" | "verified" | "failed-permanent" | "failed-retryable";

export interface VerificationFailure {
  /** Wire error code, e.g. `ASSET_NOT_FOUND`. */
  code: string;
  /** Which unit: the caller's first question after a failure is "which file". */
  assetUnit: string;
  message: string;
}

/**
 * One independently switchable data file. `availability` and `verification` are
 * separate on purpose: a unit left out of this build is `disabled` and carries no
 * error at all, while a packaged unit whose bytes are wrong is `enabled` with
 * `failed-permanent`.
 */
export interface UnitCapabilityState {
  unit: string;
  /** Dimensions that depend on this unit. */
  serves: CapabilityDimension[];
  availability: BuildAvailability;
  verification: AssetVerification;
  /** Non-null only for `failed-*`. */
  verificationError: VerificationFailure | null;
  /** Unit-level switches frozen by the asset manifest, as `name=value`. */
  attributes: string[];
}

export interface DimensionCapability {
  dimension: CapabilityDimension;
  /** Any dependency disabled makes the dimension disabled. */
  availability: BuildAvailability;
  /** The most severe state among the dependencies. */
  verification: AssetVerification;
  verificationError: VerificationFailure | null;
}

/** A declared dimension whose data is absent: the reason, not a status. */
export interface PendingDimension {
  dimension: CapabilityDimension;
  /** `unit-absent` | `data-undecided` | `not-implemented` | `host-supplied`. */
  kind: string;
  reason: string;
}

export interface LanguageCapability {
  language: string;
  /** Unit granularity, so a caller can see one file's state. */
  assets: UnitCapabilityState[];
  /** Aggregated per dimension; there is deliberately no language-wide single value. */
  dimensions: DimensionCapability[];
  /** Declared gaps. Any entry here makes the language partial. */
  pending: PendingDimension[];
  /**
   * Dimensions in which the feature participates in at least one working path.
   * Declared dimensions only: it is a declaration, never a combination validator.
   */
  analyzeFeatures: string[];
  generateFeatures: string[];
  paradigmFeatures: string[];
}

/**
 * Aggregated at the component level. `full` means every declared (language,
 * dimension) in L1 scope is shipped and verified - not that the language itself
 * is linguistically complete; scope and coverage are different questions.
 */
export type ComponentStatus = "full" | "partial";

export interface ComponentCapability {
  component: CapabilityComponent;
  /**
   * `full` = every declared (language, dimension) is shipped and verified.
   * `unverified` counts as partial: "not looked yet" is not "works".
   */
  status: ComponentStatus;
  /**
   * Revision of the index table this build ships, derived from its bytes;
   * `null` when the component ships no index table (everything except
   * `inflector` today). This is the build's identity - `TextInflector.indexInfo()`
   * reports the instance's, which can differ once a caller loads its own table.
   */
  indexRevision: string | null;
  languages: LanguageCapability[];
}

// ------------------------------------------------------------------------------
// Entry object
// ------------------------------------------------------------------------------

/**
 * Synchronous factory. Creating an object never throws: a missing native
 * component surfaces as FEATURE_UNAVAILABLE from `load()` / `segment()`, so
 * callers do not have to null-check every object.
 */
export interface OnnxText extends HybridObject<TextPlatforms> {
  /** Static build info; the only synchronous data method in this package. */
  availableComponents(): TextComponent[];
  /**
   * Degree of availability per component and dimension, synchronously. Answers
   * "what works right now", which is a different question from
   * `availableComponents()`'s "what is compiled in": a component can be present
   * and still `partial` because a data unit is missing, unverified or broken.
   * Reads runtime state, so it changes as components load.
   */
  capabilities(): ComponentCapability[];
  createTokenizer(): TextTokenizer;
  createEncoder(): TextEncoder;
  createClassifier(): TextClassifier;
  createNer(): TextNer;
  createPos(): TextPos;
  createSummarizer(): TextSummarizer;
  createCompleter(): TextCompleter;
  createGrammarChecker(): TextGrammarChecker;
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
}
