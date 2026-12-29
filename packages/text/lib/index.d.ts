import type { SentenceSpan as SentenceSpanSpec, RewriteGuard as RewriteGuardSpec, CompleterScorer, NgramJiebaConfig, ClassificationResult, EmbeddingResult, EntityResult, SummaryResult, SummarizerConfig, SummaryOptions, TokenIdBatch, ModelDType, NerOptions, TextPrefixKind, CompletionCandidate, DecodeInput, LanguageDetectionResponse, SentenceDetectOptions, SentenceLanguageResult, LanguageDetectorConfig, EncodedBatch, JiebaDictionary, ModelPath, PosToken, SpellCandidate, SpellCheckerConfig, TextComponent, Truncation, ExecutionEvidence } from "./specs/OnnxText.nitro";
import type { ComponentCapability, PunctuationResult, PunctuatorConfig } from "./specs/OnnxText.nitro";
export type { TextComponent } from "./specs/OnnxText.nitro";
export type { AssetVerification, BuildAvailability, CapabilityComponent, CapabilityDimension, ComponentCapability, ComponentStatus, DimensionCapability, LanguageCapability, PendingDimension, UnitCapabilityState, VerificationFailure, } from "./specs/OnnxText.nitro";
export type { JiebaDictionary, ModelPath, Truncation } from "./specs/OnnxText.nitro";
export type { EvidenceState, ExecutionEvidence } from "./specs/OnnxText.nitro";
export type { EncodedBatch, PosToken } from "./specs/OnnxText.nitro";
export type { CompletionCandidate, CompleterScorer, NgramJiebaConfig } from "./specs/OnnxText.nitro";
export type { LanguageDetectionResponse, LanguageDetectionResult, LanguageDetectorConfig } from "./specs/OnnxText.nitro";
export type { SentenceDetectOptions, SentenceLanguage, SentenceLanguageProvenance, SentenceLanguageResult, SentenceLanguageStatus, } from "./specs/OnnxText.nitro";
export type { HunspellDictionary, SpellCandidate, SpellCheckerConfig } from "./specs/OnnxText.nitro";
export type { ClassificationLabel, ClassificationResult, EmbeddingResult } from "./specs/OnnxText.nitro";
export type { EntityResult, NerOptions, NerAggregation } from "./specs/OnnxText.nitro";
export type { SummaryResult, SummarySentence } from "./specs/OnnxText.nitro";
export type { SummarizerConfig, SummaryOptions } from "./specs/OnnxText.nitro";
export type { SentenceSegmenterConfig as SentenceSegmenterNativeConfig, SentenceSpan } from "./specs/OnnxText.nitro";
export type { ReadabilityUnit, KeywordSource } from "./specs/OnnxText.nitro";
export type { TokenIdBatch } from "./specs/OnnxText.nitro";
export type { PunctuationEdit, PunctuationResult, PunctuatorConfig, PunctuatorOutputs, } from "./specs/OnnxText.nitro";
export type { ModelDType, ActivationKind, PoolingKind, TextPrefixKind, TextTask } from "./specs/OnnxText.nitro";
export { TextError } from "./internal/errors";
import { applyPunctuationEdits } from "./internal/punctuationEdits";
export { applyPunctuationEdits };
export type { TextErrorCode } from "./internal/errors";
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
export type TextModelConfig = EmbeddingModelConfig | ClassificationModelConfig | NerModelConfig | PosModelConfig | RerankModelConfig | NliModelConfig;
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
    detectSentences(text: string, segments: SentenceSpanSpec[], options?: SentenceDetectOptions): Promise<SentenceLanguageResult>;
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
/**
 * The single entry point. The native object is created once per runtime and
 * reused; creating it is cheap but there is no reason to do it per call.
 */
export declare function getOnnxText(): OnnxText;
