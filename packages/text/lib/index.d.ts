import type { ClassificationResult, EmbeddingResult, EntityResult, SummaryResult, SummarizerConfig, SummaryOptions, TokenIdBatch, ModelDType, NerOptions, TextPrefixKind, CompletionCandidate, DecodeInput, LanguageDetectionResponse, LanguageDetectorConfig, EncodedBatch, JiebaDictionary, ModelPath, PosToken, SpellCandidate, SpellCheckerConfig, TextComponent, Truncation } from "./specs/OnnxText.nitro";
export type { TextComponent } from "./specs/OnnxText.nitro";
export type { JiebaDictionary, ModelPath, Truncation } from "./specs/OnnxText.nitro";
export type { EncodedBatch, PosToken } from "./specs/OnnxText.nitro";
export type { CompletionCandidate } from "./specs/OnnxText.nitro";
export type { LanguageDetectionResponse, LanguageDetectionResult, LanguageDetectorConfig } from "./specs/OnnxText.nitro";
export type { HunspellDictionary, SpellCandidate, SpellCheckerConfig } from "./specs/OnnxText.nitro";
export type { ClassificationLabel, ClassificationResult, EmbeddingResult } from "./specs/OnnxText.nitro";
export type { EntityResult, NerOptions, NerAggregation } from "./specs/OnnxText.nitro";
export type { SummaryResult, SummarySentence } from "./specs/OnnxText.nitro";
export type { SummarizerConfig, SummaryOptions } from "./specs/OnnxText.nitro";
export type { TokenIdBatch } from "./specs/OnnxText.nitro";
export type { ModelDType, ActivationKind, PoolingKind, TextPrefixKind, TextTask } from "./specs/OnnxText.nitro";
export { TextError } from "./internal/errors";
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
    /** Required by `segment()`; without it that call rejects CONFIG_INVALID. */
    jieba?: JiebaDictionary;
    addSpecialTokens?: boolean;
    typeIds?: "none" | "zeros";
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
    /** Accepted for forward compatibility; P0 scores on the prefix alone. */
    contextWindow?: number;
}
export interface CompleteOptions {
    limit?: number;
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
export type TextModelConfig = EmbeddingModelConfig | ClassificationModelConfig | NerModelConfig | PosModelConfig;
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
    detect(text: string, options?: DetectOptions): Promise<LanguageDetectionResponse>;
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
    unload(): Promise<void>;
}
export interface TextClassifier {
    load(config: ClassificationModelConfig): Promise<void>;
    isLoaded(): boolean;
    classify(texts: string[], options?: ClassifyOptions): Promise<ClassificationResult[]>;
    /** Ids entry point for builds without the tokenizer component. */
    classifyIds(batch: TokenIdBatch, options?: ClassifyOptions): Promise<ClassificationResult[]>;
    unload(): Promise<void>;
}
export interface TextNer {
    load(config: NerModelConfig): Promise<void>;
    isLoaded(): boolean;
    extractEntities(texts: string[], options?: NerOptions): Promise<EntityResult[][]>;
    extractEntitiesIds(batch: TokenIdBatch, options?: NerOptions): Promise<EntityResult[][]>;
    unload(): Promise<void>;
}
export interface TextPos {
    load(config: PosModelConfig): Promise<void>;
    isLoaded(): boolean;
    tag(texts: string[]): Promise<PosToken[][]>;
    tagIds(batch: TokenIdBatch): Promise<PosToken[][]>;
    unload(): Promise<void>;
}
export interface TextSummarizer {
    load(config: SummarizerConfig): Promise<void>;
    isLoaded(): boolean;
    summarize(text: string, options?: SummaryOptions): Promise<SummaryResult>;
    unload(): Promise<void>;
}
export interface OnnxText {
    availableComponents(): TextComponent[];
    createTokenizer(): TextTokenizer;
    createEncoder(): TextEncoder;
    createClassifier(): TextClassifier;
    createNer(): TextNer;
    createPos(): TextPos;
    createSummarizer(): TextSummarizer;
    createCompleter(): TextCompleter;
    createLanguageDetector(): TextLanguageDetector;
    createSpellChecker(): TextSpellChecker;
}
/**
 * The single entry point. The native object is created once per runtime and
 * reused; creating it is cheap but there is no reason to do it per call.
 */
export declare function getOnnxText(): OnnxText;
