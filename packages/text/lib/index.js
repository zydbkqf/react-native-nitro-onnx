// ------------------------------------------------------------------------------
// Public entry point (design §8.0).
//
// The facade owns everything the native layer cannot do by itself: default
// argument filling, UTF-16 well-formedness, and turning the "CODE: detail"
// message prefix back into a typed error. It hands nothing through untouched
// that a caller could observe breaking a contract.
// ------------------------------------------------------------------------------
import { NitroModules } from "react-native-nitro-modules";
import { TextError, toTextError } from "./internal/errors";
import { assertIdBatch } from "./internal/idBatch";
import { assertWellFormed, assertWellFormedList } from "./internal/unicode";
export { TextError } from "./internal/errors";
// ------------------------------------------------------------------------------
// Wrapper around the native tokenizer
// ------------------------------------------------------------------------------
const MODEL_PATH_BASES = ["resource", "bundle", "asset", "absolute"];
function assertModelPath(path, name) {
    if (path == null || typeof path.path !== "string" || path.path.length === 0) {
        throw new TextError("CONFIG_INVALID", `${name}.path is required`);
    }
    if (!MODEL_PATH_BASES.includes(path.base)) {
        throw new TextError("CONFIG_INVALID", `${name}.base is not a known source: ${String(path.base)}`);
    }
}
class TokenizerHandle {
    #native;
    constructor(native) {
        this.#native = native;
    }
    async load(config) {
        this.#validateConfig(config);
        // `side` never crosses the boundary: P0 has exactly one legal value, so
        // checking it here is the whole contract and C++ only needs the pad id.
        const { tokenizer, truncation, maxTokenLength, padding, typeIds, jieba } = config;
        const addSpecialTokens = config.addSpecialTokens ?? true;
        try {
            await this.#native.load({
                tokenizer,
                truncation,
                maxTokenLength,
                padding: { tokenId: padding.tokenId },
                jieba,
                addSpecialTokens,
                typeIds,
            });
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    isLoaded() {
        return this.#native.isLoaded();
    }
    async encode(texts, options) {
        assertWellFormedList(texts, "texts");
        try {
            return await this.#native.encode(texts, this.#normalizeEncode(options));
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    async decode(batch, options) {
        try {
            return await this.#native.decode(batch, {
                skipSpecialTokens: options?.skipSpecialTokens ?? true,
            });
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    async segment(texts, options) {
        assertWellFormedList(texts, "texts");
        try {
            return await this.#native.segment(texts, { hmm: options?.hmm ?? true });
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    async unload() {
        try {
            await this.#native.unload();
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    #normalizeEncode(options) {
        return { includeTokens: options?.includeTokens ?? false };
    }
    #validateConfig(config) {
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
        if (config.typeIds != null && config.typeIds !== "none" && config.typeIds !== "zeros") {
            throw new TextError("CONFIG_INVALID", `unknown typeIds mode: ${String(config.typeIds)}`);
        }
        if (config.jieba != null) {
            // cppjieba opens dictionaries through ifstream, so a base that cannot
            // produce a path is a config error, not a missing file (errata 32).
            for (const key of ["dict", "hmm", "userDict"]) {
                const entry = config.jieba[key];
                if (entry == null) {
                    if (key === "userDict")
                        continue;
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
class CompleterHandle {
    #native;
    constructor(native) {
        this.#native = native;
    }
    async load(config) {
        this.#validateConfig(config);
        try {
            await this.#native.load({
                dictionary: config.dictionary,
                maxCandidates: config.maxCandidates,
                contextWindow: config.contextWindow,
            });
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    isLoaded() {
        return this.#native.isLoaded();
    }
    async complete(prefix, options) {
        // An empty prefix is legal (design §8.8), so only well-formedness is checked.
        assertWellFormed(prefix, "prefix");
        if (options?.limit != null && (!Number.isInteger(options.limit) || options.limit <= 0)) {
            throw new TextError("CONFIG_INVALID", "limit must be a positive integer");
        }
        try {
            return await this.#native.complete(prefix, options?.limit == null ? undefined : { limit: options.limit });
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    async unload() {
        try {
            await this.#native.unload();
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    #validateConfig(config) {
        if (config == null || typeof config !== "object") {
            throw new TextError("CONFIG_INVALID", "config is required");
        }
        assertModelPath(config.dictionary, "dictionary");
        if (config.maxCandidates != null && (!Number.isInteger(config.maxCandidates) || config.maxCandidates <= 0)) {
            throw new TextError("CONFIG_INVALID", "maxCandidates must be a positive integer");
        }
        if (config.contextWindow != null && (!Number.isFinite(config.contextWindow) || config.contextWindow < 0)) {
            throw new TextError("CONFIG_INVALID", "contextWindow must be a non-negative number");
        }
    }
}
// ------------------------------------------------------------------------------
// Wrapper around the native language detector
// ------------------------------------------------------------------------------
class LanguageDetectorHandle {
    #native;
    constructor(native) {
        this.#native = native;
    }
    async load(config) {
        if (config == null || typeof config !== "object") {
            throw new TextError("CONFIG_INVALID", "config is required");
        }
        assertModelPath(config.model, "model");
        if (config.minLength != null && (!Number.isInteger(config.minLength) || config.minLength < 0)) {
            throw new TextError("CONFIG_INVALID", "minLength must be a non-negative integer");
        }
        try {
            await this.#native.load({ model: config.model, minLength: config.minLength });
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    isLoaded() {
        return this.#native.isLoaded();
    }
    async detect(text, options) {
        assertWellFormed(text, "text");
        if (options?.topK != null && (!Number.isInteger(options.topK) || options.topK <= 0)) {
            throw new TextError("CONFIG_INVALID", "topK must be a positive integer");
        }
        try {
            return await this.#native.detect(text, options?.topK == null ? undefined : { topK: options.topK });
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    async unload() {
        try {
            await this.#native.unload();
        }
        catch (error) {
            throw toTextError(error);
        }
    }
}
// ------------------------------------------------------------------------------
// Wrapper around the native spell checker
// ------------------------------------------------------------------------------
class SpellCheckerHandle {
    #native;
    constructor(native) {
        this.#native = native;
    }
    async load(config) {
        if (config == null || typeof config !== "object") {
            throw new TextError("CONFIG_INVALID", "config is required");
        }
        if (!Array.isArray(config.dictionaries) || config.dictionaries.length === 0) {
            throw new TextError("CONFIG_INVALID", "dictionaries must hold at least one pair");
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
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    isLoaded() {
        return this.#native.isLoaded();
    }
    async check(text, options) {
        assertWellFormed(text, "text");
        if (options?.maxCandidates != null && (!Number.isInteger(options.maxCandidates) || options.maxCandidates <= 0)) {
            throw new TextError("CONFIG_INVALID", "maxCandidates must be a positive integer");
        }
        try {
            return await this.#native.check(text, options?.maxCandidates == null ? undefined : { maxCandidates: options.maxCandidates });
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    async unload() {
        try {
            await this.#native.unload();
        }
        catch (error) {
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
function isPositiveInteger(value) {
    return Number.isInteger(value) && value > 0;
}
function isNonNegativeInteger(value) {
    return Number.isInteger(value) && value >= 0;
}
function assertPositiveInteger(value, name) {
    if (value == null)
        return;
    if (!Number.isInteger(value) || value <= 0) {
        throw new TextError("CONFIG_INVALID", `${name} must be a positive integer`);
    }
}
function assertModelConfig(config) {
    if (config == null || typeof config !== "object") {
        throw new TextError("CONFIG_INVALID", "config is required");
    }
    assertModelPath(config.model, "model");
    if (config.inputs == null || typeof config.inputs.inputIds !== "string" || config.inputs.inputIds.length === 0) {
        throw new TextError("CONFIG_INVALID", "inputs.inputIds is required");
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
            for (const key of ["default", "query", "passage"]) {
                const prefix = config.prefix[key];
                if (prefix != null)
                    assertWellFormed(prefix, `prefix.${key}`);
            }
        }
    }
    else if (config.task === "classification") {
        if (config.outputs?.logits == null) {
            throw new TextError("CONFIG_INVALID", "task 'classification' needs outputs.logits");
        }
    }
    else if (config.task === "ner" || config.task === "pos") {
        if (config.outputs?.logits == null) {
            throw new TextError("CONFIG_INVALID", `task '${config.task}' needs outputs.logits`);
        }
        if (config.id2label == null || config.id2label.length === 0) {
            throw new TextError("CONFIG_INVALID", `task '${config.task}' needs id2label`);
        }
        if (config.id2label.some((label) => typeof label !== "string")) {
            throw new TextError("CONFIG_INVALID", "id2label must hold strings");
        }
    }
    else {
        // Unreachable through the union; JSON configs and `as any` both get here.
        throw new TextError("CONFIG_INVALID", `task '${String(config.task)}' is not implemented yet`);
    }
}
function toSpecModelConfig(config) {
    const dtypeOverride = config.dtypeOverride == null
        ? undefined
        : Object.entries(config.dtypeOverride)
            .filter(([, dtype]) => dtype != null)
            .map(([name, dtype]) => ({ name, dtype: dtype }));
    const prefix = config.task === "embedding" && config.prefix != null
        ? { common: config.prefix.default, query: config.prefix.query, passage: config.prefix.passage }
        : undefined;
    const embedding = config.task === "embedding" ? config : undefined;
    // ner and pos are token classification too: same logits output and activation.
    const tokenTask = config.task === "ner" || config.task === "pos" ? config : undefined;
    const classification = config.task === "classification" ? config : undefined;
    return {
        task: config.task,
        // A build without the tokenizer takes ids instead, so the field is absent.
        tokenizer: config.tokenizer == null
            ? undefined
            : {
                tokenizer: config.tokenizer.tokenizer,
                truncation: config.tokenizer.truncation,
                maxTokenLength: config.tokenizer.maxTokenLength,
                padding: { tokenId: config.tokenizer.padding?.tokenId },
                jieba: config.tokenizer.jieba,
                addSpecialTokens: config.tokenizer.addSpecialTokens ?? true,
                typeIds: config.tokenizer.typeIds,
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
            logits: (classification ?? tokenTask)?.outputs?.logits,
        },
        pooling: embedding == null ? undefined : embedding.pooling,
        normalize: embedding?.normalize,
        prefix,
        id2label: config.id2label,
        labelScheme: config.labelScheme,
        tagset: config.tagset,
        activation: (config.task === "ner" || config.task === "pos"
            ? config.activation ?? "softmax"
            : config.task === "classification"
                ? config.activation
                : undefined),
        maxSequenceLength: config.maxSequenceLength,
        maxBatchSize: config.maxBatchSize,
        truncation: config.truncation,
        dynamicBatch: config.dynamicBatch,
        dynamicSequence: config.dynamicSequence,
        dtypeOverride,
    };
}
// ------------------------------------------------------------------------------
// Wrapper around the native encoder
// ------------------------------------------------------------------------------
class EncoderHandle {
    #native;
    constructor(native) {
        this.#native = native;
    }
    async load(config) {
        assertModelConfig(config);
        try {
            await this.#native.load(toSpecModelConfig(config));
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    isLoaded() {
        return this.#native.isLoaded();
    }
    async encode(texts, options) {
        assertWellFormedList(texts, "texts");
        if (options?.kind != null && options.kind !== "query" && options.kind !== "passage") {
            throw new TextError("CONFIG_INVALID", `unknown prefix kind: ${String(options.kind)}`);
        }
        try {
            return await this.#native.encode(texts, options?.kind == null ? undefined : { kind: options.kind });
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    async encodeIds(batch, options) {
        try {
            return await this.#native.encodeIds(batch, options);
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    async similarity(a, b, options) {
        assertWellFormed(a, "a");
        assertWellFormed(b, "b");
        try {
            return await this.#native.similarity(a, b, options == null
                ? undefined
                : { kindA: options.kindA, kindB: options.kindB });
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    async unload() {
        try {
            await this.#native.unload();
        }
        catch (error) {
            throw toTextError(error);
        }
    }
}
// ------------------------------------------------------------------------------
// Wrapper around the native classifier
// ------------------------------------------------------------------------------
class ClassifierHandle {
    #native;
    constructor(native) {
        this.#native = native;
    }
    async load(config) {
        assertModelConfig(config);
        try {
            await this.#native.load(toSpecModelConfig(config));
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    isLoaded() {
        return this.#native.isLoaded();
    }
    async classify(texts, options) {
        assertWellFormedList(texts, "texts");
        assertPositiveInteger(options?.topK, "topK");
        try {
            const nativeOptions = options == null ? undefined : { topK: options.topK, all: options.all ?? false };
            return await this.#native.classify(texts, nativeOptions);
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    async classifyIds(batch, options) {
        assertPositiveInteger(options?.topK, "topK");
        try {
            const nativeOptions = options == null ? undefined : { topK: options.topK, all: options.all ?? false };
            return await this.#native.classifyIds(batch, nativeOptions);
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    async unload() {
        try {
            await this.#native.unload();
        }
        catch (error) {
            throw toTextError(error);
        }
    }
}
// ------------------------------------------------------------------------------
// Wrappers around the native token classifiers
// ------------------------------------------------------------------------------
class NerHandle {
    #native;
    constructor(native) {
        this.#native = native;
    }
    async load(config) {
        assertModelConfig(config);
        try {
            await this.#native.load(toSpecModelConfig(config));
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    isLoaded() {
        return this.#native.isLoaded();
    }
    async extractEntities(texts, options) {
        assertWellFormedList(texts, "texts");
        if (options?.aggregation != null && !["simple", "first", "max"].includes(options.aggregation)) {
            throw new TextError("CONFIG_INVALID", `unknown aggregation: ${String(options.aggregation)}`);
        }
        try {
            const nativeOptions = options?.aggregation == null ? undefined : { aggregation: options.aggregation };
            return await this.#native.extractEntities(texts, nativeOptions);
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    async extractEntitiesIds(batch, options) {
        assertIdBatch(batch, true);
        if (options?.aggregation != null && !["simple", "first", "max"].includes(options.aggregation)) {
            throw new TextError("CONFIG_INVALID", `unknown aggregation: ${String(options.aggregation)}`);
        }
        try {
            const nativeOptions = options?.aggregation == null ? undefined : { aggregation: options.aggregation };
            return await this.#native.extractEntitiesIds(batch, nativeOptions);
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    async unload() {
        try {
            await this.#native.unload();
        }
        catch (error) {
            throw toTextError(error);
        }
    }
}
class PosHandle {
    #native;
    constructor(native) {
        this.#native = native;
    }
    async load(config) {
        assertModelConfig(config);
        try {
            await this.#native.load(toSpecModelConfig(config));
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    isLoaded() {
        return this.#native.isLoaded();
    }
    async tag(texts) {
        assertWellFormedList(texts, "texts");
        try {
            return await this.#native.tag(texts);
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    async tagIds(batch) {
        assertIdBatch(batch, true);
        try {
            return await this.#native.tagIds(batch);
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    async unload() {
        try {
            await this.#native.unload();
        }
        catch (error) {
            throw toTextError(error);
        }
    }
}
class SummarizerHandle {
    #native;
    constructor(native) {
        this.#native = native;
    }
    async load(config) {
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
            });
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    isLoaded() {
        return this.#native.isLoaded();
    }
    async summarize(text, options) {
        assertWellFormed(text, "text");
        if (options?.maxSentences != null && !isPositiveInteger(options.maxSentences)) {
            throw new TextError("CONFIG_INVALID", "maxSentences must be a positive integer");
        }
        if (options?.maxLength != null && !isNonNegativeInteger(options.maxLength)) {
            throw new TextError("CONFIG_INVALID", "maxLength must be a non-negative integer");
        }
        try {
            return await this.#native.summarize(text, options);
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    async unload() {
        try {
            await this.#native.unload();
        }
        catch (error) {
            throw toTextError(error);
        }
    }
}
// ------------------------------------------------------------------------------
// Facade
// ------------------------------------------------------------------------------
class OnnxTextFacade {
    #native;
    constructor(native) {
        this.#native = native;
    }
    availableComponents() {
        return this.#native.availableComponents();
    }
    createTokenizer() {
        return new TokenizerHandle(this.#native.createTokenizer());
    }
    createEncoder() {
        return new EncoderHandle(this.#native.createEncoder());
    }
    createClassifier() {
        return new ClassifierHandle(this.#native.createClassifier());
    }
    createNer() {
        return new NerHandle(this.#native.createNer());
    }
    createPos() {
        return new PosHandle(this.#native.createPos());
    }
    createSummarizer() {
        return new SummarizerHandle(this.#native.createSummarizer());
    }
    createCompleter() {
        return new CompleterHandle(this.#native.createCompleter());
    }
    createLanguageDetector() {
        return new LanguageDetectorHandle(this.#native.createLanguageDetector());
    }
    createSpellChecker() {
        return new SpellCheckerHandle(this.#native.createSpellChecker());
    }
}
let cached;
/**
 * The single entry point. The native object is created once per runtime and
 * reused; creating it is cheap but there is no reason to do it per call.
 */
export function getOnnxText() {
    if (cached == null) {
        cached = new OnnxTextFacade(NitroModules.createHybridObject("OnnxText"));
    }
    return cached;
}
