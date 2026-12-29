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
import { applyPunctuationEdits } from "./internal/punctuationEdits";
export { applyPunctuationEdits };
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
];
/** Canonical UD value: first letter upper, rest lower, multi-values sorted. */
function canonicalFeatureValue(value) {
    return value
        .split(",")
        .map((part) => {
        const trimmed = part.trim();
        if (trimmed === "")
            return "";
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
function toSpecFeatures(features) {
    if (features == null || typeof features !== "object" || Array.isArray(features)) {
        throw new TextError("CONFIG_INVALID", "features must be an object");
    }
    const out = {};
    for (const [name, value] of Object.entries(features)) {
        if (!UD_FEATURE_NAMES.includes(name)) {
            throw new TextError("CONFIG_INVALID", `unknown UD feature: ${name}`);
        }
        if (typeof value !== "string") {
            throw new TextError("CONFIG_INVALID", `${name} must be a string`);
        }
        out[name] = canonicalFeatureValue(value);
    }
    return out;
}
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
function assertNotLoaded(native) {
    if (native.isLoaded()) {
        throw new TextError("ALREADY_LOADED", "already loaded");
    }
}
class TokenizerHandle {
    #native;
    constructor(native) {
        this.#native = native;
    }
    async load(config) {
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
        if (config.typeIds != null && config.typeIds !== "none" && config.typeIds !== "zeros" && config.typeIds !== "auto") {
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
        if (options?.limit != null && (!Number.isSafeInteger(options.limit) || options.limit < 0)) {
            throw new TextError("CONFIG_INVALID", "limit must be a non-negative integer");
        }
        if (options?.context != null)
            assertWellFormed(options.context, "context");
        try {
            return await this.#native.complete(prefix, options == null ? undefined : {
                limit: options.limit,
                context: options.context,
            });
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
class LanguageDetectorHandle {
    #native;
    constructor(native) {
        this.#native = native;
    }
    async load(config) {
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
    async detectSentences(text, segments, options) {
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
            return await this.#native.detectSentences(text, segments, options?.minLength == null ? undefined : { minLength: options.minLength });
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
        assertNotLoaded(this.#native);
        if (config == null || typeof config !== "object") {
            throw new TextError("CONFIG_INVALID", "config is required");
        }
        // Omitted means the packaged en_US pair. An explicit empty array is still a
        // config error: it is what a filter that selected nothing produces, and
        // silently loading the default would hide the bug.
        if (config.dictionaries != null) {
            if (!Array.isArray(config.dictionaries) || config.dictionaries.length === 0) {
                throw new TextError("CONFIG_INVALID", "dictionaries was passed but is empty; omit it to use the packaged en_US pair");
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
function assertReferences(references) {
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
function assertMatcherConfig(config) {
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
    assertModelConfig(config.nli);
    const thresholds = config.thresholds;
    if (thresholds != null) {
        for (const key of ["contradiction", "equivalent", "partial"]) {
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
function assertModelConfig(config) {
    if (config == null || typeof config !== "object") {
        throw new TextError("CONFIG_INVALID", "config is required");
    }
    assertModelPath(config.model, "model");
    if (config.task !== "nli" && config.premiseSide != null) {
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
    else if (config.task === "rerank") {
        if (config.outputs?.logits == null) {
            throw new TextError("CONFIG_INVALID", "task 'rerank' needs outputs.logits");
        }
        if (config.scoreMode !== "logit" && config.scoreMode !== "sigmoid" && config.scoreMode !== "softmax1") {
            throw new TextError("CONFIG_INVALID", "task 'rerank' needs scoreMode 'logit' | 'sigmoid' | 'softmax1'");
        }
        // `pooling` is not part of RerankModelConfig, but a JS caller can still pass it.
        if (config.pooling != null) {
            throw new TextError("CONFIG_INVALID", "pooling does not apply to task 'rerank'");
        }
        if (config.tokenizer.typeIds === "zeros") {
            // §3.1: zeros wipes the B side's type id, so the model silently scores worse.
            throw new TextError("CONFIG_INVALID", "typeIds 'zeros' is not allowed for pair tasks");
        }
    }
    else if (config.task === "nli") {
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
        if (config.pooling != null) {
            throw new TextError("CONFIG_INVALID", "pooling does not apply to task 'nli'");
        }
        if (config.scoreMode != null) {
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
function toSpecEpPreferences(config) {
    return config.executionProviders == null
        ? undefined
        : config.executionProviders.map((preference) => ({
            name: preference.name,
            required: preference.required,
            options: preference.options == null
                ? undefined
                : preference.options.map((option) => ({ key: option.key, value: option.value })),
        }));
}
function toSpecModelConfig(config) {
    const dtypeOverride = config.dtypeOverride == null
        ? undefined
        : Object.entries(config.dtypeOverride)
            .filter(([, dtype]) => dtype != null)
            .map(([name, dtype]) => ({ name, dtype: dtype }));
    const executionProviders = toSpecEpPreferences(config);
    const prefix = config.task === "embedding" && config.prefix != null
        ? { common: config.prefix.default, query: config.prefix.query, passage: config.prefix.passage }
        : undefined;
    const embedding = config.task === "embedding" ? config : undefined;
    // ner and pos are token classification too: same logits output and activation.
    const tokenTask = config.task === "ner" || config.task === "pos" ? config : undefined;
    const classification = config.task === "classification" ? config : undefined;
    const rerank = config.task === "rerank" ? config : undefined;
    const nli = config.task === "nli" ? config : undefined;
    if (config.task !== "rerank" && config.scoreMode != null) {
        throw new TextError("CONFIG_INVALID", "scoreMode belongs to task 'rerank' only");
    }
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
        pooling: embedding == null ? undefined : embedding.pooling,
        normalize: embedding?.normalize,
        prefix,
        scoreMode: (rerank?.scoreMode ?? undefined),
        // Dropped until P2.1: without this line `premiseSide: 'second'` reached the
        // contract as nullopt and the pair was silently judged the other way round.
        premiseSide: nli?.premiseSide,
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
        executionProviders,
        provider: config.provider,
        intraOpThreads: config.intraOpThreads,
        interOpThreads: config.interOpThreads,
        profilingFilePrefix: config.profilingFilePrefix,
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
        assertNotLoaded(this.#native);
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
    executionEvidence() {
        return this.#native.executionEvidence();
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
        assertNotLoaded(this.#native);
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
    executionEvidence() {
        return this.#native.executionEvidence();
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
        assertNotLoaded(this.#native);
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
    executionEvidence() {
        return this.#native.executionEvidence();
    }
}
class PosHandle {
    #native;
    constructor(native) {
        this.#native = native;
    }
    async load(config) {
        assertNotLoaded(this.#native);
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
    executionEvidence() {
        return this.#native.executionEvidence();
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
// ------------------------------------------------------------------------------
// Wrapper around the native sentence segmenter
// ------------------------------------------------------------------------------
class SentenceSegmenterHandle {
    #native;
    constructor(native) {
        this.#native = native;
    }
    async load(config) {
        assertNotLoaded(this.#native);
        if (config == null || typeof config !== "object") {
            throw new TextError("CONFIG_INVALID", "config is required");
        }
        if (typeof config.language !== "string" || config.language.trim().length === 0) {
            throw new TextError("CONFIG_INVALID", "language is required");
        }
        const abbreviations = config.abbreviations ?? "builtin";
        let nativeConfig;
        if (abbreviations === "builtin" || abbreviations === "off") {
            nativeConfig = { language: config.language, mode: abbreviations };
        }
        else {
            assertModelPath(abbreviations, "abbreviations");
            nativeConfig = { language: config.language, mode: "custom", table: abbreviations };
        }
        try {
            await this.#native.load(nativeConfig);
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    isLoaded() {
        return this.#native.isLoaded();
    }
    async segment(texts) {
        assertWellFormedList(texts, "texts");
        try {
            return await this.#native.segment(texts);
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    availableBuiltinLanguages() {
        return this.#native.availableBuiltinLanguages();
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
// Wrapper around the native readability analyzer
// ------------------------------------------------------------------------------
class ReadabilityAnalyzerHandle {
    #native;
    constructor(native) {
        this.#native = native;
    }
    async load(config) {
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
        const nativeConfig = {
            language: config.language,
            wordSegmentation,
            jieba: config.jieba,
            syllableDictionary: config.syllableDictionary,
            lid: config.lid,
        };
        try {
            await this.#native.load(nativeConfig);
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    isLoaded() {
        return this.#native.isLoaded();
    }
    async analyze(text) {
        assertWellFormed(text, "text");
        try {
            return await this.#native.analyze(text);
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
// Wrapper around the native keyword extractor
// ------------------------------------------------------------------------------
class PunctuatorHandle {
    #native;
    constructor(native) {
        this.#native = native;
    }
    async load(config) {
        assertNotLoaded(this.#native);
        if (config == null || typeof config !== "object") {
            throw new TextError("CONFIG_INVALID", "config is required");
        }
        assertModelPath(config.model, "model");
        if (config.vocab != null)
            assertModelPath(config.vocab, "vocab");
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
        }
        else if (config.labelMap == null) {
            throw new TextError("CONFIG_INVALID", "labelMap is required for the WordPiece variant");
        }
        // Optional: the native layer falls back to the packaged dict-jieba unit and
        // rejects the load itself when this build ships no bundle. Only a partially
        // specified dictionary is a caller error, and it is caught here.
        if (config.jieba != null) {
            assertModelPath(config.jieba.dict, "jieba.dict");
            assertModelPath(config.jieba.hmm, "jieba.hmm");
            if (config.jieba.userDict != null)
                assertModelPath(config.jieba.userDict, "jieba.userDict");
        }
        if (config.maxChars != null && (!Number.isSafeInteger(config.maxChars) || config.maxChars <= 0)) {
            throw new TextError("CONFIG_INVALID", "maxChars must be a positive integer");
        }
        const nativeConfig = {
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
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    isLoaded() {
        return this.#native.isLoaded();
    }
    async restore(text) {
        assertWellFormed(text, "text");
        try {
            const result = await this.#native.restore(text);
            // The native side assembles `text` with the same frozen merge rule; a
            // mismatch means the two implementations drifted, not a caller error.
            if (applyPunctuationEdits(text, result.edits) !== result.text) {
                throw new TextError("INFERENCE_FAILED", "restore() text does not match its edits");
            }
            return result;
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
    executionEvidence() {
        return this.#native.executionEvidence();
    }
}
class KeywordExtractorHandle {
    #native;
    constructor(native) {
        this.#native = native;
    }
    async load(config) {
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
        const nativeConfig = {
            language: config.language,
            topK: config.topK,
            stopwords: config.stopwords,
        };
        try {
            await this.#native.load(nativeConfig);
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    isLoaded() {
        return this.#native.isLoaded();
    }
    async extract(text) {
        assertWellFormed(text, "text");
        try {
            return await this.#native.extract(text);
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    async extractMany(documents) {
        assertWellFormedList(documents, "documents");
        try {
            return await this.#native.extractMany(documents);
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
class LemmatizerHandle {
    #native;
    constructor(native) {
        this.#native = native;
    }
    async load(config) {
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
        const nativeConfig = {
            language: config.language,
            dictionary: config.dictionary,
        };
        try {
            await this.#native.load(nativeConfig);
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    isLoaded() {
        return this.#native.isLoaded();
    }
    indexInfo() {
        const info = this.#native.indexInfo();
        if (info == null)
            return null;
        return {
            normalizationOrder: info.normalizationOrder,
            unicodeVersion: info.unicodeVersion,
            lowercaseMappingDigest: info.lowercaseMappingDigest,
            dictionaryDigest: info.dictionaryDigest,
            indexRevision: info.indexRevision,
            headwordList: info.headwordList,
        };
    }
    async lemmatize(text) {
        assertWellFormed(text, "text");
        let tokens;
        try {
            tokens = await this.#native.lemmatize(text);
        }
        catch (error) {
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
    async unload() {
        try {
            await this.#native.unload();
        }
        catch (error) {
            throw toTextError(error);
        }
    }
}
class RewriterHandle {
    #native;
    constructor(native) {
        this.#native = native;
    }
    async load(config) {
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
        ]) {
            if (!Number.isInteger(value) || value < 0) {
                throw new TextError("CONFIG_INVALID", `${name} must be a non-negative integer`);
            }
        }
        const positive = (name, value) => {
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
        const nativeConfig = {
            encoder: config.encoder,
            decoder: config.decoder,
            tokenizer: config.tokenizer,
            specialTokens: ids,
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
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    isLoaded() {
        return this.#native.isLoaded();
    }
    async rewrite(text) {
        assertWellFormed(text, "text");
        if (text.trim() === "") {
            throw new TextError("EMPTY_TEXT", "rewrite() needs a sentence");
        }
        let result;
        try {
            result = await this.#native.rewrite(text);
        }
        catch (error) {
            throw toTextError(error);
        }
        return {
            text: result.text,
            truncated: result.truncated,
            decodeFailed: result.decodeFailed,
            guard: result.guard,
        };
    }
    cancel() {
        try {
            this.#native.cancel();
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
    executionEvidence() {
        return this.#native.executionEvidence();
    }
}
class InflectorHandle {
    #native;
    constructor(native) {
        this.#native = native;
    }
    async load(config) {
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
        const nativeConfig = { language, paradigm: config.paradigm };
        try {
            await this.#native.load(nativeConfig);
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    isLoaded() {
        return this.#native.isLoaded();
    }
    indexInfo() {
        const info = this.#native.indexInfo();
        if (info == null)
            return null;
        return {
            normalizationOrder: info.normalizationOrder,
            unicodeVersion: info.unicodeVersion,
            lowercaseMappingDigest: info.lowercaseMappingDigest,
            dictionaryDigest: info.dictionaryDigest,
            indexRevision: info.indexRevision,
            headwordList: info.headwordList,
        };
    }
    async analyze(text) {
        assertWellFormed(text, "text");
        let tokens;
        try {
            tokens = await this.#native.analyze(text);
        }
        catch (error) {
            throw toTextError(error);
        }
        return tokens.map((token) => ({
            text: token.text,
            start: token.start,
            end: token.end,
            analyses: token.analyses.map((analysis) => this.#toAnalysis(analysis)),
        }));
    }
    #toAnalysis(analysis) {
        return {
            lemma: analysis.lemma,
            upos: analysis.upos,
            features: this.#toFeatures(analysis.features),
            source: analysis.source,
        };
    }
    // Rebuild the struct field by field instead of spreading: absent stays absent
    // (the native side omits it), while `""` must survive as a value.
    #toFeatures(spec) {
        const features = {};
        const names = [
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
            if (value !== undefined)
                features[name] = value;
        }
        return features;
    }
    async generate(lemma, features) {
        assertWellFormed(lemma, "lemma");
        const nativeFeatures = toSpecFeatures(features);
        try {
            return await this.#native.generate(lemma, nativeFeatures);
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    async paradigm(lemma) {
        assertWellFormed(lemma, "lemma");
        let entries;
        try {
            entries = await this.#native.paradigm(lemma);
        }
        catch (error) {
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
    async unload() {
        try {
            await this.#native.unload();
        }
        catch (error) {
            throw toTextError(error);
        }
    }
}
class CjkSpellHandle {
    #native;
    constructor(native) {
        this.#native = native;
    }
    async load(config) {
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
        const nativeConfig = {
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
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    isLoaded() {
        return this.#native.isLoaded();
    }
    async check(text, options) {
        if (options?.maxCandidates != null && (!Number.isSafeInteger(options.maxCandidates) || options.maxCandidates < 0)) {
            throw new TextError("CONFIG_INVALID", "maxCandidates must be a non-negative integer");
        }
        assertWellFormed(text, "text");
        const nativeOptions = options?.maxCandidates == null ? undefined : { maxCandidates: options.maxCandidates };
        let suggestions;
        try {
            suggestions = await this.#native.check(text, nativeOptions);
        }
        catch (error) {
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
    async unload() {
        try {
            await this.#native.unload();
        }
        catch (error) {
            throw toTextError(error);
        }
    }
}
class RerankerHandle {
    #native;
    constructor(native) {
        this.#native = native;
    }
    async load(config) {
        assertNotLoaded(this.#native);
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
    async rerank(query, documents, options) {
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
        let result;
        try {
            result = await this.#native.rerank(query, documents, topK == null ? undefined : { topK });
        }
        catch (error) {
            throw toTextError(error);
        }
        return result.map((entry) => ({
            index: entry.index,
            score: entry.score,
            isProbability: entry.isProbability,
        }));
    }
    async unload() {
        try {
            await this.#native.unload();
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    executionEvidence() {
        return this.#native.executionEvidence();
    }
}
class SemanticMatcherHandle {
    #native;
    constructor(native) {
        this.#native = native;
    }
    async load(config) {
        assertNotLoaded(this.#native);
        assertMatcherConfig(config);
        try {
            await this.#native.load({
                references: config.references,
                nli: toSpecModelConfig(config.nli),
                thresholds: config.thresholds,
                truncationPolicy: config.truncationPolicy,
            });
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    isLoaded() {
        return this.#native.isLoaded();
    }
    async setReferences(references) {
        assertReferences(references);
        try {
            await this.#native.setReferences(references);
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    async match(answer) {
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
    executionEvidence() {
        return this.#native.executionEvidence();
    }
}
class DependencyParserHandle {
    #native;
    constructor(native) {
        this.#native = native;
    }
    async load(config) {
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
        const nativeConfig = {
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
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    isLoaded() {
        return this.#native.isLoaded();
    }
    async parse(texts) {
        assertWellFormedList(texts, "texts");
        let result;
        try {
            result = await this.#native.parse(texts);
        }
        catch (error) {
            throw toTextError(error);
        }
        return result.map((trees) => trees.map((tree) => ({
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
        })));
    }
    async unload() {
        try {
            await this.#native.unload();
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    executionEvidence() {
        return this.#native.executionEvidence();
    }
}
class GrammarCheckerHandle {
    #native;
    constructor(native) {
        this.#native = native;
    }
    async load(config) {
        assertNotLoaded(this.#native);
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
    async check(text) {
        assertWellFormed(text, "text");
        let report;
        try {
            report = await this.#native.check(text);
        }
        catch (error) {
            throw toTextError(error);
        }
        return {
            sentences: report.sentences.map((sentence) => ({
                start: sentence.start,
                end: sentence.end,
                label: sentence.label,
                score: sentence.score,
                isProbability: sentence.isProbability,
                suggestions: sentence.suggestions.map((suggestion) => ({
                    source: suggestion.source,
                    ruleId: suggestion.ruleId,
                    start: suggestion.start,
                    end: suggestion.end,
                    message: suggestion.message,
                })),
            })),
        };
    }
    async unload() {
        try {
            await this.#native.unload();
        }
        catch (error) {
            throw toTextError(error);
        }
    }
    executionEvidence() {
        return this.#native.executionEvidence();
    }
}
class OnnxTextFacade {
    #native;
    constructor(native) {
        this.#native = native;
    }
    availableComponents() {
        return this.#native.availableComponents();
    }
    capabilities() {
        return this.#native.capabilities();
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
    createSentenceSegmenter() {
        return new SentenceSegmenterHandle(this.#native.createSentenceSegmenter());
    }
    createReadabilityAnalyzer() {
        return new ReadabilityAnalyzerHandle(this.#native.createReadabilityAnalyzer());
    }
    createKeywordExtractor() {
        return new KeywordExtractorHandle(this.#native.createKeywordExtractor());
    }
    createPunctuator() {
        return new PunctuatorHandle(this.#native.createPunctuator());
    }
    createReranker() {
        return new RerankerHandle(this.#native.createReranker());
    }
    createSemanticMatcher() {
        return new SemanticMatcherHandle(this.#native.createSemanticMatcher());
    }
    createDependencyParser() {
        return new DependencyParserHandle(this.#native.createDependencyParser());
    }
    createLemmatizer() {
        return new LemmatizerHandle(this.#native.createLemmatizer());
    }
    createInflector() {
        return new InflectorHandle(this.#native.createInflector());
    }
    createRewriter() {
        return new RewriterHandle(this.#native.createRewriter());
    }
    createCjkSpellChecker() {
        return new CjkSpellHandle(this.#native.createCjkSpellChecker());
    }
    createGrammarChecker() {
        return new GrammarCheckerHandle(this.#native.createGrammarChecker());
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
