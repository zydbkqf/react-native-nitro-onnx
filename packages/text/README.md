# @react-native-nitro-onnx/text

On-device text processing: tokenizer + word segmentation, embeddings, classification, NER / POS, language detection, spelling, autocomplete, and extractive summarization. The package ships the Chinese core (the jieba dictionaries used by `segment()` - also the CJK spell checker's word list and frequency table - plus a hand-curated Chinese stopword table, a hand-curated confusion set and a pinyin table built from Unihan), the English irregular paradigm table, and an `en_US` Hunspell pair, all listed with sizes and hashes in `assets/assets-manifest.json` and all overridable. Every model, `lid.176.ftz`, and every remaining word list is supplied by the host at runtime as a `ModelPath`. Word-form data for Spanish, French, German and Russian is **not** shipped and not planned — `capabilities()` reports those dimensions as unavailable rather than shipping megabytes nobody asked for.

Built on Nitro Modules; inference goes through the ONNX Runtime (CPU EP) provided by `@react-native-nitro-onnx/runtime-ios` / `runtime-android`.

## Components

| Object | Capability | Requires |
|---|---|---|
| `TextTokenizer` | `encode` / `decode` / `segment`, UTF-16 offsets + `wordIds` | `tokenizer.json`; jieba dictionaries for `segment` (bundled, overridable) |
| `TextSentenceSegmenter` | `segment`, `availableBuiltinLanguages()` | nothing — builtin abbreviation rules per language; `mode: "custom"` needs a table file |
| `TextEncoder` | `encode` / `similarity` / `encodeIds` | an ONNX embedding model |
| `TextClassifier` | `classify` / `classifyIds` | an ONNX classification model |
| `TextNer` | `extractEntities` / `extractEntitiesIds` | an ONNX token-classification model |
| `TextPos` | `tag` / `tagIds` | an ONNX token-classification model |
| `TextLanguageDetector` | `detect` / `detectSentences` | fastText `lid.176.ftz` |
| `TextSpellChecker` | `check` | Hunspell `.aff` / `.dic`; `en_US` bundled, overridable |
| `TextCjkSpellChecker` | `check` + `suggest` (zh-Hans, candidates from the confusion set and the pinyin table) | nothing: all three tables ship; `ranking: "lexicon+ngram"` needs an ngram model and the NGRAM build |
| `TextCompleter` | `complete` | a plain-text word list |
| `TextGrammarChecker` | `check` | a correction model (seq2seq pair, or a classification model with logits) plus `tokenizer.json` |
| `TextReadabilityAnalyzer` | `analyze` | nothing for `en`; jieba for `zh` (bundled); a lid model for `language: "auto"`; an optional syllable table |
| `TextKeywordExtractor` | `extract` / `extractMany` | nothing (TextRank); the packaged Chinese stopword table, overridable with your own file |
| `TextSummarizer` | `summarize` | nothing (TextRank, pure computation) |
| `TextPunctuator` | `restore` | a punctuation model and the character vocabulary from the same export; jieba (bundled) |
| `TextReranker` | `rerank` | an ONNX cross-encoder plus `tokenizer.json` |
| `TextSemanticMatcher` | `match` / `setReferences` | an ONNX NLI model plus `tokenizer.json` |
| `TextDependencyParser` | `parse` | a parser model, its word-level `tokenizer.json`, and a `vocabs.json` carrying `rel_vocab` / `pos_vocab` |
| `TextLemmatizer` | `lemmatize` / `indexInfo` | a UTF-8 `word<TAB>lemma` dictionary; `indexInfo()` is `null` until one loads, and identifies the dictionary plus the normalization that built its keys |
| `TextInflector` | `analyze` / `generate` / `paradigm` / `indexInfo` | the packaged paradigm table, and the packaged `en_US` headword list when the build ships it |
| `TextRewriter` | `rewrite` / `cancel` | two seq2seq graphs (encoder + decoder) and a `tokenizer.json`, all host-supplied |

Four questions about this list have four different answers, and `capabilities()` is only the second of them:

- **What is compiled in** — `getOnnxText().availableComponents()`. Compile flags decide whether `tokenizers` / segmentation / lid / spell are available.
- **What language and data capability is declared and shipped** — `capabilities()`. Its seven components are `tokenizer`, `segment`, `keyword`, `spell`, `lid`, `inflector`, `rewrite`: a data-asset inventory keyed by `(language, dimension)`, not the object list above. The CJK spell checker appears there as `spell/zh`, which is why `ComponentCapability` has no entry per object.
- **Whether this instance has a working engine** — `isLoaded()`, plus `indexInfo()` where the object has an index.
- **Whether a given artifact fits the interface** — `load()` itself, which rejects with `MODEL_CONTRACT_MISMATCH` / `MODEL_LOAD_FAILED` / `CONFIG_INVALID` before any call can run. Nothing can answer this for an artifact you have not passed in, which is why `capabilities()` does not try: the model-backed objects above (`Encoder`, `Classifier`, `Ner`, `Pos`, `Reranker`, `SemanticMatcher`, `DependencyParser`, `GrammarChecker`, `Punctuator`, `Rewriter`) cannot appear in it as "available" or "unavailable" without inventing an answer.

## What works right now: `capabilities()`

`getOnnxText().capabilities()` answers "what works right now", which is a second question: a component can be compiled in and still be `partial` because a data file is missing, unverified, or broken. The call is synchronous and reads process state, so the result changes as components load.

The report is aggregated from three layers, per `(language, dimension)`:

- **L1 declared** — `assets/capability-manifest.json`, written by hand. It is compiled into `cpp/capability/capability_table.generated.hpp` at build time (a missing declaration fails CI instead of silently reporting "nothing declared"), so the runtime never parses JSON.
- **L2 shipped** — whether the unit, and the C++ that reads it, is in this build. `disabled` means "rebuild", not "retry".
- **L3 verified** — what has actually been confirmed about the bytes in this process. `BundledAssets::resolve()` records every success and failure, so a unit goes from `unverified` to `verified` the first time a component really opens it, or to `failed-permanent` / `failed-retryable` when it does not.

Aggregation rules worth knowing before reading a report:

- Any dependency `disabled` makes the dimension `disabled`.
- The dimension's `verification` is the most severe of its units (`failed-permanent` > `failed-retryable` > `unverified` > `verified`), and `verificationError` names the unit that caused it.
- `unverified` counts as `partial`: "not looked at yet" is not "works".
- `status: "full"` means every declared `(language, dimension)` is shipped and verified. It does not mean the language is linguistically complete.

```ts
const report = getOnnxText().capabilities();
const tokenizer = report.find((c) => c.component === "tokenizer");
const zh = tokenizer?.languages.find((l) => l.language === "zh");

zh?.assets;      // [{ unit: "dict-jieba", serves: ["tokenize"], availability: "enabled",
                 //    verification: "unverified", verificationError: null, attributes: [] }]
zh?.dimensions;  // [{ dimension: "tokenize", availability: "enabled", verification: "unverified", ... }]
```

Dimension semantics are per call, not per pipeline: `spell/zh` declares `check` against `dict-jieba` and `suggest` against that same dictionary plus the confusion set and the pinyin table, because the three units answer different questions - segmentation, wrong-word lookup, and "what else sounds like this". What that split does and does not promise is spelled out under [Chinese spelling](#chinese-spelling).

`rewrite/en` appears in the same report with one `host-supplied` pending dimension and no assets, for the same reason `lid` does: the three files arrive at `load()`, so there is no packaged unit to aggregate and the report cannot know whether a model is loaded. The row exists so that "no weights are packaged" is not read as "no rewriting here" — the capability is compiled in, and `rewrite()` throws `NOT_LOADED` until a caller supplies an artifact. Which artifact to supply is the caller's call, with `benchmarks/seq2seq-gec/` as the evidence.

Two things the report deliberately does not claim:

- **`analyzeFeatures` / `generateFeatures` / `paradigmFeatures` are declarations, not a combination validator.** A feature appears in the list when the dimension participates in at least one working path; it does not mean that any two listed features compose: `inflector/en` lists `Degree`, `Number`, `Person`, `Tense` and `VerbForm`, and asking for `{Number: "Sing", Tense: "Past"}` still fails, because no slot has both. The lists come from the manifest (`features` per dimension) into their own compiled table, so a feature cannot be listed for a dimension the language does not ship, and a language with no working path lists nothing. `paradigmFeatures` is empty for English even though `paradigm()` works: the slots are enumerated by the table, not requested by feature, so there is no feature list to declare.
- **`verified` is a per-process observation, not an integrity guarantee.** On Android the bytes are extracted into the app cache and re-verified against the manifest hash by `ExtractedAssetCache`; on iOS they are read from the bundle. Either way, a file can still change after this report is taken. Use it to decide what to call, not as an audit record.

`attributes` is the manifest's per-unit switch map, flattened to `name=value` strings and sorted by name; numbers keep their JSON literal rather than going through a double. Both shipped units declare `{}` today, so the array is empty for real builds: it is data-driven, not a field that is structurally incapable of carrying a value. `yoFolding`, `paddingSide` and similar switches change results, they are covered by the manifest digest, and a caller comparing two builds needs to see them.

`indexRevision` is the revision of the index table a component ships, derived from the packaged bytes with the same `deriveIndexRevision(normalizationOrder, unicodeVersion, lowercaseMappingDigest, tableSha256)` the object layer uses. `inflector` has one, and it covers two files: `paradigm.bin` and, when the build ships it, the `en_US.dic` headword list the analyzer consults for ambiguous spellings - a table-only build and a table-plus-list build answer differently, so their revisions must differ too; `tokenizer`, `spell`, `cjk-spell` and `textrank` do not, and `null` there means "this component has no index", not "not computed yet". This is the *build's* identity; `TextInflector.indexInfo()` and `TextLemmatizer.indexInfo()` report the *instance's*, which can differ once a caller loads their own table.

The headword list is a dependency of the analysis path, not of a capability dimension, and the distinction is deliberate: `dimensions` means "without this unit the dimension has no path", which is false here — rules plus table still answer without the list, so listing `dict-spell-en` there would report `inflector/en` as unavailable on a build that works. What the runtime does instead is refuse the *silent* version of that degrade. A bundle that declares the unit and cannot produce the bytes fails `load()`; the analyzer never starts up with a different tie-break behind the same identity. A build that ships no bundle (the desktop test host), or a manifest generated without the unit, analyzes with the table alone. Both states are visible afterwards: `indexInfo().dictionaryDigest` folds the list in when there is one, so the two cannot report the same value, `indexInfo().headwordList` states which of the two it is in words (`false` = table alone, `true` = table plus list; the lemmatizer always reports `true`, because its dictionary *is* its word list), and `capabilities().indexRevision` is computed from the manifest's files rather than from what a process happened to read. What is *not* possible is a shipped package arriving in the second state by accident, and a failed `load()` is not a dead end: the load state comes back to `Idle` when the read throws, so `isLoaded()` stays `false` and the same object accepts another `load()` once the packaging is fixed — it does not answer `LOAD_IN_PROGRESS` for the rest of its life.

## Installation

```sh
yarn add @react-native-nitro-onnx/text @react-native-nitro-onnx/core \
  @react-native-nitro-onnx/runtime-ios @react-native-nitro-onnx/runtime-android
cd ios && bundle exec pod install
```

Requires `react-native >= 0.78` and `react-native-nitro-modules >= 0.35.8`.

`@react-native-nitro-onnx/core` must be listed in the host `package.json`: `text` depends on core directly in both the podspec and Gradle, and RN autolinking does not follow transitive dependencies, so leaving it out fails the Android build immediately with a missing `:react-native-nitro-onnx_core`. `runtime-ios` / `runtime-android` provide ONNX Runtime; install the one matching your target platform. On Android `runtime-android` also has to be a direct dependency: its AAR owns `libonnxruntime.so`, and autolinking does not follow transitive dependencies (the Gradle script stops with an explicit message when the module is missing).

## Quick start

```ts
import { getOnnxText } from "@react-native-nitro-onnx/text";

const text = getOnnxText();

// tokenizer: offsets and wordIds are what downstream tasks build on
const tokenizer = text.createTokenizer();
await tokenizer.load({
  tokenizer: { path: "/data/tokenizer.json", base: "absolute" },
  padding: { side: "right", tokenId: 0 },
  truncation: "longest",
  maxTokenLength: 128,
});
const batch = await tokenizer.encode(["on-device inference means bundling the model into the app"]);
const words = await tokenizer.segment(["on-device"]);

// embeddings + similarity
const encoder = text.createEncoder();
await encoder.load({
  task: "embedding",
  model: { path: "/data/mini-lm.onnx", base: "absolute" },
  tokenizer: { tokenizer: { path: "/data/tokenizer.json", base: "absolute" }, padding: { side: "right", tokenId: 0 } },
  inputs: { inputIds: "input_ids", attentionMask: "attention_mask" },
  outputs: { tokenEmbeddings: "last_hidden_state" },
  pooling: "mean",
  normalize: true,
  maxSequenceLength: 256,
  maxBatchSize: 8,
  dynamicBatch: true,
  dynamicSequence: true,
});
const embedding = await encoder.encode(["hello world"]);
const score = await encoder.similarity("hello world", "goodbye world");

// classification
const classifier = text.createClassifier();
await classifier.load({
  task: "classification",
  model: { path: "/data/cls.onnx", base: "absolute" },
  tokenizer: { tokenizer: { path: "/data/tokenizer.json", base: "absolute" } },
  inputs: { inputIds: "input_ids", attentionMask: "attention_mask" },
  outputs: { logits: "logits" },
  id2label: ["negative", "positive"],
  maxSequenceLength: 128,
  maxBatchSize: 8,
  dynamicBatch: true,
  dynamicSequence: true,
});
const labels = await classifier.classify(["I love this movie"], { topK: 2 });

// NER: results are UTF-16 slices of the input
const ner = text.createNer();
await ner.load({
  task: "ner",
  model: { path: "/data/ner.onnx", base: "absolute" },
  tokenizer: { tokenizer: { path: "/data/tokenizer.json", base: "absolute" } },
  inputs: { inputIds: "input_ids", attentionMask: "attention_mask" },
  outputs: { logits: "logits" },
  id2label: ["O", "B-PER", "I-PER"],
  labelScheme: "bio",
  maxSequenceLength: 128,
  maxBatchSize: 4,
  dynamicBatch: true,
  dynamicSequence: true,
});
const entities = await ner.extractEntities(["Alice Smith founded Acme"]);

// language detection / spelling / autocomplete / summarization
const lid = text.createLanguageDetector();
// minLength counts extended grapheme clusters (visible characters) and defaults to 10.
await lid.load({ model: { path: "/data/lid.176.ftz", base: "absolute" } });
const language = await lid.detect("今天天气不错");

// per sentence: the segmenter owns sentence bounds, the detector only classifies
const segmenter = text.createSentenceSegmenter();
await segmenter.load({ language: "en" });
const spans = (await segmenter.segment(["Hello there. ¿Cómo estás?"]))[0];
const perSentence = await lid.detectSentences("Hello there. ¿Cómo estás?", spans);
// perSentence.sentences[0].text === "Hello there." and .language === "en"
// .status tells you why a row has no language: "below-min-length" or "no-prediction"

const spell = text.createSpellChecker();
// No paths: the packaged en_US pair is the default. Pass `dictionaries` to use
// your own .aff/.dic instead; an empty array is CONFIG_INVALID, not "none".
await spell.load({ language: "en" });
const suggestions = await spell.check("speling");

const completer = text.createCompleter();
await completer.load({ dictionary: { path: "/data/words.txt", base: "absolute" }, maxCandidates: 10 });
const candidates = await completer.complete("on-dev", { limit: 5 });

const summarizer = text.createSummarizer();
await summarizer.load({ maxSentences: 3 });
const summary = await summarizer.summarize(article, { maxLength: 120 });
```

Every object exposes `load()` / `isLoaded()` / `unload()`; after `unload()`, `isLoaded()` is `false` and task methods reject with `NOT_LOADED`. The state is decided before the arguments: `load()` on a loaded object rejects `ALREADY_LOADED` and `load()` during an unload rejects `LOAD_IN_PROGRESS`, whatever config the call carries, so a second `load()` is not a config validator. Config errors (`CONFIG_INVALID`, `FEATURE_UNAVAILABLE`, `LANGUAGE_UNAVAILABLE`) belong to a call that could actually load, and a load that throws one leaves the object `Idle` and retryable. The two exceptions have no `ALREADY_LOADED` at all: `TextSummarizer.load()` re-commits config and is idempotent, and the tokenizer stub rejects every call in a build without the tokenizer.

The TypeScript facade hedges the same configs a second time, before the native call, to keep an obviously bad argument from paying a Promise hop. That is a second validator with the same failure mode, so all twenty handles open `load()` with `assertNotLoaded()`; `npm run check:load-order` enforces both sides. The hedge cannot see `Loading` or `Unloading`, so an invalid config plus an in-flight load still surfaces as `CONFIG_INVALID` instead of `LOAD_IN_PROGRESS` — the native side is authoritative, and the facade only ever shortens the path to an answer the native side would give.

`detect()` keeps its document-level shape: a ranked list of `{ code, score, lowConfidence }`. `detectSentences()` returns one row per span plus a `provenance` object (`modelArtifactDigest`, `minLength`, `graphemeRevision`, `algorithm`) so a recorded result can be traced back to the exact model bytes and counting rules that produced it.

### Language detection semantics

`detect()` and `detectSentences()` answer different questions, so they report "not sure" differently:

| Case | `detect()` | `detectSentences()` |
|---|---|---|
| input below `minLength` | runs anyway, `lowConfidence: true` | model skipped, `status: "below-min-length"`, `language`/`confidence` `null` |
| model ran, label outside the code map | `code: "und"`, `lowConfidence: true` | `status: "predicted"`, `language: "und"` with the model score |
| model ran, returned no label at all | `results: []` | `status: "no-prediction"`, `language`/`confidence` `null` |

`status` is what separates the last two rows: `language` alone cannot, because both used to be `null`. The third row is real — fastText drops every out-of-vocabulary token, so a span made only of words the model never saw (or only emoji) yields no prediction at all.

Spans must fall on **code point** boundaries, not just inside the string: a span ending between the two UTF-16 units of an emoji is rejected with `INVALID_INPUT` rather than snapped, because `text.slice(start, end)` would hand back a lone surrogate while the native slice cannot. Splitting a *grapheme cluster* (for example between a base character and its variation selector) is allowed — the slice is still exact.

## Semantic matching

`createSemanticMatcher()` answers "does this answer say the same thing as any of these references?" with a cross-encoder NLI model. It is not an embedding comparison: every (answer, reference) pair runs through the model in both directions, and the worse direction wins, so a one-sided entailment cannot pass as a match.

```ts
const matcher = text.createSemanticMatcher();

await matcher.load({
  references: ['The cat sat on the mat.', 'The dog ran on the mat.'],
  nli: {
    task: 'nli',
    model: { base: 'bundle', path: 'dep/nli.onnx' },
    tokenizer: { tokenizer: { base: 'bundle', path: 'dep/tokenizer.json' }, padding: { tokenId: 0 } },
    inputs: { inputIds: 'input_ids', attentionMask: 'attention_mask' },
    outputs: { logits: 'logits' },
    id2label: ['entailment', 'neutral', 'contradiction'],
    maxBatchSize: 2,
    dynamicBatch: false,
    dynamicSequence: true,
    maxSequenceLength: 256,
  },
});

const result = await matcher.match('A cat was sitting on the mat.');
// result.label            'equivalent' | 'partial' | 'contradiction' | 'unrelated'
// result.bestReferenceIndex  absent when nothing was judged
// result.perReference     one row per reference, in the order you passed them
```

Three things the result says about itself:

- `truncation` is per side, and `truncationPolicy` echoes what was asked for. A pair that did not fit is still judged — cut, and reported as cut — instead of being rejected.
- `thresholds.source` is `call` when you passed `thresholds`, `builtin` otherwise. There is no `catalog` source yet: no model catalog ships with this package, so `provenance.catalogId` and `provenance.catalogEntryDigest` are empty strings rather than a plausible-looking id.
- `provenance.nliArtifactDigest` and `provenance.tokenizerDigest` are SHA-256 over the bytes actually read at `load()` time. The model is read once: the same buffer is hashed and handed to ONNX Runtime, so the digest identifies the bytes that produced the session rather than "whatever the path pointed at next".

Labels in `id2label` are matched by name, case-insensitively; the model's own class order does not matter, but all three names must be present exactly once, or `load()` fails with `CONFIG_INVALID`. `maxSequenceLength` is the shared budget for the two sides — the split follows `truncationPolicy`, and `'error'` turns a too-long pair into `INPUT_TOO_LONG` instead of a cut.

A blank answer is not an error: it returns `label: 'unrelated'`, `score: 0`, no `perReference` rows, and no `bestReferenceIndex`.

## Morphology: `createInflector()`

`createInflector()` answers two separate questions for English: what readings does a surface form have (`analyze`), and what is the surface form for a lemma plus a set of grammatical features (`generate`).

```ts
const inflector = text.createInflector();
await inflector.load({});                       // packaged dict/en/paradigm.bin

await inflector.analyze('The heroes walked.');
// [{ text: 'heroes', start: 4, end: 10, analyses: [
//     { lemma: 'hero', upos: 'NOUN', features: { Number: 'Plur' }, source: 'dict' } ] },
//  { text: 'walked', ... two rule readings, Tense=Past with VerbForm=Fin and Part }]

await inflector.generate('walk', { Tense: 'Past', VerbForm: 'Fin' });   // 'walked'
```

**This is not a morphological analyzer, and the rules are not a model of English orthography.** Irregular forms come from a table of 225 lemmas that ships with the package. Everything else is generated by suffix rules: `-s` / `-es`, `-ed`, `-ing`, `-er` / `-est`, with a CVC consonant-doubling heuristic, a silent-`e` drop, and `y → ies`.

The table and the rules are **merged, not ranked**. `analyze()` always runs both and reports every reading it can justify, so `axes` comes back as both `axe` (table) and `ax` (rule), and `leaves` as both `leaf` (table) and `leave` (rule). A table entry only outranks a rule reading when the two collide on the same `(lemma, upos, features)` triple — the table is listed first, so it wins that tie. Merging on the triple and not on the surface string is the point: `cut` is genuinely both the base form and the past tense.

Those heuristics cover common vocabulary and nothing more. The doubling rule is "final CVC, and exactly one vowel letter in the whole word", which gets `stop → stopped` right and, by luck rather than by knowing stress, leaves `visit` / `open` / `enter` alone — but it **fails to double the stress-final polysyllables**: `prefer → prefered`, `occur → occured`, `panic → paniced`. There is no stress model and no exception list, and `check-paradigm.mjs` still refuses a table entry that merely repeats what the rules already produce. Etymology is likewise out of reach: `die → dying` and `lie → lying` are table entries precisely because no suffix rule derives them.

Merging cuts both ways, and the noise that shows up is documented rather than hidden: because an `-s`/`-z` stem's `-es` is indistinguishable from a silent `e` plus `-s` by spelling alone, `cases` yields `case` and `cas`, `houses` yields `house` and `hous`, `loaves` yields `loaf` and `loave`, and `goes` yields `go` (verb) and `goe` (noun). Fewer readings would mean guessing which one the text meant.

`analyze('walk')` returning zero readings is the designed answer: an uninflected base form has no reading of its own, and without a shipped word list the inflector cannot tell "a word with no inflection" from "not a word", so `generate()` never raises `LEMMA_NOT_FOUND` for English — it validates the input shape (`CONFIG_INVALID` for empty, numeric, non-ASCII, or hyphen-edged input) and generates what the rules say.

Two structural limits worth knowing before reading a result:

- **Feature lists are "participates in at least one path", not a combination validator.** `capabilities()` reports `Degree, Number, Person, Tense, VerbForm` for `inflector/en`; asking for `{ Number: 'Sing', Tense: 'Past' }` still fails, because no slot carries both. The per-slot combinations are a fixed table of eight, not a product of the listed features.
- **The reverse index is a sorted vector rebuilt at `load()`.** Lookup is `lower_bound`, insertion is a shift, so building is `O(n²)` in the worst case over entries. At the shipped 225 entries that is invisible; it stops being invisible somewhere around 10⁴–10⁵ entries, where the shape would need to change rather than the constant.

### `paradigm(lemma)`

`paradigm()` returns the form table for **one lemma**, grouped by part of speech, one entry per slot. This is the actual output for `go`, rule-synthesised group included:

```ts
await inflector.paradigm('go');
// [{ upos: 'NOUN', basis: 'rule', forms: [
//     { features: { Number: 'Sing' }, form: 'go',  source: 'rule' },
//     { features: { Number: 'Plur' }, form: 'gos', source: 'rule' } ] },
//  { upos: 'VERB', basis: 'dict', forms: [
//     { features: { VerbForm: 'Inf' },                     form: 'go',    source: 'dict' },
//     { features: { Tense: 'Past', VerbForm: 'Fin' },      form: 'went',  source: 'dict' },
//     { features: { Tense: 'Past', VerbForm: 'Part' },     form: 'gone',  source: 'dict' },
//     { features: { VerbForm: 'Ger' },                     form: 'going', source: 'rule' },
//     { features: { Number: 'Sing', Person: '3', ... },    form: 'goes',  source: 'rule' } ] }]
```

- **Keyed by lemma, not by surface form.** `paradigm('better')` is `[]`, not the paradigm of `good`; `paradigm('went')` is `[]` too. `analyze()` is the way to get from a surface form to a lemma, and it is the caller's job to chain the two.
- **Merged per slot, not per string.** For each slot the table entry wins if one exists, otherwise the rule output is used — so each `form` is exactly what `generate()` returns for those features, which the tests assert slot by slot.
- **`basis` is computed per lemma + part of speech, and has exactly two values.** `'dict'` means the table records at least one slot for that lemma and POS, `'rule'` means every slot in that group was derived. A POS the table only partly covers still reports `'dict'`, with the gaps filled by rules. There is no `complete` and no `invariant`.
- **Base-form features follow the POS**: `{ Number: 'Sing' }` for nouns, `{ VerbForm: 'Inf' }` for verbs, `{}` for adjectives — what `generate()` expects.
- **Nouns and verbs are always described; adjectives only when listed.** `-s` and `-ed` are productive from any lemma, so `go` also reports a `NOUN` group and `good` a `VERB` group (`gooded`, `gooding`); `basis: 'rule'` is the only warning that nothing in the data backs them. Comparatives are not productive from spelling alone — no stress, no syllable count — so an adjective the table does not list gets no `-er`/`-est` group at all rather than a synthesised one. `generate()` refuses the same two slots with FEATURE_UNAVAILABLE: `paradigm('beautiful')` has no ADJ entry and `generate('beautiful', { Degree: 'Cmp' })` throws, which is the consistency the slot-by-slot tests check. A listed adjective still answers from the table (`good` → `better`).
- **Invariant words are still a data gap.** `sheep`, `deer`, `series` have no entry, so their paradigm is `[]` rather than a one-slot table. The table is where they belong; the rules cannot invent them.

## Rewriting: `createRewriter()`

`createRewriter()` runs one fixed seq2seq task — sentence rewriting, the shape a GEC model needs — through an encoder-decoder pair. It is **not** a text generator: there is no `generate(prompt)`, no sampling, no temperature and no top-k. The caller passes a sentence, not a prompt.

There are **no plans to support autoregressive LLMs** in this package: no chat-completion API, no prompt-based free-form generation, no beam/sampling decoder beyond this fixed rewriter, and no retained multi-turn KV-cache. The encoder-decoder path exists for this single task; larger generative models are out of scope.

```ts
const rewriter = text.createRewriter();
await rewriter.load({
  encoder: { path: '/models/gec-t5-small/encoder.onnx', base: 'ABSOLUTE' },
  decoder: { path: '/models/gec-t5-small/decoder.onnx', base: 'ABSOLUTE' },
  tokenizer: { path: '/models/gec-t5-small/tokenizer.json', base: 'ABSOLUTE' },
  // From the model catalog. None of these has a default: `decoderStart: 0` is
  // correct for T5 and wrong for models that start from a bos id.
  specialTokens: { decoderStart: 0, eos: 1, pad: 0 },
  vocabSize: 32128,
  maxLength: 128,
  maxNewTokens: 32,
  // No prefix: a GEC fine-tune takes the bare sentence. This field exists for
  // checkpoints like mT5-small that need a task tag, not for every model.
});

await rewriter.rewrite('She go to school every day .');
// { text: 'She goes to school every day.', truncated: false, decodeFailed: false,
//   guard: 'none' }
```

`promptPrefix` is concatenated to the sentence verbatim, with no separator added: `''` means the bare sentence, and `'grammar:'` would need its own trailing space. A prefix on a model that was not trained with one turns the correction into a translation of a task tag — measured on `Unbabel/gec-t5_small`, prefixing produced `'Grammar: She goes to school every day.'` where the plain input produced the correction.

Four outcomes, and they are deliberately not one value:

| Situation | What happens |
|---|---|
| decoder emits `eos` | `{ text, truncated: false }` |
| decoder hits `maxNewTokens` | `text` is **the input**, `truncated: true` |
| `cancel()` during the run | rejects with `REQUEST_CANCELLED`; no partial sentence |
| peak memory over `memoryBudgetBytes` | rejects with `MEMORY_LIMIT_EXCEEDED`; no partial sentence |

A truncated decode is not "a shorter correction" — it is an unknown one — so it falls back to the original sentence and says so. Cancellation is not a result at all: returning the original text there would tell the caller "nothing needed changing" when the truth is "we stopped". Both fallbacks share one rule: `text` is only ever a rewrite that actually finished.

The budget check itself is `maxNewTokens × vocabSize × 4`, and every dimension product in the package is now computed with a checked multiply (`cpp/model/CheckedSize.hpp`) instead of a plain `*`. The 32-bit Android ABIs are the reason: `size_t` is 32 bits there, so a configuration that reads as legal — a 32k vocabulary with a 128k token cap — wraps to a small number, and the check then passes for an allocation that cannot exist. The overflow carries the caller's own error code: `MEMORY_LIMIT_EXCEEDED` for the estimate, `MODEL_CONTRACT_MISMATCH` for the logits shape, `INFERENCE_FAILED` for the other engines' `byteSize` comparisons.

### The output guard

One rule runs on a decode that finished, and `guard` says whether it fired:

| `guard` | Meaning |
|---|---|
| `none` | the model's own text came back untouched — also what both fallbacks report, because there the text is the input |
| `trailing-ellipsis` | the artifact ended the sentence with a `...` the source did not have, and it was removed |

The rule exists because of a measured artifact defect, not a theory about model output: both `t5-efficient` checkpoints end corrections with a stray `...` (`If I see him, I will tell him...`), on both fp32 and int8 — one sentence out of 34 for mini, one for tiny. Stripping beats rejecting there — the rest of the sentence is right — and the ellipsis never goes when the *source* ends in one, since that is the author's punctuation and removing it would be the package editing their text. The strip puts the sentence period back instead of leaving `him` behind: the ellipsis stood where a period belongs.

What the guard deliberately does **not** do is judge over-correction. `gec-t5_small` turned `They have been waiting for an hour .` into `had been`, and no lexical rule distinguishes that from a real fix; a length or similarity threshold would fire on legitimate rewrites and reject them, trading a visible wrong answer for an invisible missing one. That threshold belongs to the caller, and the benchmark README states which builds need one.

`decoderStart`, `eos` and `pad` come from the model catalog, not from the tokenizer's special-token table: the same `</s>` is a decoder start in one family and a separator in another, and a wrong `decoderStart` does not fail — it generates a different sentence. `load()` rejects `decoderStart === eos` and any id outside `vocabSize`, and the decoder graph's logits width is checked against `vocabSize` on every step.

### What is measured, and what is not

The package ships no weights, so choosing a checkpoint is the caller's decision — `benchmarks/seq2seq-gec/` exists to make that decision evidence-based rather than a paraphrase of a model card. It holds a generated `results.json` (bytes, digests, latency, scores, decode defects) and a README that reads the table; every number comes from the scripts below, and the reproduce commands are in that README.

Three checkpoints were exported end to end (`scripts/export-seq2seq-onnx.py`) and quantized (`scripts/quantize-seq2seq-onnx.py`) in both dtypes:

| Checkpoint | Params | License | fp32 pair | int8 pair (MatMul+Gather) |
|---|---|---|---|---|
| `Unbabel/gec-t5_small` | 60M | Apache-2.0 | 374,015,022 | 94,129,391 (25.2%) |
| `visheratin/t5-efficient-mini-grammar-correction` | 24M | MIT | 223,854,289 | 56,390,079 (25.2%) |
| `visheratin/t5-efficient-tiny-grammar-correction` | 16M | MIT | 128,356,017 | 32,507,069 (25.3%) |
| `vennify/t5-base-grammar-correction` | 220M | **CC-BY-NC-SA-4.0** | — (not exported) | — |
| `grammarly/coedit-large` | 770M | **CC-BY-NC-4.0** | — (not exported) | — |

The two non-commercial rows are listed to be ruled out, not to be weighed: a correction feature shipped inside an app is a commercial use, and a licence that forbids it is not a trade-off against quality.

`Unbabel/gec-t5_small` is the one this section's example uses, and the artifact the parity claims below were run on:

| Artifact | Bytes | SHA-256 |
|---|---|---|
| `encoder.onnx` (fp32, opset 17) | 141,454,760 | `2b094f207f5db4f3b1df5e35b0bc04f95ad082f944e3f1c76cc1de9fd0b828c1` |
| `decoder.onnx` (no past, fp32) | 232,560,262 | `6c61f583d6c72c280e73b14429072ed4c1f24cfea8a42451e32541bb9965badc` |
| `encoder.onnx` (int8) | 35,582,577 | `3348f6a50d09b7e5fd6edb96effe5d76d1df219c3f515745a24e2218facf2da9` |
| `decoder.onnx` (int8) | 58,546,814 | `132a5611a2ee5fddba7510d9996d6159f954d1d0bc402a9e9984aa26831b4af4` |

`visheratin/t5-efficient-tiny` was exported and quantized the same way and loads through the same path; its int8 pair (11,543,978 + 20,963,091 bytes) is what the device probe below runs, and its digests are
`35ca93ffbee550fd792f045ab805cb6c8a3dcf603b24605b442b6d2c6d5adf6b` (encoder) and
`6fb7f866a08715ab1cd1497f7ffbc174e01be003b3066f3b983c89c8d310431e` (decoder). The two checkpoints share one `tokenizer.json`: same SentencePiece vocabulary, same digest, different weights.

- **The fp32 decode matches the reference.** Greedy output over the ONNX graphs equals `model.generate(..., num_beams=1, do_sample=False)` id for id on the export's three probe sentences. That is all "token parity" claims: same weights, same tokenizer, same dtype, same decode settings, same execution environment.
- **The int8 decode matches the fp32 decode, on all ten sentences the quantizer probes — for `gec-t5_small` and `t5-efficient-tiny`, and not for `t5-efficient-mini`.** `quantize-seq2seq-onnx.py --check` compares ids, not text: text can coincide while ids diverge, and ids are what the decoder actually produced. On mini the check fails at `The cat sleep on the mat .`, which decodes to `slept` at fp32 and to `sleeps` at int8, and it fails the same way with `--op-types MatMul` (130 MB) as with `MatMul,Gather` (56 MB), so the flip comes from the transformer weights rather than the embedding table. This is why the check is per-artifact and exits non-zero: "int8 is fine" is a property of a build, not of the technique.

  What that failure does **not** mean is that int8 got worse there. The sentence has no time adverbial, so `slept` and `sleeps` are both correct English and the pick is a coin toss the fp32 weights happened to win differently. Add the adverbial and every build — mini fp32, mini int8, tiny int8, `gec-t5_small` — returns `slept` for `... last night` and `sleeps` for `... every day`. A parity break on an ambiguous sentence is evidence of a thin argmax margin, not of a wrong answer, and the two must not be reported as one thing. Where mini int8 does lose a sentence it is elsewhere: `There is three book on the table .` keeps `is` (below).
- **`Gather` is in the quantization type list on purpose.** Dynamic quantization quantizes `MatMul` weights and leaves the embedding `Gather` at fp32 unless asked. On mT5-small, MatMul-only took 1.71 GB to 1.20 GB (70%) — the transformer shrank while the 1 GB of embedding tables did not, so the number looked like a result and was mostly the untouched part. MatMul+Gather took the same pair to 0.43 GB (25%). Same story on every T5 export above: ~25% of fp32, not ~70%.
- **`google/mT5-small` is an architecture probe, not a GEC model.** It is a span-corruption pretrained checkpoint: given `grammar: ...` it emits exactly one `<extra_id_0>` and stops. It proved the encoder-decoder wiring, the int64 graph inputs and the decode loop; it says nothing about correction quality. Its 1.7 GB fp32 / 0.43 GB int8 numbers are in this bullet and nowhere else, so they cannot be mistaken for a shippable artifact.
- **Size is not the discriminator; what the model does with a sentence is.** The screening run behind `benchmarks/seq2seq-gec/results.json` (24 sentences with one defensible correction each, 10 already correct, greedy, one thread) scores `gec-t5_small` at 24/24 on both dtypes, `t5-efficient-mini` at 23/24 fp32 and 22/24 int8, `t5-efficient-tiny` at 21/24 on both. Two sentences are decoded and printed but never scored — `The cat sleep on the mat .` and `There is many people in the room .` accept more than one reading — because scoring them measures the grader's preference; the benchmark README explains that mistake and the disambiguated cases that replaced it.

  Two properties of that table are worth carrying up here, because they change what a caller has to build around the model rather than which model they pick. Both `t5-efficient` checkpoints append a stray trailing `...` (`If I see him, I will tell him...`) on both dtypes and leave `There is three books` unfixed; `gec-t5_small` never does either, and its single miss is the opposite error — over-correcting a correct tense (`They have been waiting` → `had been`). So the choice is not "biggest score wins": one family needs a punctuation guard, the other needs a correction-confidence guard, and the benchmark README states both.
- **Weights are never bundled.** Every path above is a `load()`-time path chosen by the caller; the package carries no `.onnx` and no model licence obligation. What ships is the reader, and what the reader needs from the catalog is digests. That is why this section reports measurements instead of naming a default artifact — there is no default to name.

### GEC acceptance, as definitions

| Metric | How it is computed | Threshold |
|---|---|---|
| sentence EM | corrected text equals gold, per sentence | ≥ 95% **of baseline** (relative) |
| sentence GLEU | `nltk.translate.gleu_score.sentence_gleu`, 1–4 grams, lowercase then whitespace split with punctuation split out, per-sentence then macro-averaged, max over references | ≥ 98% **of baseline** (relative) |
| over-correction rate | sentences changed by the model where gold equals the input, over all such sentences | ≤ baseline **+ 2 pp** (absolute) |

The two units are not interchangeable: a baseline of 3% over-correction at 4.8% actual fails the +2 pp rule even though it reads as "under 5%".

#### The baseline that exists

`assets/gec-eval-config.json` is hand-reviewed; `assets/gec-baseline.json` is the **output** of `scripts/gen-gec-baseline.py --dir <artifact-directory>` and is never edited by hand. `tests/gec_baseline_test.mjs` fails if the two drift apart, if the eval set's digest moves, if the GLEU implementation stops being pinned to a version, or if the over-correction threshold starts reading as a percentage.

`gec-t5_small` fp32, `CPUExecutionProvider`, 1 thread, greedy, two independent runs agreeing exactly:

| Metric | Value | Threshold |
|---|---|---|
| sentence EM | 33/34 = 0.9706 | ≥ 95% relative |
| sentence GLEU | 0.9921 | ≥ 98% relative |
| over-correction | 1/10 = 0.1000 | ≤ +2 pp absolute |

The one miss is the known one: `They have been waiting for an hour .` → `had been`, a correct sentence changed. That is why the over-correction rate is a separate row rather than a footnote — 33/34 EM and 10% over-correction describe the same build.

What the number is **not**: 34 scored sentences means one sentence moves EM by 2.9 points, so this baseline distinguishes "the decode loop broke" from "the decode loop still works", not "this checkpoint is good". The eval set is the same 36 sentences the benchmark uses, promoted to a fixture so both score the same text; a larger set has to be generated, and the baseline regenerated when it lands — rescaling is not an option.

To re-baseline after a reviewed config change, delete `assets/gec-baseline.json` and run the script again. The script refuses to overwrite a baseline whose `inputsHash` differs, because "the numbers changed" and "the inputs changed" must not be the same event.

## Tokenizer compile flag

`ONNX_TEXT_TOKENIZER` decides whether the tokenizer component is compiled into the package:

| Value | Behavior |
|---|---|
| unset / `all` | compile the tokenizer adapter (default) |
| empty string / `off` / `none` / `0` | skip it; every `TextTokenizer` method rejects with `UNSUPPORTED_TASK` |

- iOS reads this variable during `pod install`, so changing it **requires re-running `bundle exec pod install`**.
- Android reads it during Gradle configuration (`ONNX_TEXT_TOKENIZER=off ./gradlew assembleDebug`).
- Desktop CMake: `-DNITRO_ONNX_TEXT_TOKENIZER=off`.

With the tokenizer compiled out, the host tokenizes on its own and uses the ids entry points:

```ts
// every row must be the same length; attentionMask can be omitted (all ones by default)
await encoder.encodeIds({ ids: [[5, 200, 3, 102]], attentionMask: [[1, 1, 1, 1]] });
await classifier.classifyIds({ ids: [[5, 200, 3, 102]] }, { all: true });

// NER / POS results are slices of the input text, so they also need the text,
// word boundaries, and UTF-16 offsets
const spans = new Int32Array([0, 5, 6, 11]); // [batch, seq, 2], UTF-16 units
await ner.extractEntitiesIds(
  { ids: [[5, 200]], wordIds: [[0, 1]], texts: ["Alice Smith"], offsets: spans.buffer },
  { aggregation: "first" },
);
await pos.tagIds({ ids: [[5, 200]], wordIds: [[0, 1]], texts: ["Alice Smith"], offsets: spans.buffer });
```

`-1` in `wordIds` marks a special or padding position and is skipped wholesale; real words are numbered from 0, so the same buffer `TextTokenizer.encode()` produced can be passed in unchanged. Consecutive positions sharing a `wordId` are aggregated into one word according to `aggregation`.

The sentinel is `-1` rather than `0` because `0` is a legal first word: while the two shared a value, every row silently lost its first word. An `Int32Array` holds `-1`, so "no word" never has to borrow a real index.

When the tokenizer is compiled in, these methods reject instead, and `availableComponents()` no longer reports `tokenizers`. `extractEntitiesIds` / `tagIds` additionally require `texts`, `wordIds`, and `offsets`, otherwise they reject with `INVALID_INPUT`.

## Runtime data

| Component | Required input |
|---|---|
| tokenizer | `TextTokenizerConfig.tokenizer` → `tokenizer.json` |
| segmentation (`segment()`) | bundled: `dict-jieba` (nothing to pass). Override with `config.jieba.dict` / `.hmm`, `userDict` optional |
| encoder / classifier / ner / pos | `model` → `.onnx` |
| language detection | `model` → fastText `lid.176.ftz` |
| spelling | `dictionary.aff` / `dictionary.dic` as a pair |
| autocomplete | `dictionary` → `word [freq [tag]]` text |

`ModelPath.base` accepts `absolute` / `resource` / `bundle` / `asset`. On iOS, `resource` / `bundle` resolve to real paths; on Android, `asset` is read out and copied into the app cache once.

### Bundled assets

The Chinese dictionaries ship with the package and are the default for `segment()`, `createPunctuator()` and readability's `wordSegmentation: "jieba"` — passing `jieba` is only needed to override them. The set is described by `assets/assets-manifest.json`, which lists every file with its size and SHA-256 and is covered by `assetsManifestDigest`.

How the files reach the loader differs by platform, and the difference is the reason this is one component rather than a path convention:

- **iOS** — `NitroOnnxTextAssets.bundle` is copied into the app, so a bundle resource already is a file. Files are used in place; the first access verifies size and SHA-256, later accesses reuse that verdict (the bundle is immutable for the life of the process).
- **Android** — an APK asset has no filesystem path, and cppjieba opens dictionaries with `ifstream`. The bundle is extracted once into `<cacheDir>/nni-text-assets/<unit>-<key>/…`, written through a temp file, `fsync` and `rename`, and reused afterwards; a truncated copy is detected by size and re-extracted.

Override the defaults by passing `config.jieba`. The English spell pair travels the same way: `dict/en/en_US.aff` and `dict/en/en_US.dic` are resolved through the bundle and used in place, so `spell.load({ language: "en" })` works with no paths and `spell.load({ language: "en", dictionaries: [...] })` uses yours instead. Nothing else in the package is bundled: the LID model, completion word lists, Chinese confusion-set data and every model weight stay runtime `ModelPath`s.

### Chinese stopwords

`dict/zh/stopwords.txt` (unit `dict-zh-stopwords`, 210 entries) is the default stopword table for `createKeywordExtractor()`, and it is a judgment call rather than a standard: the list keeps what carries structure — particles, pronouns, conjunctions, prepositions, interjections, demonstratives, negation and degree adverbs — and drops nothing that carries topic. Nouns, verbs and adjectives are deliberately absent, because `研究` or `用户` is precisely what a ranking is supposed to keep. `dict/zh/LICENSE-DATA` states the rule and the reasons.

Two behaviours are worth knowing before you replace it:

- **It is merged with the builtin table, not substituted for it.** The builtin table in `cpp/keyword/Stopwords.cpp` is also the only place English function words live, so replacing wholesale would make an English text keep `the` and `of` as keywords on a device while dropping them on a desktop build, where no bundle exists. Merging keeps mixed-language input behaving the same everywhere.
- **A bundle that declares the unit and cannot produce the bytes fails `load()`** with `ASSET_NOT_FOUND` / `ASSET_INTEGRITY_MISMATCH`, and the object returns to idle so a fixed package can be loaded again. A build without a bundle (desktop tests, a host with its own tree) just uses the builtin table. It never silently degrades from a list you thought you shipped to one you did not.

Multi-character entries are matched as spans, not as a tokenizer. `extract()` splits CJK per ideograph (`KeywordEngine.cpp`, `appendTokenTerms`), so before each ideograph becomes a candidate the run is checked for a stopword starting there — longest match first, up to the longest entry in the table. A span that matches (`我们`, `但是`, `为什么`) produces no candidate, and the ideographs around it keep their own UTF-16 offsets, so removing a span never shifts a neighbouring keyword. A span never crosses a word-splitter token boundary, which is why the entries are function words rather than phrases.

`load({ stopwords: { path: ... } })` replaces the whole effective table — packaged and builtin both — so a custom file is a complete answer, not an addition. If the list you want is not this one, these are the tables worth comparing against:

| Source | What it is | Licence |
|---|---|---|
| jieba `extra_dict/stop_words.txt` | the list jieba's own keyword extraction uses; closest to this package's segmentation | MIT |
| `stopwords-iso/stopwords-zh` | large union list (~1.3k entries) assembled from several public tables | MIT |
| HIT / Baidu / SCU lists | the three lists most Chinese NLP tutorials copy from | provenance unclear — verify before shipping |

The last row is not a recommendation to avoid them, it is a warning about paperwork: those lists circulate without a stated origin or terms, which is fine for an internal experiment and awkward in a store submission. Whichever you pick, what matters is that the choice stays visible: `load()` takes one file, and `capabilities()` shows `dict-zh-stopwords` in `keyword/zh`'s `assets`, with the unit's availability and whether its bytes were actually opened.

### English spelling

`en_US` ships because the alternative — every app re-vendoring the same 555 KB — is worse than one reviewed copy. The pair comes from LibreOffice's dictionaries repository at a pinned commit (SCOWL 2020.12.07 build), with both upstream notices reproduced in `dict/en/README-en_US.txt` and in this package's `NOTICE`.

It is a spell checker, not a grammar checker, and its ranking has a documented edge:

| input | candidates at `maxCandidates: 5` | first correct candidate |
|---|---|---|
| `recieve` | `receive`, `relieve`, … | 1st |
| `adress` | `address`, `dress`, … | 1st |
| `teh` | `tech`, `eh`, `meh`, `tea`, `ted` | `the`, 9th of 20 |

Hunspell's suggestion ranking favours phonetic neighbours, so for a transposition like `teh` the right word is outside the default five. Ask for more candidates (`maxCandidates: 20`) or put your own ranking in front; do not treat the first five as a UI-ready list. `cpp/tests/spell_bundled_test.cpp` pins all three rows, so the advice stays tied to the exact bytes that ship rather than to how Hunspell usually behaves.

### Chinese spelling

`spell/zh` ships what `suggest()` needs; what it does not do is decide what counts as an error in your text. All three tables are packaged - the pinyin table, the confusion set, and jieba's dictionary as the word list - so `load({ ranking: "lexicon" })` with no paths is a working checker on a device and `capabilities()` reports `suggest` as verified once the units resolve.

- `check()` reports a span only when the span is suspect on its own: a curated confusion row or a four-character span that is not a word but becomes one after a single homophone swap (`按步就般` → `按步就班`). It never reports ordinary text character by character. Almost every Chinese character has a homophone, so the naive rule - propose the homophone family of every character - turned `他们按步就班地推进项目` into eleven suggestions and no errors; the pinyin table refines suspects, it does not create them.
- A single character the lexicon does not know is the third rule, and it is **off by default**: `unknownCharacterCandidates: true` turns it on. The default is a decision with a number behind it - see "What the shipped tables actually do" below. Turn it on when the question is "is this glyph right" (names, OCR output, user-entered proper nouns); leave it off when proofreading a paragraph, because a rare character's homophone family is mostly common words. It is a load-time switch: one checker keeps one behaviour, so results and `capabilities()` cannot disagree mid-stream.
- The four-character limit is measured, not taste: at widths two and three the same rule fired on cross-word boundaries that happen to have a homophone twin (`地把` → `地霸`, `是一个` → `十一个`) and returned 517 suggestions over 431 KB of correct prose. From four characters up the same text returned six, two of them the `按步就般` mistake the rule exists for. A wider net needs a context model, which is `ranking: "lexicon+ngram"`, not more combinations.
- `confusion` and `pinyin` are each optional and default to the packaged file. Both absent is `CONFIG_INVALID` only on a build with no bundle (the desktop test host, or a host that brings its own dictionary tree); it is refused there rather than handing back a checker that loads and then always answers "no errors".
- `dict-zh-pinyin` is `dict/zh/pinyin.bin`: the 8105 characters of 《通用规范汉字表》, one reading each, tones as digits, `ü` written `v`. Readings come from Unihan 18.0.0 (`kTGHZ2013` for the character set, `kMandarin` for the reading) under the Unicode licence; `node scripts/gen-zh-pinyin.mjs --readings Unihan_Readings.txt` rebuilds it byte for byte. A character outside those 8105 gets no homophone candidates - the scope is modern text, not all of Unihan - and a polyphonic character keeps its most usual reading, because the engine keys a character to one syllable.
- `dict-zh-confusion` is 166 rows of `word<TAB>wrong<TAB>right<TAB>weight`. Every row is word-level on purpose. A character-level row fires on *every* occurrence of that character - including the correct ones - so a shipped default built from 在/再 or 的/地 would underline ordinary text. Hosts that want character-level coverage pass their own file; see the sources below.
- The lexicon is jieba's dictionary under its tokenizer name: one file, two readers, no second 3 MB copy. That is also where the ranking weight comes from. jieba's second column is a segmentation weight its author computed over a corpus and smoothed, not a per-million-word frequency: it orders candidates sensibly, and it must not be quoted as a corpus frequency. The reader takes two or three whitespace-separated columns and ignores the tag, so `CjkSpellConfig.lexicon` also accepts a plain `word<TAB>freq` file, which is how a host swaps in a documented frequency list.

**What the shipped tables actually do.** `cjk_spell_corpus_test` runs `check()` over hand-written corpora in `tests/fixtures/spell/corpus/`, so these numbers move with the bytes rather than with a blog post:

- Ordinary prose: 0 suggestions on 205 characters. Technical prose: 0 on 225.
- Name- and place-heavy text, default: 0 on 215 characters. Same text with `unknownCharacterCandidates: true`: 9 suggestions, 41.9 per 1000, every one a character the dictionary does not know - `燚` → 一/以/已/意/亦, `犇` → 本/锛/奔/苯/笨. That is why the rule is opt-in: rare name characters are exactly where the lexicon runs out, and a rare character's homophone family is mostly ordinary words, so the feature is a glyph check that costs a false positive per rare name, not a proofreading aid. The test runs both modes, so neither the 0 nor the 41.9 can drift silently.
- Known four-character errors: 10/10 recovered where the wrong form is outside the dictionary and one homophone swap restores a word; 5/5 caught where the wrong form *is* in the dictionary but a curated row exists (`走头无路`, `迫不急待` - scraped corpora carry misspellings into word lists).
- Structural limit, counted: 2,143 four-character pairs in the shipped dictionary differ by one homophone with both sides real words (`以老卖老` / `倚老卖老`). No lexicon-gated rule can separate those, and the test asserts they stay silent rather than guessing.

Readings are one per character: `kMandarin`'s first reading, or `kTGHZ2013`'s when `kMandarin` has none. A polyphonic character therefore offers only the homophones of its most usual reading - `行` is `xing2`, so 银行's `hang2` family never appears. Treat the table as a v1 approximation: it widens the candidates for a character, it does not decide which reading a sentence used, and it never overrides a curated row. Resolving readings is a context-model job, the same one `ranking: "lexicon+ngram"` exists for.

The shipped confusion set is hand-maintained, not copied from a list nobody audited, and the inclusion rule is in the file's own header: the right-hand side must be a word the packaged jieba dictionary knows (otherwise the row can never reach stage 2), the left-hand side must be a form the standard dictionaries call wrong rather than a rarer synonym, and both sides keep the same code point count. `zh_confusion_bundled_test` enforces the first rule against the shipped dictionary, checks one sentence end to end, and pins the pinyin path on real data (`按步就般` → `按步就班`, and a lone `加` staying quiet), so a drifted row or a broken table fails on the desktop instead of silently returning nothing on a phone.

Replacing any of the three is a whole-file swap through `CjkSpellConfig` (`pinyin`, `confusion`, `lexicon`). Public sources worth comparing against, with licences to check before redistributing:

- Pinyin readings: Unihan (`kTGHZ2013`, `kMandarin`, Unicode-3.0) is what ships; mozillazg/pinyin-data (MIT) wraps the same fields in a simpler file; CC-CEDICT is CC BY-SA 4.0 and word-level. libpinyin's data is GPL-3.0, so it cannot go into this package.
- Frequency tables: SUBTLEX-CH (CC BY 4.0, film subtitles, ~63k words) suits "what people actually type" better than a newswire corpus; THUOCL (free for research and commercial use with a citation, document frequencies, split by domain) needs either a custom licence note or a pass over the rows; wordfreq's code is permissive but its data is CC BY-SA 4.0. An in-house table built from your own correction logs is worth more than any public list.
- Confusion sets: SIGHAN CSC bake-offs (2013/2014/2015), character-level, research licences; OpenCC's dictionaries are conversion tables rather than error sets but a good reference for variant pairs; in-house logs again.

What the package still does not claim: `suggest()` proposes candidates that are real words and ranks them; whether a particular sentence is wrong remains the caller's judgement, and a checker loaded with an empty or unrelated lexicon will propose nothing rather than guess.

## Development

Everything under `assets/` that ends in `.json` is derived, never hand-edited. Each generator has a check mode, so CI verifies the committed artifact instead of regenerating it and hoping:

| Command | Effect |
|---|---|
| `npm run gen:assets-manifest` / `check:assets-manifest` | rewrite / verify `assets/assets-manifest.json` (size + SHA-256 per file) against the files on disk |
| `npm run gen:catalog-digest` / `check:catalog-digest` | rewrite / verify `assets/catalog-digest.json` |
| `npm run gen:expected-assets` / `check:expected-assets` | derive `assets/expected-assets.json` from the manifest and `assets/build-config.json` |
| `npm run verify-packaged-assets -- --platform ios --artifact <app>` | compare a real build artifact with `expected-assets.json` |
| `npm run gen:asset-volume` / `check:asset-volume` | re-take the size baseline / fail when a packaged asset grew past its threshold |
| `npm run package-size -- --app <dir>` / `--apk <file>` | print an artifact's bytes, with `--exclude` for subtrees that are not this package's (measurement only, no threshold) |
| `npm run test:assets` | `node --test` over the generators, the schema validator and the verifier |
| `npm run check:native-sources` | fail when a `.cpp` under `cpp/` is referenced nowhere in `android/CMakeLists.txt`, or its directory is not globbed by the podspec |
| `npm run check:load-order` | fail when a native `load()` reads its config before taking the `LoadClaim`, or a facade `load()` skips `assertNotLoaded()` — either would let a loaded object answer `CONFIG_INVALID` instead of `ALREADY_LOADED` |

Model tooling stays outside `npm run` because it needs a Python environment with `onnxruntime` and `transformers`: `scripts/export-seq2seq-onnx.py` (Hugging Face checkpoint → ONNX pair), `scripts/quantize-seq2seq-onnx.py` (int8 pair plus the id-parity check), and `scripts/screen-seq2seq-gec.py`, which regenerates `benchmarks/seq2seq-gec/results.json`. `scripts/gen-gec-baseline.py` is in the same group: it writes `assets/gec-baseline.json`, which *is* committed, but the weights it reads are not. None of it runs during an app build, and no artifact it produces is committed — the benchmark directory holds measurements and digests, not weights. What *is* verified in CI is the rendering: `tests/benchmark_table_test.mjs` (part of `test:assets`) compares the benchmark README's table against `results.json` field by field, so a regenerated artifact cannot leave a stale number behind in prose.

`expected-assets.json` is a **derivation**, not a recording: it is computed from `assets-manifest.json` plus the disabled-unit list in `build-config.json`. A generator that scanned a build and stored what it found would answer "what should be here" with "what is here", which makes every accidental extra megabyte correct by definition.

`--artifact` takes what the build produced — `.app`, `.ipa`, `.apk`, `.aab` — and looks for the container inside it (`NitroOnnxTextAssets.bundle` on iOS, `assets/` on Android, both from `build-config.json`); archives are extracted selectively to a temp directory rather than unpacked whole. Passing an already-unpacked container with `--path` works too. Files the toolchain adds inside the container (`Info.plist`) are reported as generated and not judged; anything else that is present but not expected fails, and so does an expected file that is missing or has the wrong bytes. Entries that are not regular files fail too — a symbolic link carries no bytes of its own, so following it would let the container pass while containing none of the file.

A real app shares that container: React Native puts `index.android.bundle` in `assets/`, and every other native module puts its models there too. Pass `--allow-extra <path>` (repeatable, a trailing `/` means a prefix) for those, or the check fails on files this package never claimed. Anything else still fails — a stray file under `dict/` is ours, and "the app also writes there" is not a defence.

Size regressions are gated on two independent numbers, both relative to `assets/volume-baseline.json`:

- **5% per unit** — compression, alignment and a dictionary re-export move a few hundred kilobytes without anyone adding a file.
- **2% of the platform container total** — catches several small units each staying just under the per-unit limit.

An asset that was not in the baseline at all fails regardless of size: a new 12 MB dictionary is a decision, not a percentage. Accepting growth means running `gen:asset-volume` and committing the baseline diff, so the change is reviewable.

Measured on the probe app (Release, arm64 only, RN 0.89, speech and vision installed as well). Both platforms built from the same commit, so the two tables describe one tree rather than two releases:

**Android — `app-release.apk`, 61,706,507 bytes compressed (73,247,754 uncompressed):**

| what | bytes |
|---|---|
| `lib/arm64-v8a/` — all native code, incl. `libonnxruntime.so` | 52,870,384 |
| `classes*.dex` | 11,912,024 |
| `assets/dict/**` — the whole text payload | 6,258,951 uncompressed, 2,366,570 deflated |
| ↳ `dict/jieba/jieba.dict.utf8` | 5,071,204 |
| ↳ `dict/jieba/hmm_model.utf8` | 519,739 |
| ↳ `dict/en/en_US.dic` | 551,762 |
| ↳ `dict/zh/pinyin.bin` | 74,711 |
| ↳ `dict/en/README-en_US.txt` | 15,732 |
| ↳ `dict/en/paradigm.bin` | 7,301 |
| ↳ `dict/en/en_US.aff` | 3,205 |
| ↳ `dict/zh/confusion-zh-hans.bin` | 6,629 |
| ↳ `dict/zh/stopwords.txt` | 2,196 |
| ↳ `dict/en/LICENSE-DATA` + `dict/zh/LICENSE-DATA` | 993 + 5,479 |

**iOS — `test.app` for `iphoneos`, arm64, unsigned, 81,784,826 bytes:**

| what | bytes |
|---|---|
| main binary `test` (all modules linked statically) | 57,007,448 |
| `Frameworks/` | 16,818,177 |
| `NitroOnnxTextAssets.bundle` | 6,265,566 |
| ↳ `dict/` | 6,258,951 |
| ↳ `assets-manifest.json` | 5,828 |
| ↳ `Info.plist` (added by the toolchain, not by this package) | 787 |
| `main.jsbundle` | 1,467,782 |
| unsigned IPA (`ditto -c -k` of the `.app`) | 23,067,176 |

Three things about these numbers are worth stating rather than leaving to arithmetic:

- **The container adds up exactly.** On both platforms the text payload is `6,258,951` bytes — the manifest's own `totalBytes` — plus the manifest itself. iOS also carries 787 bytes of `Info.plist` that CocoaPods generates, which is the only byte in `NitroOnnxTextAssets.bundle` this package does not own. A container that is a different size is either a stale `dict/` or a manifest that does not describe it.
- **The asset side is 7.7% of the app.** The iOS total is dominated by native code (57.0 MB binary + 16.8 MB frameworks) because the probe links speech and vision as well; none of that is attributable to the text package alone, which is why the table stops instead of guessing.
- **The IPA number is not an App Store download size.** No thinning, no LZFSE, no code signature; it is the zip of the unsigned bundle and exists to compare two builds of the same thing.

Two jieba files are 89.3% of the text payload; the `en_US` three files add 578,993 bytes before compression and 198,183 bytes to the APK, because an APK deflates a word list. The pinyin table is the largest Chinese unit at 74,711 bytes, 36,152 of them after deflate; the stopword unit is 7,675 (2,196 of text plus the 5,479-byte licence note it shares with the other two Chinese units), and the confusion set is 6,629. The container number in `volume-baseline.json` is this payload (`6,264,779` with the manifest), not the APK: 2% of 61 MB would be 1.2 MB of headroom, and no per-unit gate would ever fire.

`npm run package-size -- --app <path>.app` / `--apk <path>.apk` prints the same kind of number for any artifact, with `--exclude <top-level-name>` for subtrees that are not this package's. It is a measurement, not a gate, and the number only means something next to its configuration: the simulator build of this same probe carries 135.8 MB of toy graphs and screening checkpoints under `dep/`, while the device build above carries no `dep/` at all. A threshold measured on either would describe the fixture, not the library. The gate that does exist is `check:asset-volume`, which compares the payload against the baseline.

To reproduce: `xcodebuild -workspace ios/test.xcworkspace -scheme test -configuration Release -sdk iphoneos ARCHS=arm64 CODE_SIGNING_ALLOWED=NO build` then `ditto -c -k --sequesterRsrc --keepParent Payload/test.app out.ipa`; on Android `./gradlew :app:assembleRelease --offline`.

iOS compiles `cpp/**/*` through the podspec, Android compiles a hand-written list. That asymmetry is why `check:android-sources` exists: a new translation unit builds on iOS for free and disappears from the APK, where it surfaces as an undefined symbol only when someone builds one — `sha256.cpp` and `sentence_spans.cpp` went missing that way for several releases.

The Rust tokenizer archive is prebuilt and committed. `scripts/build-rust-libs.sh` rebuilds all 7 targets (4 Android ABIs, plus iOS device and two simulator slices) into `android/rust/<abi>/*.a` and `ios/NitroTextTokenizers.xcframework`; it needs the Rust toolchain and the corresponding `rustup target`s. Desktop C++ tests build with CMake and run under `ctest`.

`.github/workflows/text-assets.yml` runs the check modes plus `test:assets` on every change under `packages/text/` — no install step, since the scripts import node built-ins only. `verify-packaged-assets` is not part of it: this repository builds no app, so the artifact check belongs to whichever pipeline produces one. It has been run against a real artifact once (the Release arm64 APK above, `--allow-extra` for the app's own `assets/`), which is how the undeclared `dict/en/LICENSE-DATA` was found.

## Errors

All async methods reject with `TextError`, carrying `code` and `message` (the native side returns a `CODE: detail` prefix and JS splits it back into fields). The set is closed and split in two.

Raised by shipped paths: `INVALID_INPUT`, `INVALID_UNICODE_INPUT`, `EMPTY_TEXT`, `NOT_LOADED`, `ALREADY_LOADED`, `LOAD_IN_PROGRESS`, `RUN_IN_PROGRESS`, `UNLOAD_IN_FLIGHT`, `CONFIG_INVALID`, `MODEL_LOAD_FAILED`, `MODEL_CONTRACT_MISMATCH`, `INPUT_TOO_LONG`, `BATCH_TOO_LARGE`, `UNSUPPORTED_TASK`, `FEATURE_UNAVAILABLE`, `INFERENCE_FAILED`, `TOKENIZER_OFFSET_UNAVAILABLE`, `TOKENIZER_ABI_MISMATCH`, `LANGUAGE_UNAVAILABLE`, `ASSET_NOT_FOUND`, `ASSET_INTEGRITY_MISMATCH`, `ASSET_EXTRACT_FAILED`, `REQUEST_CANCELLED`, `MEMORY_LIMIT_EXCEEDED`.

Reserved (`PREFIX_BOUNDARY_UNRESOLVED`, `PREFIX_UNSUPPORTED`, `COMPONENT_UNAVAILABLE`, `MODEL_SEMANTIC_MISMATCH`, `TOKENIZER_LAYOUT_UNSUPPORTED`, `LEMMA_NOT_FOUND`): declared in both the C++ enum and `TEXT_ERROR_CODES` so a caller can switch over the full set, but raised by nothing yet. Each one has a stated reason in `tests/fixtures/error-code-status.json`, and `npm run check:error-paths` fails in both directions - an unregistered code with no throw site is an undocumented promise, and a registered code that gained one is a stale excuse. Do not add a code to that registry without saying which shipped path will raise it; `FEATURE_UNAVAILABLE` for absent components, `ASSET_NOT_FOUND` for missing bytes and `LANGUAGE_UNAVAILABLE` for a declared-but-unsupported language already cover the cases `COMPONENT_UNAVAILABLE` was reserved for.

`detectSentences()` reports a caller-supplied span that does not fit with `INVALID_INPUT` and names the index (`segments[2] starts before the previous span ends`), rather than silently clamping: the returned offsets are what callers slice with.

## One artifact, one file — or a path, if nothing hashes it

Every graph goes through one of two loaders, split by a single question: does this object publish a digest of the bytes it parsed?

- **Objects that do** — `TextSemanticMatcher.provenance.nliArtifactDigest` — get the bytes, hash them, and hand *the same buffer* to ONNX Runtime. That single buffer is the only way the field can mean "which bytes produced this inference", and it is why such an artifact must be one file: a digest of one file cannot identify a model whose initializers sit in another.
- **Objects that do not** — `TextRewriter`, `TextClassifier`, `TextPos`, `TextNer`, `TextReranker`, `TextPunctuator`, `TextEncoder`, `TextDependencyParser`, `TextGrammarChecker` — have ONNX Runtime open the `.onnx` by path. External-data shards work (weights in a sibling `encoder.data` resolve against the file's directory), and a 374 MB fp32 graph never enters the app's heap as a second copy.

Table files read for a digest (`dict/en/paradigm.bin`, the lemma table, the fastText LID model) are a third case: they are bytes because the digest is over them, not because a session parses them.

The split is per object, not per option: there is no switch to make the matcher load by path, and none to make a path-loaded object hash.

What a caller sees when it gets this wrong is a sentence it can act on. Handing an external-data model to the one bytes loader fails with `MODEL_LOAD_FAILED` and *this loader builds the session from bytes, so the model must be a single file: the artifact keeps initializers in external data (…)` — not ONNX Runtime's *External data path validation failed … escapes working directory*, which reads like a path bug the caller could fix. Re-export with `save_as_external_data=False`, or fold the shard back with `onnx.external_data_helper.convert_model_to_data`.

Costs are stated where they apply: a single-file artifact is capped by memory and by protobuf's 2 GB limit, and a path-loaded graph is not covered by a digest at all. Measured on an iPhone simulator, the int8 `gec-t5_small` pair loads in 391–403 ms either way; the difference is peak memory, not speed.

## Notes

- Entity and tag `text` always equals `input.slice(start, end)` (UTF-16 units, surrogate-pair boundaries included).
- `minLength` is measured in extended grapheme clusters, not code points or UTF-16 units: `é` written as `e` + combining accent counts once, and a ZWJ emoji family counts once. The default is 10 (`0` disables the gate). Before 0.3.19 the native side counted code points with a default of 0, so a `< 10` cluster input now yields `lowConfidence: true` (`detect`) or `language: null` (`detectSentences`); pass `minLength: 0` to restore the old gate-free behavior.
- Text longer than the window is re-encoded with the §4.3 two-pass rule that drops **whole words**, so no entity can end up half a word; the ids entry points do not truncate — padding is the caller's job.
- Inference defaults to the CPU EP; an `executionProviders` / `provider` preference passes through to ORT, except XNNPACK, which the text layer drops (on Transformer/quantized text models its only claimed nodes are attention Softmax, and that path segfaults on the real BERT-NER). A non-stripped EP marked `required: true` that fails to append makes load throw `ProviderUnavailable`; `required` on a stripped XNNPACK entry is not honored and the session falls back to CPU by design. The tokenizer's Rust archive is a prebuilt artifact distributed with the package.
- Vendor EP runtime libraries are supplied by the integrator, not shipped here. The QNN `libQnnHtp*.so`, `libQnnSystem.so`, Stub/Skel and the FastRPC `libcdsprpc.so` come from the integrator's own QAIRT SDK, copied at build time by `@react-native-nitro-onnx/runtime-android-qnn` (bring-your-own-SDK; its README documents the distribution boundary, the redistribution license terms, and the FastRPC declaration). This package ships no QAIRT binaries; when those libraries are absent or version-incompatible, a non-required `qnn` request degrades to CPU — it does not fall back to NNAPI.
- Autoregressive LLM support is out of scope; see the [Rewriting section](#rewriting-createrewriter) for the single fixed encoder-decoder task this package exposes.
- The tokenizer's regex backend is `fancy-regex` (pure Rust). The `onig` backend was dropped in 0.3.18: Oniguruma stopped development in April 2025, and the engine compiles the pattern found in whatever `tokenizer.json` the host loads, so a frozen C parser was the one component taking untrusted input. The archive no longer contains Oniguruma code and the Rust build no longer invokes a C compiler.
- Third-party licenses: see [NOTICE](./NOTICE).
