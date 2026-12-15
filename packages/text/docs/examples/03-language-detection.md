# Language detection

Part of [`@react-native-nitro-onnx/text`](../../README.md). Document-level
`detect()` and per-sentence `detectSentences()` answer different questions and
report "not sure" differently.

```ts
const lid = text.createLanguageDetector();
// minLength counts extended grapheme clusters (visible characters) and
// defaults to 10.
await lid.load({ model: { path: "/data/lid.176.ftz", base: "absolute" } });

const language = await lid.detect("今天天气不错");
```

## Per sentence

The segmenter owns sentence bounds; the detector only classifies:

```ts
const segmenter = text.createSentenceSegmenter();
await segmenter.load({ language: "en" });
const spans = (await segmenter.segment(["Hello there. ¿Cómo estás?"]))[0];

const perSentence = await lid.detectSentences("Hello there. ¿Cómo estás?", spans);
// perSentence.sentences[0].text === "Hello there." and .language === "en"
// .status tells you why a row has no language: "below-min-length" or "no-prediction"
```

`detect()` keeps its document-level shape: a ranked list of
`{ code, score, lowConfidence }`. `detectSentences()` returns one row per span
plus a `provenance` object (`modelArtifactDigest`, `minLength`,
`graphemeRevision`, `algorithm`) so a recorded result can be traced back to the
exact model bytes and counting rules that produced it.

Spans must fall on **code point** boundaries, not just inside the string: a span
ending between the two UTF-16 units of an emoji is rejected with
`INVALID_INPUT` rather than snapped, because `text.slice(start, end)` would hand
back a lone surrogate while the native slice cannot. Splitting a *grapheme
cluster* (for example between a base character and its variation selector) is
allowed — the slice is still exact.
