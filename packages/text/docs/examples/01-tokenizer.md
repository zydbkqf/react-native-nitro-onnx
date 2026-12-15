# Tokenizer

Part of [`@react-native-nitro-onnx/text`](../../README.md). Encoding with UTF-16
offsets and `wordIds`, segmentation, and the ids entry points used when the
tokenizer is compiled out.

## Load and encode

```ts
const tokenizer = text.createTokenizer();
await tokenizer.load({
  tokenizer: { path: "/data/tokenizer.json", base: "absolute" },
  padding: { side: "right", tokenId: 0 },
  truncation: "longest",
  maxTokenLength: 128,
});

const batch = await tokenizer.encode([
  "on-device inference means bundling the model into the app",
]);
const words = await tokenizer.segment(["on-device"]);
```

`encode` returns UTF-16 offsets and `wordIds`, which is what the downstream
tasks build on. `segment()` uses the packaged jieba dictionaries by default;
override them with `config.jieba.dict` / `.hmm`.

## Ids entry points

When the tokenizer is compiled out (see the
[compile flag](../../README.md#tokenizer-compile-flag)), the model-backed
objects accept ids directly. Every row must be the same length;
`attentionMask` can be omitted (all ones by default):

```ts
// await encoder.encodeIds({ ids: [[5, 200, 3, 102]], attentionMask: [[1, 1, 1, 1]] });
// await classifier.classifyIds({ ids: [[5, 200, 3, 102]] }, { all: true });

// NER / POS results are slices of the input text, so they also need the text,
// word boundaries, and UTF-16 offsets
const spans = new Int32Array([0, 5, 6, 11]); // [batch, seq, 2], UTF-16 units
await ner.extractEntitiesIds(
  { ids: [[5, 200]], wordIds: [[0, 1]], texts: ["Alice Smith"], offsets: spans.buffer },
  { aggregation: "first" },
);
// await pos.tagIds({ ids: [[5, 200]], wordIds: [[0, 1]], texts: ["Alice Smith"], offsets: spans.buffer });
```

`-1` in `wordIds` marks a special or padding position and is skipped wholesale;
real words are numbered from 0, so the same buffer `encode()` produced can be
passed in unchanged. Consecutive positions sharing a `wordId` are aggregated
into one word according to `aggregation`.
