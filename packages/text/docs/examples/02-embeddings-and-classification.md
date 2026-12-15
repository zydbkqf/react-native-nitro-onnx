# Embeddings, classification and NER

Part of [`@react-native-nitro-onnx/text`](../../README.md). The three
model-backed objects share the same load shape: an ONNX model, a tokenizer
config, input/output names, and sequence/batch limits.

## Embeddings + similarity

```ts
const encoder = text.createEncoder();
await encoder.load({
  task: "embedding",
  model: { path: "/data/mini-lm.onnx", base: "absolute" },
  tokenizer: {
    tokenizer: { path: "/data/tokenizer.json", base: "absolute" },
    padding: { side: "right", tokenId: 0 },
  },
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
```

## Classification

```ts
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
```

## NER

Results are UTF-16 slices of the input:

```ts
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
```

`TextPos` (`tag` / `tagIds`) takes the same shape with a POS label set.
