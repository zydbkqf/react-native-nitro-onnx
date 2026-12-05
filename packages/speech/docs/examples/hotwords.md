# Hotwords

Part of [`@react-native-nitro-onnx/speech`](../../README.md). Bias the decoder toward product names, contacts and other domain terms.

[Model file requirements](../../README.md#model-file-requirements) · [Installation](../../README.md#installation)

Hotword biasing nudges the decoder toward domain-specific terms (product names, contact names, etc). It is supported on both offline and streaming ASR and **requires `decodingMethod: "modified_beam_search"`** — the native layer rejects hotwords configured under `greedy_search` with an error rather than silently ignoring them.

Three config fields control recognizer-level hotwords:

| Field | Meaning |
|---|---|
| `hotwordsFile` | Path to a hotwords file on the device (one hotword per line, BPE tokens separated by spaces) |
| `hotwordsBuf` | In-memory hotwords text in the same format; overrides `hotwordsFile` when set |
| `hotwordsScore` | Bonus score added to each hotword token. Default: `1.5` |

Per-utterance / per-stream hotwords are also available:

- **Offline:** `recognizeWithHotwords(samples, hotwords)` — uses `SherpaOnnxCreateOfflineStreamWithHotwords`.
- **Streaming:** `setHotwords(hotwords)` — recreates the decoding stream via `SherpaOnnxCreateOnlineStreamWithHotwords`. Call it before feeding a new utterance; pass `""` to clear.

```typescript
const asr = speech.createOfflineAsr();
await asr.load({
  type: "zipformer",
  modelDir,
  tokensPath: `${modelDir}/tokens.txt`,
  encoder: `${modelDir}/encoder.onnx`,
  decoder: `${modelDir}/decoder.onnx`,
  joiner: `${modelDir}/joiner.onnx`,
  decodingMethod: "modified_beam_search",
  hotwordsBuf: "▁HELLO ▁WORLD",
  hotwordsScore: 2.0,
});

// Per-utterance override:
const result = await asr.recognizeWithHotwords(pcm, "▁NITRO ▁MODULE");

// Batch several complete utterances into one decode call
// (SherpaOnnxDecodeMultipleOfflineStreams):
const results = await asr.recognizeBatch([pcmA, pcmB, pcmC]);
console.log(results.map((r) => r.text), results.length === 3);
```

`recognizeBatch` returns results in input order and accepts an optional shared
`hotwords` string as the second argument. Empty buffers are rejected — a stream
without audio crashes the batched decode inside sherpa.

```typescript
const streaming = speech.createStreamingAsr();
await streaming.load({
  type: "zipformer",
  /* ... transducer triple ... */
  decodingMethod: "modified_beam_search",
});
await streaming.setHotwords("▁HELLO ▁WORLD");
await streaming.acceptWaveform(chunk);
const final = await streaming.finalize();
```
