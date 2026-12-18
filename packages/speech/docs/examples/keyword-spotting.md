# Keyword Spotting

Part of [`@react-native-nitro-onnx/speech`](../../README.md). Streaming wake-word detection with sherpa-onnx's keyword spotter.

[Model file requirements](../../README.md#model-file-requirements) · [Installation](../../README.md#installation)

Streaming wake-word / keyword detection. Feed microphone chunks continuously; `onKeyword` fires when a keyword triggers. Backed by sherpa-onnx's keyword spotter (`SherpaOnnxCreateKeywordSpotter`).

`acceptWaveform` drains every ready frame (`while (IsKeywordStreamReady)`) so a single large chunk does not back up the decoder — if several keywords land in one chunk, `onKeyword` fires once per trigger. For lowest latency prefer feeding VAD-sized frames (10–30 ms). `onError` fires on streaming failures (`acceptWaveform` / `setKeywords` / `reset` / `unload`); the corresponding promise still rejects.

## Model files

```
kws/
  encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx
  decoder-epoch-12-avg-2-chunk-16-left-64.onnx
  joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx
  tokens.txt
  keywords.txt
```

A good starting model is [`sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01-mobile`](https://github.com/k2-fsa/sherpa-onnx/releases/tag/kws-models).

> Model note: the English `gigaspeech-3.3M-2024-01-01-mobile` encoder fails a downsample reshape (`/downsample/Reshape_1`, baked `[8,2,1,128]`) under this build; use the standard non-mobile gigaspeech tarball or the wenetspeech mobile model instead. See `dev/speech-pitfalls.md` §8.

## Keyword format

One keyword per line. Each entry is a token sequence plus optional surface form:

```
y ǎn y uán @演员
zh ī m íng @知名
```

Provide them via `keywordsFile` (path on device) or `keywordsBuf` (in-memory string; overrides the file).

## Example

```typescript
const kws = speech.createKeywordSpotter();
await kws.load({
  modelDir: `${RNFS.DocumentDirectoryPath}/kws`,
  tokensPath: `${modelDir}/tokens.txt`,
  encoder: `${modelDir}/encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx`,
  decoder: `${modelDir}/decoder-epoch-12-avg-2-chunk-16-left-64.onnx`,
  joiner: `${modelDir}/joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx`,
  keywordsFile: `${modelDir}/keywords.txt`,
  // keywordsBuf: "y ǎn y uán @演员",
  keywordsScore: 3.0,
  keywordsThreshold: 0.1,
  numThreads: 2,
});

kws.onKeyword = (result) => {
  console.log("wake word:", result.keyword, "at", result.startMs, "ms");
  // Reset is done automatically after a trigger; call kws.reset() to start over.
};
kws.onError = (error) => console.error(error);

// Feed microphone chunks (16 kHz mono f32 PCM).
await kws.acceptWaveform(chunk);
```

## Runtime keyword updates

`setKeywords(keywords)` swaps the keyword list for the current stream via `SherpaOnnxCreateKeywordStreamWithKeywords`. Audio already accepted is discarded, so call it before feeding a new utterance. Pass `""` to fall back to the config-level list.

```typescript
await kws.setKeywords("n i t r o @Nitro/m ó d u l e @Module");
```

## Tuning

| Field | Default | Meaning |
|---|---|---|
| `keywordsScore` | `3.0` | Bonus score applied to keywords during search |
| `keywordsThreshold` | `0.1` | Detection threshold; larger is more conservative |
| `numTrailingBlanks` | `1` | Trailing blank symbols required before trigger finalization |
| `maxActivePaths` | `4` | Max active decoding paths |
