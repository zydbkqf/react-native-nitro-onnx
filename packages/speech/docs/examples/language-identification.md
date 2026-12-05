# Spoken Language Identification

Part of [`@react-native-nitro-onnx/speech`](../../README.md). Detect the language of an utterance with a Whisper-based SLID model.

[Model file requirements](../../README.md#model-file-requirements) · [Installation](../../README.md#installation)

Detect the language of an utterance with a Whisper-based SLID model (`sherpa-onnx-whisper-tiny` family works well):

```
slid/
  tiny-encoder.int8.onnx
  tiny-decoder.int8.onnx
```

```typescript
const langId = speech.createLanguageId();
await langId.load({
  modelDir: `${RNFS.DocumentDirectoryPath}/slid`,
  whisperEncoder: "tiny-encoder.int8.onnx",
  whisperDecoder: "tiny-decoder.int8.onnx",
  numThreads: 2,
});

const result = await langId.identify(pcmBuffer);
console.log(result.lang); // "en", "zh", "de", ...
```
