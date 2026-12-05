# Offline ASR

Part of [`@react-native-nitro-onnx/speech`](../../README.md). Load a model and transcribe audio with `createOfflineAsr()`.

[Model file requirements](../../README.md#model-file-requirements) · [Installation](../../README.md#installation) · [Hotwords](hotwords.md)

```typescript
import { getOnnxSpeech, DEFAULT_AUDIO_FORMAT } from "@react-native-nitro-onnx/speech";

const speech = getOnnxSpeech();

// 1. Load a model by specifying the local file paths.
//    Download the files first, e.g. with @kesha-antonov/react-native-background-downloader.
const modelDir = `${RNFS.DocumentDirectoryPath}/whisper-tiny`;
const asr = speech.createOfflineAsr();
await asr.load({
  type: "whisper",
  modelDir,
  tokensPath: `${modelDir}/tokens.txt`,
  whisperEncoder: `${modelDir}/encoder.onnx`,
  whisperDecoder: `${modelDir}/decoder.onnx`,
  numThreads: 4,
  language: "en",
});

// 2. Recognize speech.
const result = await asr.recognize(pcmArrayBuffer);
console.log(result.text);
```
