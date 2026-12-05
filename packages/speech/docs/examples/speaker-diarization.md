# Speaker Diarization

Part of [`@react-native-nitro-onnx/speech`](../../README.md). Who spoke when: offline clustering, streaming turns and progress reporting.

[Model file requirements](../../README.md#model-file-requirements) · [Installation](../../README.md#installation)

Offline speaker diarization answers "who spoke when". It uses a segmentation model (e.g. pyannote) plus a speaker embedding extractor and a clustering stage.

```
diarization/
  segmentation.onnx     # e.g. sherpa-onnx-pyannote-segmentation-3-0
  embedding.onnx        # e.g. 3dspeaker_speech_campplus_sv_zh-cn_16k-common
```

```typescript
const diarization = speech.createSpeakerDiarization();
await diarization.load({
  modelDir: `${RNFS.DocumentDirectoryPath}/diarization`,
  segmentationModel: "segmentation.onnx",
  embeddingModel: "embedding.onnx",
  // Strongly recommended when the speaker count is known:
  numClusters: 2,
  // threshold: 0.5,        // used only when numClusters is 0
  // minDurationOn: 0.3,    // seconds
  // minDurationOff: 0.5,   // seconds
  // computeConfidence: true, // default; false leaves seg.confidence undefined
});

const result = await diarization.process(pcmBuffer);
console.log("speakers:", result.numSpeakers);
for (const seg of result.segments) {
  console.log(seg.startMs, "→", seg.endMs, "speaker", seg.speaker, "confidence", seg.confidence);
}
```

`seg.confidence` is a clustering score in `[-1, 1]` (higher is more confident), or `undefined` when `computeConfidence` is off or sherpa-onnx could not score that segment. Diarization results are cached per configuration, so toggling `computeConfidence` rebuilds the engine instead of reusing the cached one.

`getSampleRate()` returns the input sample rate the diarization model expects (commonly 16000 Hz).

## Progress callback

Long recordings take a while, so diarization reports chunk-level progress:

```typescript
diarization.onProgress = (processedChunks, totalChunks) => {
  setProgress(totalChunks > 0 ? processedChunks / totalChunks : 0);
};

const result = await diarization.process(pcmBuffer);
diarization.onProgress = undefined; // clear it when done
```

Behavior notes:

- The callback fires once per embedded chunk (the unit the segmentation model works on), not per audio frame — a 1-minute clip typically produces a handful of calls.
- It runs on the inference thread; keep the body cheap (set state, no heavy work) and never block.
- This is a notification only. sherpa-onnx discards the native callback's return value, so returning early cannot cancel the run — implement cancellation at the UI level instead (e.g. ignore the result).
- Throwing inside the callback doesn't unwind through the C library: the run finishes, the result is dropped, and `process` rejects with your error.
- `onProgress` applies to both `process()` and `processFile()`. Without a listener the engine takes the plain (callback-free) code path.
