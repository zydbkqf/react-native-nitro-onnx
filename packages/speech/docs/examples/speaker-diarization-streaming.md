# Streaming diarization example

Part of [`@react-native-nitro-onnx/speech`](../../README.md). Incremental diarization over microphone chunks.

[Model file requirements](../../README.md#model-file-requirements) · [Installation](../../README.md#installation)

```typescript
const diarization = speech.createStreamingDiarization();
await diarization.load({
  modelDir: modelsDir,
  embeddingModel: "campplus.onnx",
  threshold: 0.7, // cosine similarity needed to join an existing speaker
});

for (const chunk of micChunks) {
  // Only turns completed by this chunk are returned.
  for (const turn of await diarization.acceptWaveform(chunk)) {
    console.log(`speaker ${turn.speaker}: ${turn.startMs}-${turn.endMs} ms`);
  }
}
// Flush the final turn at the end of the stream.
for (const turn of await diarization.flush()) {
  console.log(`speaker ${turn.speaker}: ${turn.startMs}-${turn.endMs} ms`);
}
```

Always `await` one call before feeding the next chunk. `acceptWaveform` runs on
the native worker pool and is serialised by a mutex, which preserves
non-overlap but not ordering, so `Promise.all` over several chunks of the same
stream can feed audio out of order and corrupt the turn boundaries.

Speaker ids come from an incremental centroid clustering, not a global
optimisation: turns start unassigned and join the closest centroid above
`threshold`, and the centroid is updated as turns arrive, so an early
misassignment keeps biasing later comparisons. `-1` means the embedding
extraction failed for that turn.
