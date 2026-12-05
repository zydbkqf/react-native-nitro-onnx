# Speaker Identification

Part of [`@react-native-nitro-onnx/speech`](../../README.md). 1:N search and 1:1 verification over enrolled speaker embeddings.

[Model file requirements](../../README.md#model-file-requirements) · [Installation](../../README.md#installation)

`SpeakerManager` also exposes 1:N identification and 1:1 verification over enrolled speakers, backed by `SherpaOnnxSpeakerEmbeddingManager`. The in-memory index is rebuilt from the on-disk records at `load()` and kept in sync by `registerSpeaker` / `registerSpeakerFromFile` / `removeSpeaker`.

All of these APIs operate on **speaker embeddings** produced by the model you pass to `SpeakerManager.load()` — typically `3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx` (see [Speaker embedding](../../README.md#speaker-embedding-voice-cloning--identification)). They are unrelated to TTS; they answer "whose voice is this?", not "how do I speak as this voice?".

| Method | Signature | Returns |
|---|---|---|
| `computeEmbedding` | `(samples)` | Embedding vector for a 16 kHz mono f32 PCM clip |
| `search` | `(embedding, threshold)` | Best-matching speaker ID, or `""` when nothing passes `threshold` |
| `verify` | `(id, embedding, threshold)` | `true` when `embedding` belongs to enrolled speaker `id` |
| `getBestMatches` | `(embedding, threshold, n)` | Up to `n` `SpeakerMatch` entries sorted by descending score |

`threshold` is a cosine similarity in `[0, 1]`. Typical values are `0.4` – `0.6` depending on the embedding model.

```typescript
const speaker = speech.createSpeakerManager();
await speaker.load({
  modelDir,
  model: "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx",
  numThreads: 4,
});

// Enroll
await speaker.registerSpeakerFromFile("alice", "Alice", "/path/to/alice.wav");
await speaker.registerSpeakerFromFile("bob", "Bob", "/path/to/bob.wav");

// Identify from a probe embedding
const embedding = await speaker.computeEmbedding(probePcm);
const id = await speaker.search(embedding, 0.5);
if (id) {
  console.log("matched", id);
}

// Verify
const ok = await speaker.verify("alice", embedding, 0.5);

// Ranked matches
const matches = await speaker.getBestMatches(embedding, 0.4, 3);
for (const m of matches) {
  console.log(m.id, m.name, m.score);
}
```
