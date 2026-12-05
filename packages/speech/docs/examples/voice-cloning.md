# Voice Cloning

Part of [`@react-native-nitro-onnx/speech`](../../README.md). Enroll speakers and clone voices with Pocket / ZipVoice prompt audio.

[Model file requirements](../../README.md#model-file-requirements) · [Installation](../../README.md#installation)

Registered speakers are stored under the platform document directory (`Application Support` on iOS — excluded from iCloud backup — and `filesDir` on Android) as `<documentDir>/speakers/<id>.bin`. The record holds the embedding and, for `registerSpeakerFromFile`, the reference audio used by zero-shot TTS.

Two voice-cloning paths are exposed:

1. **Speaker embedding registration** — compute an embedding from reference audio, store it locally. Embeddings are kept for identity / search; they are not a model speaker index. This path requires a **speaker embedding model** (e.g. `3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx`) to be loaded via `SpeakerManager.load()` — see [Speaker embedding](../../README.md#speaker-embedding-voice-cloning--identification).
2. **Reference-audio TTS** — models that support prompt-based or zero-shot synthesis (Pocket, ZipVoice) receive reference audio during synthesis. Either pass it inline via `synthesize(text, speed, reference)` (no embedding model needed), or register with `registerSpeakerFromFile` so the reference audio is kept alongside the embedding and reused through `synthesizeWithSpeaker`.

> **Note:** `registerSpeakerFromFile` always runs the embedding model, because the stored record holds both the embedding and the reference audio. If you only want Pocket/ZipVoice prompt cloning and no speaker identification, use `tts.synthesize(..., reference)` directly and skip `SpeakerManager` entirely.

## Pocket / ZipVoice zero-shot synthesis

Pocket and ZipVoice are **prompt-conditioned** TTS models: they clone a voice from a short reference clip instead of selecting a fixed speaker ID. They differ in what the prompt requires:

| Model | `reference.samples` | `reference.text` | Notes |
|---|---|---|---|
| **Pocket** (`pocket`) | Required | Not used | Audio-only voice prompt. Fast, lightweight zero-shot. |
| **ZipVoice** (`zipvoice`) | Required | **Required** | The prompt must include the transcript of the reference audio. Native code rejects the call when `text` is missing. |

`tts.synthesize` accepts an optional `TtsReference`:

```typescript
export interface TtsReference {
  /** Reference audio as mono f32 PCM. */
  samples: ArrayBuffer;
  /** Sample rate of `samples` in Hz. Default: 16000. */
  sampleRate?: number;
  /** Transcript of the reference audio. Required by ZipVoice; ignored by Pocket. */
  text?: string;
}
```

**Pocket** — pass the prompt audio only:

```typescript
const tts = speech.createTts();
await tts.load({ type: "pocket", modelDir, /* lmMain / lmFlow / pocketEncoder / ... */ });

const promptPcm: ArrayBuffer = /* 16 kHz mono f32 PCM of the reference voice */;
const audio = await tts.synthesize("Hello, I am Alice.", 1.0, {
  samples: promptPcm,
});
```

**ZipVoice** — pass the prompt audio **and** its transcript:

```typescript
const tts = speech.createTts();
await tts.load({ type: "zipvoice", modelDir, /* zipvoiceEncoder / zipvoiceDecoder / vocoder(vocos_24khz.onnx) / ... */ });

const promptPcm: ArrayBuffer = /* 16 kHz mono f32 PCM of the reference voice */;
const audio = await tts.synthesize("你好，我是 Alice。", 1.0, {
  samples: promptPcm,
  text: "你好，我是 Alice。", // transcript of promptPcm — required by ZipVoice
});
```

You can also route through a registered speaker. `synthesizeWithSpeaker` loads the stored reference audio from the record and takes the prompt transcript as its last argument (required by ZipVoice):

```typescript
const speaker = speech.createSpeakerManager();
await speaker.load({
  modelDir: "/path/to/speaker",
  model: "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx",
  numThreads: 4,
});

// Keep the reference audio for synthesis
const registered = await speaker.registerSpeakerFromFile("speaker-1", "Alice", "/path/to/alice.wav");

// Pocket: reference audio only
const pocketAudio = await tts.synthesizeWithSpeaker("Hello, I am Alice.", registered.id, 1.1);

// ZipVoice: reference audio + its transcript
const zipAudio = await tts.synthesizeWithSpeaker(
  "Hello, I am Alice.",
  registered.id,
  1.1,
  "Hello, I am Alice." // transcript of the registered reference audio
);
```

> **Tips**
> - Keep the reference clip short (about 3–10 s) and clean; both models copy prosody and timbre from it.
> - `reference.samples` is **f32 PCM** (same format as every other audio buffer in this module). Use `registerSpeakerFromFile` when your source is a WAV/CAF file on disk.
> - ZipVoice quality depends on `reference.text` matching the prompt audio exactly; a mismatched transcript degrades the clone.

`synthesizeWithSpeaker` accepts **two kinds of `speakerId`**:

| `speakerId` | Meaning | Typical models |
|---|---|---|
| Numeric string, e.g. `"0"` | Model-internal speaker index | Kokoro / VITS multi-speaker |
| Registered ID, e.g. `"speaker-1"` | Voice-cloning record (needs reference audio) | Pocket / ZipVoice (zero-shot) |

```typescript
// Multi-speaker model index (Kokoro / VITS)
const voice0 = await tts.synthesizeWithSpeaker("Hello there.", "0");
```
