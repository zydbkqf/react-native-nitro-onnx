# Public API Reference

`@react-native-nitro-onnx/speech` exposes one module entry and a set of engine
hybrid objects. Audio crosses the bridge as a zero-copy `ArrayBuffer`; results
are plain structs handed back to JS.

- Source of truth: [`src/specs/OnnxSpeech.nitro.ts`](../src/specs/OnnxSpeech.nitro.ts)
- Model file requirements and download links: [`README.md`](../README.md#model-file-requirements)
- Per-engine walkthroughs: [`docs/examples/`](./examples/)

## Audio contract

- Every audio buffer is **16 kHz, mono, little-endian f32 PCM** unless a result
  type states another sample rate. The default format is exported as
  `DEFAULT_AUDIO_FORMAT` (`{ sampleRate: 16000, channels: 1, sampleFormat: "f32le" }`).
- File readers accept **WAV** (PCM16, PCM32, IEEE float32; any channel count,
  downmixed to mono; any sample rate) and treat anything else as raw 16 kHz mono
  f32le PCM. The container is detected from the `RIFF`/`WAVE` magic bytes, not
  the extension. PCM24, A-law/µ-law and ADPCM are not supported; built-in
  resampling is linear interpolation without an anti-alias filter.
- Heavy inference runs on a background thread pool; event callbacks (VAD turns,
  streaming partial/final results, TTS chunks, progress) are dispatched to JS
  without blocking inference.

## Entry

### `getOnnxSpeech(): OnnxSpeech`

Creates the shared Nitro module. Engines are created on demand; heavy native
instances are cached as singletons behind their hybrid objects.

```ts
import { getOnnxSpeech, DEFAULT_AUDIO_FORMAT } from "@react-native-nitro-onnx/speech";

const speech = getOnnxSpeech();
```

### `OnnxSpeech`

| Member | Kind | Signature |
| --- | --- | --- |
| `createVad()` | factory | `(): Vad` |
| `createOfflineAsr()` | factory | `(): OfflineAsr` |
| `createStreamingAsr()` | factory | `(): StreamingAsr` |
| `createTts()` | factory | `(): Tts` |
| `createSpeakerManager()` | factory | `(): SpeakerManager` |
| `createSpeakerDiarization()` | factory | `(): SpeakerDiarization` |
| `createStreamingDiarization()` | factory | `(): StreamingDiarization` |
| `createForcedAligner()` | factory | `(): ForcedAligner` |
| `createLanguageId()` | factory | `(): LanguageId` |
| `createSpeechEnhancement()` | factory | `(): SpeechEnhancement` |
| `createKeywordSpotter()` | factory | `(): KeywordSpotter` |
| `createPunctuation()` | factory | `(): Punctuation` |
| `createAudioTagging()` | factory | `(): AudioTagging` |
| `createSourceSeparation()` | factory | `(): SourceSeparation` |
| `version` | readonly | `string` |
| `getCpuCoreCount()` | helper | `(): number` (hardware threads; `0` when not computable) |
| `getQualcommSoc()` | helper | `(): string` (SoC model on Qualcomm Android; `""` otherwise) |

## Lifecycle and shared config

- Each engine follows `load(config)` → `isLoaded()` → inference → `unload()`.
  The loaded model is released by `unload()`; an in-flight call finishes on its
  own snapshot.
- The singleton cache key covers model dir, model type, provider, thread count
  and other identity-relevant options: loading the same configuration twice
  returns the same native instance, a changed option creates a new one.
- Shared config fields across model configs:
  - `modelDir: string` — directory containing the model files.
  - `numThreads?: number` — ONNX Runtime threads, default `2`. Size it from
    `getCpuCoreCount()`.
  - `provider?: string` — `"cpu"` (default), `"nnapi"` / `"qnn"` (Android),
    `"coreml"` (iOS). Accelerators are opt-in; benchmark against `cpu` first.
  - `debug?: boolean` — sherpa-onnx debug logging, default `false`.
- Every `*Config`, result and engine interface listed below is exported from
  the package entry.

## Engines

### `Vad`

Voice activity detection with a sliding pre-buffer. The bundled
`silero_vad.onnx` is used unless `config.modelPath` overrides it.

| Member | Signature |
| --- | --- |
| `onSpeechStart?` | `(segment: VadSegment) => void` |
| `onSpeechEnd?` | `(segment: VadSegment) => void` |
| `onError?` | `(error: string) => void` |
| `initialize(config)` | `(config: VadConfig): Promise<void>` |
| `isInitialized()` | `(): boolean` |
| `process(samples)` | `(samples: ArrayBuffer): Promise<void>` |
| `pullSegments()` | `(): Promise<VadSegment[]>` |
| `flush()` | `(): Promise<VadSegment[]>` |
| `trimSilence(samples, options?)` | `(samples: ArrayBuffer, options?: VadTrimOptions): Promise<VadTrimResult>` |
| `reset()` | `(): Promise<void>` |

### `OfflineAsr`

Offline (file/chunk) recognition. Model types: `whisper`, `transducer`,
`paraformer`, `zipformer`, `conformer`, `wenet`, `telespeech`, `moonshine`,
`dolphin`, `nemo`, `sense_voice`.

| Member | Signature |
| --- | --- |
| `load(config)` | `(config: AsrModelConfig): Promise<void>` |
| `isLoaded()` | `(): boolean` |
| `recognize(samples)` | `(samples: ArrayBuffer): Promise<AsrResult>` |
| `recognizeFile(path)` | `(path: string): Promise<AsrResult>` |
| `recognizeWithHotwords(samples, hotwords)` | `(samples: ArrayBuffer, hotwords: string): Promise<AsrResult>` |
| `recognizeBatch(samples, hotwords?)` | `(samples: ArrayBuffer[], hotwords?: string): Promise<AsrResult[]>` |
| `unload()` | `(): Promise<void>` |

Hotword-biased decode requires `decodingMethod: "modified_beam_search"`.

### `StreamingAsr`

Streaming recognition with partial/final callbacks.

| Member | Signature |
| --- | --- |
| `onPartialResult?` | `(result: AsrResult) => void` |
| `onFinalResult?` | `(result: AsrResult) => void` |
| `onError?` | `(error: string) => void` |
| `load(config)` | `(config: AsrModelConfig): Promise<void>` |
| `isLoaded()` | `(): boolean` |
| `acceptWaveform(samples)` | `(samples: ArrayBuffer): Promise<void>` |
| `finalize()` | `(): Promise<AsrResult>` |
| `setHotwords(hotwords)` | `(hotwords: string): Promise<void>` |
| `reset()` | `(): Promise<void>` |
| `unload()` | `(): Promise<void>` |

### `Tts`

Text-to-speech. Model types: `kokoro`, `vits`, `matcha`, `pocket`, `zipvoice`.

| Member | Signature |
| --- | --- |
| `onAudioChunk?` | `(chunk: TtsAudioChunk) => void` |
| `load(config)` | `(config: TtsModelConfig): Promise<void>` |
| `isLoaded()` | `(): boolean` |
| `synthesize(text, speed?, reference?, options?)` | `(text: string, speed?: number, reference?: TtsReference, options?: TtsGenerationOptions): Promise<TtsResult>` |
| `synthesizePhonemes(phonemeCodepoints, speed?, reference?, options?)` | `(phonemeCodepoints: number[][], speed?: number, reference?: TtsReference, options?: TtsGenerationOptions): Promise<TtsResult>` |
| `synthesizeWithSpeaker(text, speakerId, speed?, referenceText?, options?)` | `(text: string, speakerId: string, speed?: number, referenceText?: string, options?: TtsGenerationOptions): Promise<TtsResult>` |
| `saveWav(result, path)` | `(result: TtsResult, path: string): Promise<void>` |
| `unload()` | `(): Promise<void>` |

`synthesizePhonemes` bypasses the lexicon with pre-phonemized codepoints; the
Pocket model rejects it. `reference` is the zero-shot prompt for Pocket /
ZipVoice; ZipVoice also needs `reference.text`.

### `SpeakerManager`

Speaker embeddings for enrollment, search, verification and registered-speaker
TTS.

| Member | Signature |
| --- | --- |
| `load(config)` | `(config: SpeakerEmbeddingConfig): Promise<void>` |
| `isLoaded()` | `(): boolean` |
| `computeEmbedding(samples)` | `(samples: ArrayBuffer): Promise<ArrayBuffer>` |
| `dim()` | `(): number` (`0` when nothing is loaded) |
| `getEmbedding(id)` | `(id: string): Promise<ArrayBuffer>` |
| `registerSpeaker(id, name, embedding)` | `(id: string, name: string, embedding: ArrayBuffer): Promise<RegisteredSpeaker>` |
| `registerSpeakerFromFile(id, name, path)` | `(id: string, name: string, path: string): Promise<RegisteredSpeaker>` |
| `listSpeakers()` | `(): Promise<RegisteredSpeaker[]>` |
| `removeSpeaker(id)` | `(id: string): Promise<void>` |
| `search(embedding, threshold)` | `(embedding: ArrayBuffer, threshold: number): Promise<string>` |
| `verify(id, embedding, threshold)` | `(id: string, embedding: ArrayBuffer, threshold: number): Promise<boolean>` |
| `getBestMatches(embedding, threshold, n)` | `(embedding: ArrayBuffer, threshold: number, n: number): Promise<SpeakerMatch[]>` |
| `unload()` | `(): Promise<void>` |

Embeddings are mono f32 floats; the returned `ArrayBuffer` is owned by JS and
needs no manual free.

### `SpeakerDiarization`

Offline who-spoke-when clustering.

| Member | Signature |
| --- | --- |
| `onProgress?` | `(processedChunks: number, totalChunks: number) => void` |
| `load(config)` | `(config: SpeakerDiarizationConfig): Promise<void>` |
| `isLoaded()` | `(): boolean` |
| `getSampleRate()` | `(): number` |
| `process(samples)` | `(samples: ArrayBuffer): Promise<DiarizationResult>` |
| `processFile(path)` | `(path: string): Promise<DiarizationResult>` |
| `unload()` | `(): Promise<void>` |

### `StreamingDiarization`

Incremental diarization over microphone chunks. Feed chunks strictly in order;
do not use `Promise.all` over one stream.

| Member | Signature |
| --- | --- |
| `load(config)` | `(config: StreamingDiarizationConfig): Promise<void>` |
| `isLoaded()` | `(): boolean` |
| `getSampleRate()` | `(): number` |
| `acceptWaveform(samples)` | `(samples: ArrayBuffer): Promise<StreamingDiarizationSegment[]>` |
| `flush()` | `(): Promise<StreamingDiarizationSegment[]>` |
| `getSpeakerCount()` | `(): number` |
| `reset()` | `(): Promise<void>` |
| `unload()` | `(): Promise<void>` |

### `ForcedAligner`

Word/phone timestamps for a known transcript (MFA GMM models).

| Member | Signature |
| --- | --- |
| `load(config)` | `(config: ForcedAlignerConfig): Promise<void>` |
| `isLoaded()` | `(): boolean` |
| `getSampleRate()` | `(): number` |
| `align(samples, text)` | `(samples: ArrayBuffer, text: string): Promise<ForcedAlignmentResult>` |
| `alignFile(path, text)` | `(path: string, text: string): Promise<ForcedAlignmentResult>` |
| `unload()` | `(): Promise<void>` |

### `LanguageId`

Spoken language identification (Whisper-based SLID model).

| Member | Signature |
| --- | --- |
| `load(config)` | `(config: LanguageIdConfig): Promise<void>` |
| `isLoaded()` | `(): boolean` |
| `identify(samples)` | `(samples: ArrayBuffer): Promise<LanguageIdResult>` |
| `identifyFile(path)` | `(path: string): Promise<LanguageIdResult>` |
| `unload()` | `(): Promise<void>` |

### `SpeechEnhancement`

Noise suppression (GTCRN / DPDFNet) and VoxLock target-speaker extraction,
offline and streaming.

| Member | Signature |
| --- | --- |
| `load(config)` | `(config: SpeechEnhancementConfig): Promise<void>` |
| `isLoaded()` | `(): boolean` |
| `getSampleRate()` | `(): number` |
| `denoise(samples)` | `(samples: ArrayBuffer): Promise<EnhancedAudio>` |
| `denoiseFile(path)` | `(path: string): Promise<EnhancedAudio>` |
| `getFrameShiftInSamples()` | `(): number` |
| `processChunk(samples)` | `(samples: ArrayBuffer): Promise<EnhancedAudio>` |
| `flush()` | `(): Promise<EnhancedAudio>` |
| `setVoiceSample(samples, sampleRate?)` | `(samples: ArrayBuffer, sampleRate?: number): Promise<void>` |
| `setVoiceSampleFile(path)` | `(path: string): Promise<void>` |
| `reset()` | `(): Promise<void>` |
| `unload()` | `(): Promise<void>` |

### `SourceSeparation`

Music stem separation (Spleeter pair or a single UVR / MDX-Net model).

| Member | Signature |
| --- | --- |
| `load(config)` | `(config: SourceSeparationConfig): Promise<void>` |
| `isLoaded()` | `(): boolean` |
| `outputSampleRate` | `readonly number` (44100) |
| `numStems` | `readonly number` |
| `separate(channels, sampleRate)` | `(channels: ArrayBuffer[], sampleRate: number): Promise<SourceSeparationResult>` |
| `unload()` | `(): Promise<void>` |

### `AudioTagging`

AudioSet sound-event classification.

| Member | Signature |
| --- | --- |
| `load(config)` | `(config: AudioTaggingConfig): Promise<void>` |
| `isLoaded()` | `(): boolean` |
| `tag(samples, topK?)` | `(samples: ArrayBuffer, topK?: number): Promise<AudioTaggingEvent[]>` |
| `tagFile(path, topK?)` | `(path: string, topK?: number): Promise<AudioTaggingEvent[]>` |
| `unload()` | `(): Promise<void>` |

`topK: -1` returns every label; values in `(0, 1)` are rejected.

### `KeywordSpotter`

Streaming wake-word detection.

| Member | Signature |
| --- | --- |
| `onKeyword?` | `(result: KeywordSpotterResult) => void` |
| `onError?` | `(error: string) => void` |
| `load(config)` | `(config: KeywordSpotterConfig): Promise<void>` |
| `isLoaded()` | `(): boolean` |
| `acceptWaveform(samples)` | `(samples: ArrayBuffer): Promise<void>` |
| `setKeywords(keywords)` | `(keywords: string): Promise<void>` |
| `reset()` | `(): Promise<void>` |
| `unload()` | `(): Promise<void>` |

### `Punctuation`

Punctuation restoration. One instance may hold an offline CT-Transformer model
(`addPunct`) and/or an online CNN-BiLSTM model (`addPunctChunk`); each method
throws when its backing model was not configured.

| Member | Signature |
| --- | --- |
| `load(config)` | `(config: PunctuationConfig): Promise<void>` |
| `isLoaded()` | `(): boolean` |
| `isOfflineLoaded()` | `(): boolean` |
| `isOnlineLoaded()` | `(): boolean` |
| `addPunct(text)` | `(text: string): Promise<string>` |
| `addPunctChunk(text)` | `(text: string): Promise<string>` |
| `unload()` | `(): Promise<void>` |

## Result and data types

| Type | Key fields |
| --- | --- |
| `AsrResult` | `text: string`, `score?`, `startMs?`, `endMs?`, `timestamps?`, `json?` |
| `VadSegment` | `startMs`, `endMs`, `samples: ArrayBuffer` |
| `VadTrimResult` | `samples: ArrayBuffer`, `segments: VadSegment[]` |
| `TtsResult` | `samples: ArrayBuffer`, `sampleRate`, `durationMs` |
| `TtsReference` | `samples: ArrayBuffer`, `sampleRate?`, `text?` |
| `TtsGenerationOptions` | `silenceScale?`, `numSteps?`, `extra?` |
| `TtsAudioChunk` | `samples: ArrayBuffer`, `progress: number` |
| `RegisteredSpeaker` | `id`, `name`, `embeddingPath` |
| `SpeakerMatch` | `id`, `name`, `score` (cosine similarity) |
| `DiarizationSegment` | `startMs`, `endMs`, `speaker`, `confidence?` |
| `DiarizationResult` | `numSpeakers`, `segments: DiarizationSegment[]` |
| `StreamingDiarizationSegment` | `startMs`, `endMs`, `speaker` |
| `ForcedAlignmentInterval` | `startSec`, `endSec`, `text` |
| `ForcedAlignmentTier` | `name: "phones" \| "words"`, `intervals` |
| `ForcedAlignmentResult` | `durationSec`, `textgrid`, `tiers` |
| `LanguageIdResult` | `lang: string` (ISO 639-1) |
| `EnhancedAudio` | `samples: ArrayBuffer`, `sampleRate`, `durationMs` |
| `SourceSeparationStem` | `channels: ArrayBuffer[]`, `numSamples` |
| `SourceSeparationResult` | `stems`, `sampleRate`, `numChannels` |
| `AudioTaggingEvent` | `name`, `index`, `prob` |
| `KeywordSpotterResult` | `keyword`, `tokens`, `timestamps?`, `startMs`, `json?` |

Full field-level types and defaults live in
[`src/specs/OnnxSpeech.nitro.ts`](../src/specs/OnnxSpeech.nitro.ts).
