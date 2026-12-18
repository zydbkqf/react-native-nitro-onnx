// ------------------------------------------------------------------------------
// Nitro TypeScript specifications for react-native-nitro-onnx.
// All numeric audio data is 16 kHz mono PCM f32 unless otherwise noted.
// ------------------------------------------------------------------------------

import type { HybridObject } from "react-native-nitro-modules";

/** All speech hybrid objects are implemented in C++ on both platforms. */
export type SpeechPlatforms = { ios: "c++"; android: "c++" };

/**
 * ONNX Runtime / sherpa-onnx execution provider accepted by the speech configs.
 *
 * `"qnn"` has two routes:
 * - `.bin` / `.so` artifacts (with an optional `context_binary`) go to sherpa's
 *   native QNN backend, for both online and offline ASR.
 * - A plain `.onnx` can be appended to the ORT QNN Execution Provider only on the
 *   online transducer/CTC path. **Offline ASR does not route a `.onnx` to the
 *   QNN EP**: an offline `.onnx` with `provider: "qnn"` is rejected at recognizer
 *   creation and retried on CPU; for offline QNN use a native static-shape
 *   `.bin` / `.so` context binary.
 */
export type SpeechProvider = "cpu" | "coreml" | "qnn" | "nnapi" | "xnnpack";

// ------------------------------------------------------------------------------
// Common types
// ------------------------------------------------------------------------------

/** Audio format constants used across the module. */
export interface AudioFormat {
  /** Sample rate in Hz. Always 16000 for this module. */
  sampleRate: number;
  /** Number of channels. Always 1 (mono). */
  channels: number;
  /** PCM sample format. */
  sampleFormat: "f32le" | "s16le";
}

/** Generic result wrapper for operations that may fail on the native side. */
export interface Result<T> {
  success: boolean;
  data?: T;
  error?: string;
}

// ------------------------------------------------------------------------------
// VAD
// ------------------------------------------------------------------------------

export interface VadConfig {
  /**
   * Optional path to a custom Silero VAD onnx model.
   * If omitted, the bundled silero_vad.onnx resource is used.
   */
  modelPath?: string;
  /** Threshold for speech start detection, range 0..1. Default: 0.5. */
  threshold?: number;
  /** Minimum silence duration in milliseconds before speech ends. Default: 500. */
  minSilenceDurationMs?: number;
  /** Minimum speech duration in milliseconds. Default: 250. */
  minSpeechDurationMs?: number;
  /** How many milliseconds of audio to keep before onSpeechStart. Default: 300. */
  preBufferMs?: number;
  /** Enable sherpa-onnx debug logging for this model. Default: false. */
  debug?: boolean;
}

/** VAD segment delivered after speech ends or on explicit pull. */
export interface VadSegment {
  /** Start offset in milliseconds relative to stream start. */
  startMs: number;
  /** End offset in milliseconds. */
  endMs: number;
  /** Audio samples as 16 kHz mono f32 PCM. */
  samples: ArrayBuffer;
}

/** Options for {@link Vad.trimSilence}. */
/**
 * Bounds applied when native code reads an audio file from disk.
 *
 * Only one of the two bounds can be derived from the container itself, which is
 * why both exist:
 * - WAV declares its sample rate and duration in the header, so it is bounded by
 *   `maxDurationSeconds`; the file is decoded in blocks and never fully resident.
 * - Raw PCM carries only a byte count, so it is bounded by `maxFileBytes`.
 *
 * The decoded length has to be bounded at all because the offline recognizers
 * take the whole utterance in a single call, so the mono result must exist as
 * one buffer. A zero (or negative) value disables the corresponding bound.
 */
export interface AudioReadLimits {
  /**
   * Cap on the file size in bytes. Applies to raw PCM, which declares no
   * duration. Default: 256 MiB.
   */
  maxFileBytes?: number;
  /** Cap on the decoded audio length in seconds. Default: 3600 (one hour). */
  maxDurationSeconds?: number;
}

export interface VadTrimOptions {
  /**
   * Milliseconds of audio kept on each side of a speech turn. VAD detects the
   * onset one window late, so 0 clips word onsets (/s/, /f/, /θ/). Default: 120.
   */
  padMs?: number;
  /**
   * Merge turns separated by a gap no larger than this into a single output
   * segment. 0 keeps every turn separate. Default: 0.
   */
  mergeGapMs?: number;
  /**
   * Return the untouched input audio when no speech is detected, instead of an
   * empty buffer. Default: false.
   */
  keepAudioWhenSilent?: boolean;
}

/** Result of a one-shot silence trim over a whole buffer. */
export interface VadTrimResult {
  /** Concatenated speech, 16 kHz mono f32 PCM. */
  samples: ArrayBuffer;
  /**
   * Spans of the ORIGINAL buffer that were kept, so callers can map timestamps
   * of downstream results (ASR, alignment) back to the untrimmed timeline.
   *
   * These are offsets only: `segments[i].samples` is always empty here, because
   * the audio lives once in `samples`. Slice it by sample index instead of
   * using `VadSegment.samples` when you need per-span PCM.
   */
  segments: VadSegment[];
}

/** VAD events delivered asynchronously to JS. */
export interface VadEvents {
  onSpeechStart?: (segment: VadSegment) => void;
  onSpeechEnd?: (segment: VadSegment) => void;
  onError?: (error: string) => void;
}

/** Voice Activity Detection hybrid object. */
export interface Vad extends HybridObject<SpeechPlatforms> {
  /** Optional callback invoked when speech starts. */
  onSpeechStart?: (segment: VadSegment) => void;
  /** Optional callback invoked when speech ends. */
  onSpeechEnd?: (segment: VadSegment) => void;
  /** Optional callback invoked on VAD errors. */
  onError?: (error: string) => void;
  /** Initialize the VAD engine. Must be called before process. */
  initialize(config: VadConfig): Promise<void>;
  /** Returns true if the engine is ready to process audio. */
  isInitialized(): boolean;
  /** Feed a chunk of 16 kHz mono f32 PCM audio. Runs on a background thread. */
  process(samples: ArrayBuffer): Promise<void>;
  /** Pull any buffered speech segment(s) without waiting for speech end. */
  pullSegments(): Promise<VadSegment[]>;
  /**
   * Flush the in-flight speech turn so its tail — including the audio that does
   * not fill a full VAD window — is emitted instead of being dropped.
   */
  flush(): Promise<VadSegment[]>;
  /**
   * Trim silence from a complete 16 kHz mono f32 buffer in one call.
   *
   * Unlike `process`/`flush`, this does not touch the streaming state: it runs on
   * a dedicated detector owned internally by this object, so it can be called
   * while a microphone stream is running.
   *
   * Returns the concatenated speech plus the spans of the input it came from.
   * When nothing is detected the result is empty unless `keepAudioWhenSilent`.
   */
  trimSilence(samples: ArrayBuffer, options?: VadTrimOptions): Promise<VadTrimResult>;
  /** Reset internal state and buffers. */
  reset(): Promise<void>;
}

// ------------------------------------------------------------------------------
// ASR
// ------------------------------------------------------------------------------

export type AsrModelType =
  | "whisper"
  | "transducer"
  | "paraformer"
  | "zipformer"
  | "conformer"
  | "wenet"
  | "telespeech"
  | "moonshine"
  | "dolphin"
  | "nemo"
  | "sense_voice";

export interface AsrModelConfig {
  type: AsrModelType;
  /** Directory containing all model files. */
  modelDir: string;
  /** Path to tokens.txt or equivalent vocabulary file. */
  tokensPath: string;
  /** Whisper: encoder + decoder ONNX files. */
  whisperEncoder?: string;
  whisperDecoder?: string;
  /** Transducer / Zipformer / Conformer: encoder/decoder/joiner. */
  encoder?: string;
  decoder?: string;
  joiner?: string;
  /**
   * Single-model families (Paraformer / Wenet / Telespeech / Dolphin / NeMo / SenseVoice).
   * Moonshine: `model` is preprocessor.onnx, `encoder` is encoder.onnx,
   * `decoder` is uncached_decoder.onnx (or merged_decoder.onnx when `joiner` is unset),
   * `joiner` is cached_decoder.onnx.
   */
  model?: string;
  /** NeMo config file (.yaml). */
  config?: string;
  /** Number of threads for ONNX Runtime. Default: 2. */
  numThreads?: number;
  /** Decode method, e.g. "greedy_search" or "modified_beam_search". */
  decodingMethod?: string;
  /** Max active paths for beam search. */
  maxActivePaths?: number;
  /** Whisper language hint, e.g. "en", "zh". */
  language?: string;
  /** SenseVoice: whether to use itn. */
  useItn?: boolean;
  /**
   * Path to a hotwords file (one hotword per line, BPE tokens separated by
   * spaces). Applies to both offline and streaming recognizers.
   * Requires `decodingMethod: "modified_beam_search"`.
   */
  hotwordsFile?: string;
  /**
   * In-memory hotwords text in the same format as `hotwordsFile`.
   * When set, overrides `hotwordsFile`.
   */
  hotwordsBuf?: string;
  /** Bonus score added to each hotword token during decoding. Default: 1.5. */
  hotwordsScore?: number;
  /**
   * Comma-separated rule FST files for inverse text normalization (ITN),
   * applied to the recognition text before it is returned, e.g.
   * "number.fst,date.fst,phone.fst". Paths are resolved against `modelDir`
   * unless absolute. Empty (default) disables ITN.
   */
  ruleFsts?: string;
  /**
   * Comma-separated FAR archives with additional ITN / text-processing rules.
   * Paths are resolved against `modelDir` unless absolute.
   */
  ruleFars?: string;
  /** Enable sherpa-onnx debug logging for this model. Default: false. */
  debug?: boolean;
  /**
   * Execution provider for ONNX Runtime.
   * Default: `"cpu"`. `"coreml"` is Apple-only; `"qnn"` / `"nnapi"` / `"xnnpack"`
   * are Android-oriented options. Accelerators are never selected automatically:
   * benchmark against `provider: "cpu"` first.
   *
   * For `"qnn"`: `.bin` / `.so` context binaries go to sherpa's native QNN
   * backend. A plain `.onnx` can be appended to the ORT QNN EP only on the
   * streaming (online) transducer/CTC path; offline ASR routes no `.onnx` to the
   * QNN EP — an offline `.onnx` with `provider: "qnn"` is rejected and retried on
   * CPU, so ship a native `.bin` / `.so` for offline QNN.
   */
  provider?: SpeechProvider;
  /**
   * QNN only (`provider: "qnn"`). Path to `libQnnHtp.so`. Empty (default)
   * resolves the library bundled in the app by soname.
   */
  qnnBackendLib?: string;
  /**
   * QNN only. Path to `libQnnSystem.so`; required when `encoder`, `decoder` and
   * `joiner` are QNN context binaries (`*.bin`). Empty (default) resolves the
   * bundled library by soname.
   *
   * Context binaries are not configured separately: when all three model fields
   * end in `.bin` they are passed to sherpa in that order (encoder, decoder,
   * joiner) as its three-entry context binary list. A partial set is rejected by
   * sherpa, so either set all three to `.bin` files or none.
   */
  qnnSystemLib?: string;
}

export interface AsrResult {
  text: string;
  /** Confidence score when available. */
  score?: number;
  /** Start offset in milliseconds. */
  startMs?: number;
  /** End offset in milliseconds. */
  endMs?: number;
  /** Word / token timestamps when supported by the model. */
  timestamps?: number[];
  /** Raw JSON metadata from the recognizer. */
  json?: string;
}

export interface StreamingAsrEvents {
  onPartialResult?: (result: AsrResult) => void;
  onFinalResult?: (result: AsrResult) => void;
  onError?: (error: string) => void;
}

/** Offline (file/chunk) ASR hybrid object. */
export interface OfflineAsr extends HybridObject<SpeechPlatforms> {
  /** Preload the model singleton. */
  load(config: AsrModelConfig): Promise<void>;
  isLoaded(): boolean;
  /** Recognize a full buffer of 16 kHz mono f32 PCM. */
  recognize(samples: ArrayBuffer): Promise<AsrResult>;
  /** Recognize from a file path (native side reads the audio). */
  recognizeFile(path: string, limits?: AudioReadLimits): Promise<AsrResult>;
  /**
   * Recognize a buffer with per-utterance hotwords.
   * Uses `SherpaOnnxCreateOfflineStreamWithHotwords` under the hood, so the
   * recognizer must be created with `decodingMethod: "modified_beam_search"`.
   * `hotwords` is a space-separated list of BPE tokens, e.g. "▁HELLO ▁WORLD".
   */
  recognizeWithHotwords(samples: ArrayBuffer, hotwords: string): Promise<AsrResult>;
  /**
   * Decode several complete utterances in one batched call
   * (`SherpaOnnxDecodeMultipleOfflineStreams`). Results come back in input
   * order, one per buffer. `hotwords` applies to every utterance and is
   * optional (requires `decodingMethod: "modified_beam_search"`).
   *
   * Batched decoding amortises the per-call overhead of the encoder/decoder,
   * at the cost of higher peak memory (every stream keeps its own features
   * and encoder state). Measure the win on your own clips before relying on
   * it; for long audio or memory-constrained devices N sequential calls may
   * be the better trade. Empty buffers are rejected: a stream without audio
   * crashes the batched decode inside sherpa.
   */
  recognizeBatch(samples: ArrayBuffer[], hotwords?: string): Promise<AsrResult[]>;
  unload(): Promise<void>;
}

/** Streaming ASR hybrid object. */
export interface StreamingAsr extends HybridObject<SpeechPlatforms> {
  /** Optional callback invoked when a partial recognition result is available. */
  onPartialResult?: (result: AsrResult) => void;
  /** Optional callback invoked when a final recognition result is available. */
  onFinalResult?: (result: AsrResult) => void;
  /** Optional callback invoked on ASR errors. */
  onError?: (error: string) => void;
  load(config: AsrModelConfig): Promise<void>;
  isLoaded(): boolean;
  /** Feed streaming audio. */
  acceptWaveform(samples: ArrayBuffer): Promise<void>;
  /** Signal end of stream and return final result. */
  finalize(): Promise<AsrResult>;
  /**
   * Replace the per-stream hotwords and recreate the decoding stream via
   * `SherpaOnnxCreateOnlineStreamWithHotwords`. Any audio already accepted is
   * discarded; call this before feeding a new utterance.
   * Pass an empty string to clear hotwords and fall back to the config-level
   * `hotwordsFile` / `hotwordsBuf`.
   */
  setHotwords(hotwords: string): Promise<void>;
  reset(): Promise<void>;
  unload(): Promise<void>;
}

// ------------------------------------------------------------------------------
// TTS
// ------------------------------------------------------------------------------

export type TtsModelType =
  | "kokoro"
  | "vits"
  | "matcha"
  | "pocket"
  | "zipvoice";

export interface TtsModelConfig {
  type: TtsModelType;
  /** Directory containing all model files. */
  modelDir: string;
  /**
   * Single ONNX model file for Kokoro / VITS / ZipVoice.
   * For Matcha, use acousticModel + vocoder instead.
   */
  model?: string;
  /** Acoustic model ONNX file (Matcha only). */
  acousticModel?: string;
  /**
   * Vocoder ONNX file — required for Matcha (e.g. hifigan) and ZipVoice
   * (e.g. vocos_24khz.onnx, downloaded separately from sherpa-onnx's
   * vocoder-models release; it is not bundled inside the decoder).
   */
  vocoder?: string;
  /** Tokens / lexicon files. */
  tokens?: string;
  lexicon?: string;
  /** Kokoro / Matcha voice data (e.g. voices.bin). */
  voices?: string;
  /**
   * @deprecated Ignored since sherpa-onnx 2.0, which no longer ships
   * espeak-ng. TTS models that phonemize from a lexicon (Kokoro / Matcha /
   * ZipVoice) now need `lexicon`; VITS maps text through `tokens` only, so
   * give it pre-phonemized codepoints when its token set is phoneme-based.
   * Passing this only logs a warning.
   */
  espeakNgData?: string;
  /**
   * @deprecated Unused since sherpa-onnx 1.12.15; kept for API compatibility.
   */
  dictDir?: string;
  /** Pocket: lm_main ONNX file. */
  lmMain?: string;
  /** Pocket: lm_flow ONNX file. */
  lmFlow?: string;
  /** Pocket: text conditioner ONNX file. */
  textConditioner?: string;
  /** Pocket: encoder ONNX file. */
  pocketEncoder?: string;
  /** Pocket: decoder ONNX file. */
  pocketDecoder?: string;
  /** Pocket: vocab.json file. */
  vocabJson?: string;
  /** Pocket: token_scores.json file. */
  tokenScoresJson?: string;
  /** ZipVoice: encoder ONNX file. */
  zipvoiceEncoder?: string;
  /** ZipVoice: decoder ONNX file. */
  zipvoiceDecoder?: string;
  /** Pocket: config JSON. */
  config?: string;
  /** Number of ONNX Runtime threads. Default: 2. */
  numThreads?: number;
  /** Output sample rate (some models produce 24 kHz). Default: 16000. */
  outputSampleRate?: number;
  /** Speaker ID for multi-speaker models. */
  speakerId?: number;
  /** Speed factor, e.g. 1.0. */
  speed?: number;
  /**
   * Comma-separated rule FST files for text normalization (TN) applied to the
   * input text before synthesis, e.g. "date.fst,phone.fst,number.fst". Paths
   * are resolved against `modelDir` unless absolute. Empty (default) disables
   * normalization.
   */
  ruleFsts?: string;
  /**
   * Comma-separated FAR archives with additional TN / text-processing rules.
   * Paths are resolved against `modelDir` unless absolute.
   */
  ruleFars?: string;
  /** Enable sherpa-onnx debug logging for this model. Default: false. */
  debug?: boolean;
  /**
   * Execution provider for ONNX Runtime. Default: `"cpu"`.
   * `"coreml"` is Apple-only; `"qnn"` / `"nnapi"` / `"xnnpack"` are Android-oriented.
   */
  provider?: SpeechProvider;
}

export interface TtsResult {
  /** Synthesized audio as 16 kHz mono f32 PCM (or configured output sample rate). */
  samples: ArrayBuffer;
  sampleRate: number;
  /** Duration in milliseconds. */
  durationMs: number;
}

/**
 * Zero-shot / voice-cloning reference used by Pocket and ZipVoice.
 * Pocket needs `samples` only; ZipVoice also needs `text` (the transcript of
 * the reference audio).
 */
export interface TtsReference {
  /** Reference audio as mono f32 PCM. */
  samples: ArrayBuffer;
  /** Sample rate of `samples` in Hz. Default: 16000. */
  sampleRate?: number;
  /**
   * Transcript of the reference audio.
   * Required by ZipVoice; ignored by Pocket.
   */
  text?: string;
}

/** Text-to-speech hybrid object. */
/**
 * Per-generation overrides mapped straight onto SherpaOnnxGenerationConfig.
 * Every field is optional; omitting one (or passing 0 / "") keeps the sherpa
 * default (silenceScale 0.2, numSteps 5, no extras).
 */
export interface TtsGenerationOptions {
  /** Scale applied to the silence between sentences (default 0.2). */
  silenceScale?: number;
  /** Flow-matching steps for ZipVoice / Pocket style models (default 5). */
  numSteps?: number;
  /**
   * Model-specific JSON object as a string, e.g. `{"seed":42}` or
   * `{"lang":"en"}`. Invalid JSON is logged and ignored by sherpa.
   */
  extra?: string;
}

/** One incrementally generated audio chunk. */
export interface TtsAudioChunk {
  /**
   * Newly generated f32 PCM (never repeated across chunks) at the model
   * sample rate — not resampled to `outputSampleRate`.
   */
  samples: ArrayBuffer;
  /** Generation progress in [0, 1]. */
  progress: number;
}

export interface Tts extends HybridObject<SpeechPlatforms> {
  /**
   * Optional incremental callback fired while a `synthesize*` call runs. Chunks
   * arrive on the inference thread, so keep the handler cheap (copy and hand
   * off). The promise still resolves with the complete audio.
   */
  onAudioChunk?: (chunk: TtsAudioChunk) => void;
  load(config: TtsModelConfig): Promise<void>;
  isLoaded(): boolean;
  /**
   * Synthesize text into audio on a background thread. Optional speed override.
   * Pass `reference` for zero-shot voice cloning (Pocket / ZipVoice).
   */
  synthesize(
    text: string,
    speed?: number,
    reference?: TtsReference,
    options?: TtsGenerationOptions
  ): Promise<TtsResult>;
  /**
   * Synthesize from pre-phonemized input (external G2P), bypassing the lexicon.
   *
   * This is the escape hatch for models whose language/lexicon coverage is
   * incomplete: phonemize the text yourself (e.g. piper_phonemize) and pass the
   * resulting Unicode codepoints. `phonemeCodepoints` holds one array per
   * sentence; every sentence must be non-empty. When set, the text is ignored.
   *
   * Supported by VITS, Matcha, Kokoro, Kitten and ZipVoice. The Pocket model
   * ignores phoneme codepoints, so this method rejects it instead of returning
   * silence. Values must be finite integers in `[0, 0x10FFFF]`.
   */
  synthesizePhonemes(
    phonemeCodepoints: number[][],
    speed?: number,
    reference?: TtsReference,
    options?: TtsGenerationOptions
  ): Promise<TtsResult>;
  /**
   * Synthesize with a speaker reference.
   * `speakerId` is either a numeric model speaker index ("0", "1", ... for
   * Kokoro/VITS multi-speaker) or a registered speaker ID from
   * `registerSpeaker` / `registerSpeakerFromFile` (zero-shot models such as
   * Pocket / ZipVoice require the reference audio stored by
   * `registerSpeakerFromFile`).
   * `referenceText` is the transcript of that stored reference audio and is
   * required by ZipVoice.
   */
  synthesizeWithSpeaker(
    text: string,
    speakerId: string,
    speed?: number,
    referenceText?: string,
    options?: TtsGenerationOptions
  ): Promise<TtsResult>;
  /** Save TTS result as a WAV file at the given path. */
  saveWav(result: TtsResult, path: string): Promise<void>;
  unload(): Promise<void>;
}

// ------------------------------------------------------------------------------
// Voice cloning / speaker management
// ------------------------------------------------------------------------------

export interface SpeakerEmbeddingConfig {
  /** Directory containing the speaker embedding model. */
  modelDir: string;
  /** Model ONNX file. */
  model: string;
  numThreads: number;
}

export interface RegisteredSpeaker {
  /** Stable speaker ID. */
  id: string;
  /** Optional display name. */
  name: string;
  /** Stored embedding file path on native side. */
  embeddingPath: string;
}

/** One speaker match returned by `getBestMatches`. */
export interface SpeakerMatch {
  /** Speaker ID. */
  id: string;
  /** Display name. */
  name: string;
  /** Cosine similarity score. Larger means more similar. */
  score: number;
}

/** Speaker embedding and voice cloning hybrid object. */
export interface SpeakerManager extends HybridObject<SpeechPlatforms> {
  load(config: SpeakerEmbeddingConfig): Promise<void>;
  isLoaded(): boolean;
  /** Compute an embedding from reference 16 kHz mono f32 PCM audio. */
  computeEmbedding(samples: ArrayBuffer): Promise<ArrayBuffer>;
  /**
   * Embedding dimension of the loaded model (sherpa-onnx
   * `SherpaOnnxSpeakerEmbeddingManagerDim`). Returns 0 when nothing is loaded.
   */
  dim(): number;
  /**
   * Stored embedding of an enrolled speaker as mono f32 bytes, the same layout
   * `computeEmbedding` returns. Rejects when `id` is unknown.
   *
   * Backed by `SherpaOnnxSpeakerEmbeddingManagerGetEmbedding`; the native copy
   * is released right after being handed to JS, so there is no separate
   * `destroyEmbedding` to call — the returned `ArrayBuffer` owns the data.
   */
  getEmbedding(id: string): Promise<ArrayBuffer>;
  /**
   * Register a speaker embedding for later TTS use.
   * Note: embedding-only records cannot drive zero-shot TTS; use
   * `registerSpeakerFromFile` when you need voice cloning with Pocket.
   */
  registerSpeaker(id: string, name: string, embedding: ArrayBuffer): Promise<RegisteredSpeaker>;
  /**
   * Register from a reference audio file. Stores both the speaker embedding
   * and the reference audio required by zero-shot TTS models.
   */
  registerSpeakerFromFile(
    id: string,
    name: string,
    path: string,
    limits?: AudioReadLimits
  ): Promise<RegisteredSpeaker>;
  /** List registered speakers. */
  listSpeakers(): Promise<RegisteredSpeaker[]>;
  /** Remove a registered speaker. */
  removeSpeaker(id: string): Promise<void>;
  /**
   * Search for the best matching enrolled speaker.
   * Returns the matched speaker ID, or an empty string when nothing passes
   * `threshold` (cosine similarity in [0, 1]).
   */
  search(embedding: ArrayBuffer, threshold: number): Promise<string>;
  /** Verify that `embedding` belongs to the enrolled speaker `id`. */
  verify(id: string, embedding: ArrayBuffer, threshold: number): Promise<boolean>;
  /**
   * Return up to `n` enrolled speakers with similarity >= `threshold`,
   * sorted by descending score.
   */
  getBestMatches(embedding: ArrayBuffer, threshold: number, n: number): Promise<SpeakerMatch[]>;
  unload(): Promise<void>;
}

// ------------------------------------------------------------------------------
// Speaker diarization
// ------------------------------------------------------------------------------

export interface SpeakerDiarizationConfig {
  /** Directory containing all diarization model files. */
  modelDir: string;
  /** Speaker segmentation ONNX model (e.g. pyannote segmentation). */
  segmentationModel: string;
  /** Speaker embedding extractor ONNX model. */
  embeddingModel: string;
  /**
   * Known number of speakers. When > 0, `threshold` is ignored.
   * Setting this is strongly recommended when the speaker count is known.
   */
  numClusters?: number;
  /** Clustering distance threshold used when `numClusters` is unknown. Default: 0.5. */
  threshold?: number;
  /** Discard segments shorter than this many seconds. Default: 0.3. */
  minDurationOn?: number;
  /** Merge gaps shorter than this many seconds. Default: 0.5. */
  minDurationOff?: number;
  /**
   * Compute a per-segment confidence score (sherpa-onnx 2.0+). Default: true.
   * Disable it to save a little clustering time; `DiarizationSegment.confidence`
   * is then `undefined`.
   */
  computeConfidence?: boolean;
  numThreads?: number;
  debug?: boolean;
  provider?: SpeechProvider;
}

export interface DiarizationSegment {
  /** Segment start offset in milliseconds. */
  startMs: number;
  /** Segment end offset in milliseconds. */
  endMs: number;
  /** Speaker cluster index (0-based). */
  speaker: number;
  /**
   * Clustering confidence for this segment in [-1, 1] (higher is more
   * confident). `undefined` when unavailable — `computeConfidence: false`, or
   * the score could not be computed for this segment.
   */
  confidence?: number;
}

export interface DiarizationResult {
  /** Number of distinct speakers found. */
  numSpeakers: number;
  /** Segments sorted by start time. */
  segments: DiarizationSegment[];
}

/** Offline speaker diarization hybrid object. */
export interface SpeakerDiarization extends HybridObject<SpeechPlatforms> {
  /**
   * Optional progress callback fired once per processed embedding chunk while
   * `process` / `processFile` runs. Both arguments are chunk counts, so
   * `processed / total` is the completion ratio; `total` is 0 until known.
   *
   * Runs on the inference thread — keep the body cheap and never block.
   * This is a notification only: sherpa-onnx ignores the native callback's
   * return value, so progress cannot cancel the run. Throwing from the callback
   * makes the promise reject once the run finishes (the result is dropped).
   */
  onProgress?: (processedChunks: number, totalChunks: number) => void;
  load(config: SpeakerDiarizationConfig): Promise<void>;
  isLoaded(): boolean;
  /** Required input sample rate in Hz. */
  getSampleRate(): number;
  /** Run diarization on mono f32 PCM at `getSampleRate()`. */
  process(samples: ArrayBuffer): Promise<DiarizationResult>;
  /** Run diarization on a WAV / raw PCM file. */
  processFile(path: string, limits?: AudioReadLimits): Promise<DiarizationResult>;
  unload(): Promise<void>;
}

// ------------------------------------------------------------------------------
// Streaming speaker diarization
// ------------------------------------------------------------------------------

export interface StreamingDiarizationConfig {
  /** Directory containing the embedding model (and the VAD model when given). */
  modelDir: string;
  /** Speaker embedding model file name, e.g. "campplus.onnx". */
  embeddingModel: string;
  /**
   * Optional Silero VAD model file name (relative to `modelDir`) or absolute
   * path. Omitted: the bundled silero_vad.onnx is used.
   */
  vadModel?: string;
  /**
   * Cosine similarity a turn must reach to join an existing speaker.
   * Lower assigns fewer speakers (more merging); default 0.7.
   * Must be in (0, 1]: cosine similarity itself spans [-1, 1], so a value above
   * 1 can never be met (every turn becomes a new speaker) and a negative one
   * accepts genuinely dissimilar turns (over-merging).
   */
  threshold?: number;
  /** Silence in seconds that ends a turn; must be >= 0. Default: 0.5. */
  minSilenceDuration?: number;
  /** Minimum speech in seconds to open a turn; must be >= 0. Default: 0.25. */
  minSpeechDuration?: number;
  /** Turns shorter than this (seconds) are dropped; must be >= 0. Default: 0.3. */
  minSegmentDuration?: number;
  /** Embedding extraction threads; must be >= 1. Default: 1. */
  numThreads?: number;
  debug?: boolean;
}

export interface StreamingDiarizationSegment {
  /** Turn start offset in milliseconds from the beginning of the stream. */
  startMs: number;
  /** Turn end offset in milliseconds. */
  endMs: number;
  /** Speaker id (0-based, assigned in order of appearance); -1 if unknown. */
  speaker: number;
}

/**
 * Streaming speaker diarization hybrid object.
 *
 * Turns are cut by VAD and labelled by incremental embedding clustering, so
 * this runs with bounded latency instead of waiting for the whole recording.
 * Use `SpeakerDiarization` for the more accurate offline pipeline.
 *
 * Feed chunks strictly in order (await one `acceptWaveform` before the next):
 * calls run on the native worker pool and the mutex only keeps them from
 * overlapping, not from reordering. Avoid `Promise.all` over one stream.
 */
export interface StreamingDiarization extends HybridObject<SpeechPlatforms> {
  load(config: StreamingDiarizationConfig): Promise<void>;
  isLoaded(): boolean;
  /** Required input sample rate in Hz (always 16000). */
  getSampleRate(): number;
  /** Feed 16 kHz mono f32 PCM; resolves with the turns completed by this chunk. */
  acceptWaveform(samples: ArrayBuffer): Promise<StreamingDiarizationSegment[]>;
  /** Flush the last (possibly sub-window) turn and return it. */
  flush(): Promise<StreamingDiarizationSegment[]>;
  /** Number of speakers discovered so far. */
  getSpeakerCount(): number;
  /** Drop buffered audio and speakers, keeping the loaded models. */
  reset(): Promise<void>;
  unload(): Promise<void>;
}

// ------------------------------------------------------------------------------
// Forced alignment
// ------------------------------------------------------------------------------

export interface ForcedAlignerConfig {
  /**
   * Directory of the alignment model bundle: meta.json, final.alimdl, tree and
   * (for splice+LDA chains) lda.mat.
   */
  modelDir: string;
  /** Pronunciation lexicon file name (relative to modelDir) or absolute path. */
  lexicon: string;
  /** Decoding beam; 0 keeps the sherpa-onnx default (10). */
  beam?: number;
  /** Retry beam used when the first pass fails; 0 keeps the default (40). */
  retryBeam?: number;
  /** Transition-probability scale; 0 keeps the default (1). */
  transitionScale?: number;
  /** Self-loop scale; 0 keeps the default (0.1). */
  selfLoopScale?: number;
  /** Acoustic likelihood scale; 0 keeps the default (0.1). */
  acousticScale?: number;
  debug?: boolean;
}

export interface ForcedAlignmentInterval {
  /** Start time in seconds. */
  startSec: number;
  /** End time in seconds. */
  endSec: number;
  /** Word (words tier) or phone symbol (phones tier); empty across silence gaps. */
  text: string;
}

export interface ForcedAlignmentTier {
  /** "phones" or "words". */
  name: string;
  intervals: ForcedAlignmentInterval[];
}

export interface ForcedAlignmentResult {
  /** Duration of the aligned audio in seconds. */
  durationSec: number;
  /** The whole alignment as a Praat TextGrid document. */
  textgrid: string;
  /** Tiers in order: phones, then words. Empty when nothing could be aligned. */
  tiers: ForcedAlignmentTier[];
}

/**
 * Word-level forced alignment (audio + transcript -> timestamps).
 * Backed by sherpa-onnx MFA GMM models.
 */
export interface ForcedAligner extends HybridObject<SpeechPlatforms> {
  load(config: ForcedAlignerConfig): Promise<void>;
  isLoaded(): boolean;
  /** Required input sample rate in Hz (always 16000). */
  getSampleRate(): number;
  /** Align 16 kHz mono f32 PCM against `text` (space-separated words). */
  align(samples: ArrayBuffer, text: string): Promise<ForcedAlignmentResult>;
  /** Align a WAV / raw PCM file against `text`. */
  alignFile(path: string, text: string, limits?: AudioReadLimits): Promise<ForcedAlignmentResult>;
  unload(): Promise<void>;
}

// ------------------------------------------------------------------------------
// Spoken language identification
// ------------------------------------------------------------------------------

export interface LanguageIdConfig {
  /** Directory containing the SLID model files. */
  modelDir: string;
  /** Whisper encoder ONNX file. */
  whisperEncoder: string;
  /** Whisper decoder ONNX file. */
  whisperDecoder: string;
  numThreads?: number;
  debug?: boolean;
  provider?: SpeechProvider;
}

export interface LanguageIdResult {
  /** Predicted ISO 639-1 language code, e.g. "en", "zh", "de". */
  lang: string;
}

/** Spoken language identification hybrid object. */
export interface LanguageId extends HybridObject<SpeechPlatforms> {
  load(config: LanguageIdConfig): Promise<void>;
  isLoaded(): boolean;
  /** Identify the spoken language of a 16 kHz mono f32 PCM buffer. */
  identify(samples: ArrayBuffer): Promise<LanguageIdResult>;
  /** Identify the spoken language of a WAV / raw PCM file. */
  identifyFile(path: string, limits?: AudioReadLimits): Promise<LanguageIdResult>;
  unload(): Promise<void>;
}

// ------------------------------------------------------------------------------
// Speech enhancement
// ------------------------------------------------------------------------------

export type DenoiserType = "gtcrn" | "dpdfnet" | "voxlock";

export interface SpeechEnhancementConfig {
  /** Directory containing the denoiser model. */
  modelDir: string;
  /** Denoiser ONNX model file (e.g. `gtcrn_simple.onnx`). */
  model: string;
  /** Model family. Default: "gtcrn". */
  denoiserType?: DenoiserType;
  /** DPDFNet only: attenuation limit in dB. 0 disables the limit. */
  attenuationLimitDb?: number;
  /**
   * VoxLock only: enrollment encoder model file (`enroll.onnx`). Required.
   * Alternatively a chunked model variant can be given (see `chunkModel`).
   */
  enrollModel?: string;
  /** VoxLock only: chunk stream model file (`chunk.onnx`, int8 variants work). */
  chunkModel?: string;
  /**
   * VoxLock only: enrollment clip of the target speaker (WAV, ≥ 3 s). When
   * omitted, the speaker is taken from the input audio itself.
   */
  voiceSamplePath?: string;
  numThreads?: number;
  debug?: boolean;
  provider?: SpeechProvider;
}

export interface EnhancedAudio {
  /** Enhanced mono f32 PCM. Empty when the stream has not produced output yet. */
  samples: ArrayBuffer;
  sampleRate: number;
  /** Duration in milliseconds. */
  durationMs: number;
}

/** Speech enhancement (denoising) hybrid object, offline and streaming. */
export interface SpeechEnhancement extends HybridObject<SpeechPlatforms> {
  load(config: SpeechEnhancementConfig): Promise<void>;
  isLoaded(): boolean;
  /** Required input sample rate in Hz. */
  getSampleRate(): number;
  /** Offline: denoise a complete buffer of mono f32 PCM. */
  denoise(samples: ArrayBuffer): Promise<EnhancedAudio>;
  /** Offline: denoise a WAV / raw PCM file. */
  denoiseFile(path: string, limits?: AudioReadLimits): Promise<EnhancedAudio>;
  /** Streaming: recommended chunk size in samples. */
  getFrameShiftInSamples(): number;
  /**
   * Streaming: process one chunk of mono f32 PCM.
   * Returns audio with empty `samples` when not enough input has been
   * accumulated yet.
   */
  processChunk(samples: ArrayBuffer): Promise<EnhancedAudio>;
  /** Streaming: flush buffered samples and reset for a new utterance. */
  flush(): Promise<EnhancedAudio>;
  /**
   * VoxLock only: enroll the speaker to keep from a voice sample (≥ 3 s of that
   * speaker). Overrides the configured `voiceSamplePath`, resets the streaming
   * denoiser so the clip takes effect immediately, and is remembered for the
   * other denoiser if it has not been created yet.
   */
  setVoiceSample(samples: ArrayBuffer, sampleRate?: number): Promise<void>;
  /** VoxLock only: `setVoiceSample` from a WAV file. */
  setVoiceSampleFile(path: string, limits?: AudioReadLimits): Promise<void>;
  /** Streaming: reset internal state. */
  reset(): Promise<void>;
  unload(): Promise<void>;
}

// ------------------------------------------------------------------------------
// Source separation (music stem splitting)
// ------------------------------------------------------------------------------

/**
 * Source separation configuration. Configure either the Spleeter pair
 * (`spleeterVocals` + `spleeterAccompaniment`) or a single `uvrModel`
 * (MDX-Net), never both.
 */
export interface SourceSeparationConfig {
  /** Directory containing the model files. */
  modelDir: string;
  /** Spleeter vocals model (e.g. `vocals.fp16.onnx`). */
  spleeterVocals?: string;
  /** Spleeter accompaniment model (e.g. `accompaniment.fp16.onnx`). */
  spleeterAccompaniment?: string;
  /** UVR (MDX-Net) model (e.g. `UVR-MDX-NET-Inst_HQ_3.onnx`). */
  uvrModel?: string;
  numThreads?: number;
  debug?: boolean;
  provider?: SpeechProvider;
}

/** One separated track. */
export interface SourceSeparationStem {
  /**
   * One ArrayBuffer per channel, each holding f32 PCM (`numSamples` values).
   * A mono input yields mono stems; a stereo input yields stereo stems.
   */
  channels: ArrayBuffer[];
  /** Samples per channel. */
  numSamples: number;
}

/** Result of a separation run. */
export interface SourceSeparationResult {
  /** Ordered stems: Spleeter 2-stems returns [vocals, accompaniment]. */
  stems: SourceSeparationStem[];
  /** Sample rate of the stems (44100 for Spleeter and UVR). */
  sampleRate: number;
  /** Number of input channels that were separated. */
  numChannels: number;
}

/** Music source separation hybrid object. */
export interface SourceSeparation extends HybridObject<SpeechPlatforms> {
  load(config: SourceSeparationConfig): Promise<void>;
  isLoaded(): boolean;
  /** Output sample rate of the loaded model (44100). */
  readonly outputSampleRate: number;
  /** Number of stems the loaded model produces (2 for Spleeter 2-stems). */
  readonly numStems: number;
  /**
   * Separate audio. `channels` holds one f32 ArrayBuffer per channel, all of
   * the same length; any input sample rate is resampled internally.
   */
  separate(channels: ArrayBuffer[], sampleRate: number): Promise<SourceSeparationResult>;
  unload(): Promise<void>;
}

// ------------------------------------------------------------------------------
// Audio tagging (environmental sound classification)
// ------------------------------------------------------------------------------

/**
 * Audio tagging configuration. Configure exactly one model family
 * (`zipformerModel` or `cedModel`); both are AudioSet taggers that map audio
 * to ~500 everyday sound classes ("Speech", "Music", "Dog bark", ...).
 */
export interface AudioTaggingConfig {
  /** Directory containing the model files. */
  modelDir: string;
  /** Zipformer tagger model file (e.g. `model.int8.onnx`). */
  zipformerModel?: string;
  /** CED tagger model file, an alternative to `zipformerModel`. */
  cedModel?: string;
  /** Class label CSV shipped with the model (`class_labels_indices.csv`). */
  labelsPath: string;
  /**
   * Default number of labels per call. `-1` means "all labels" (it is passed to
   * sherpa as INT32_MAX, which clamps to the class count). Values in `(0, 1)`
   * are rejected; sherpa itself requires `top_k >= 1` at load time.
   * Default: 5.
   */
  topK?: number;
  numThreads?: number;
  debug?: boolean;
  provider?: SpeechProvider;
}

/** One predicted sound class. */
export interface AudioTaggingEvent {
  /** Human readable AudioSet label, e.g. "Speech". */
  name: string;
  /** Label index from `class_labels_indices.csv`. */
  index: number;
  /** Probability in [0, 1]. Results are ordered by descending probability. */
  prob: number;
}

/** Environmental audio tagging hybrid object. */
export interface AudioTagging extends HybridObject<SpeechPlatforms> {
  load(config: AudioTaggingConfig): Promise<void>;
  isLoaded(): boolean;
  /**
   * Tag a complete buffer of 16 kHz mono f32 PCM.
   *
   * `topK` omitted falls back to the configured default (`AudioTaggingConfig.topK`,
   * 5 unless overridden); `topK: -1` returns every label (mapped to INT32_MAX
   * and clamped by sherpa to the class count); other values `<= 0` are rejected
   * with an error. The same rules apply to `tagFile`.
   */
  tag(samples: ArrayBuffer, topK?: number): Promise<AudioTaggingEvent[]>;
  /** Tag a WAV / raw PCM file. */
  tagFile(path: string, topK?: number, limits?: AudioReadLimits): Promise<AudioTaggingEvent[]>;
  unload(): Promise<void>;
}

// ------------------------------------------------------------------------------
// Keyword spotting (streaming wake word)
// ------------------------------------------------------------------------------

export interface KeywordSpotterConfig {
  /** Directory containing all KWS model files. */
  modelDir: string;
  /** Path to tokens.txt or equivalent vocabulary file. */
  tokensPath: string;
  /** Transducer encoder ONNX file. */
  encoder: string;
  /** Transducer decoder ONNX file. */
  decoder: string;
  /** Transducer joiner ONNX file. */
  joiner: string;
  /**
   * Keyword definitions file (one keyword per line, e.g.
   * `y ǎn y uán @演员/zh ī m íng @知名`).
   */
  keywordsFile?: string;
  /**
   * In-memory keyword definitions in the same format as `keywordsFile`.
   * When set, overrides `keywordsFile`.
   */
  keywordsBuf?: string;
  /** Bonus score applied to keywords during search. Default: 3.0. */
  keywordsScore?: number;
  /** Detection threshold. Larger values are more conservative. Default: 0.1. */
  keywordsThreshold?: number;
  /** Max active decoding paths. Default: 4. */
  maxActivePaths?: number;
  /** Trailing blank symbols required before trigger finalization. Default: 1. */
  numTrailingBlanks?: number;
  numThreads?: number;
  debug?: boolean;
  provider?: SpeechProvider;
}

export interface KeywordSpotterResult {
  /** Triggered keyword text. Empty when nothing has triggered yet. */
  keyword: string;
  /** Token sequence as a single string. */
  tokens: string;
  /** Per-token timestamps in milliseconds. */
  timestamps?: number[];
  /** Start time of the current segment in milliseconds. */
  startMs: number;
  /** Raw JSON metadata from the recognizer. */
  json?: string;
}

/**
 * Streaming keyword spotting / wake-word hybrid object.
 * Feed microphone chunks via `acceptWaveform`; `onKeyword` fires when a
 * keyword triggers.
 */
export interface KeywordSpotter extends HybridObject<SpeechPlatforms> {
  /** Optional callback invoked when a keyword is detected. */
  onKeyword?: (result: KeywordSpotterResult) => void;
  /** Optional callback invoked on KWS errors. */
  onError?: (error: string) => void;
  load(config: KeywordSpotterConfig): Promise<void>;
  isLoaded(): boolean;
  /** Feed streaming 16 kHz mono f32 PCM audio. */
  acceptWaveform(samples: ArrayBuffer): Promise<void>;
  /**
   * Replace the keyword list for the current stream via
   * `SherpaOnnxCreateKeywordStreamWithKeywords`. Audio already accepted is
   * discarded; call this before feeding a new utterance. Pass an empty string
   * to fall back to the config-level `keywordsFile` / `keywordsBuf`.
   */
  setKeywords(keywords: string): Promise<void>;
  /**
   * Reset the decoding stream. Call this after a trigger (or to start over)
   * so the next keyword can be detected independently.
   */
  reset(): Promise<void>;
  unload(): Promise<void>;
}

// ------------------------------------------------------------------------------
// Punctuation restoration
// ------------------------------------------------------------------------------

export interface PunctuationConfig {
  /** Directory containing the punctuation model files. */
  modelDir: string;
  /**
   * Offline CT-Transformer ONNX model (e.g.
   * `sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12/model.onnx`).
   * Enables `addPunct`. Supports Chinese + English.
   */
  ctTransformer?: string;
  /**
   * Online CNN-BiLSTM ONNX model (e.g.
   * `sherpa-onnx-online-punct-en-2024-08-06/model.int8.onnx`).
   * Enables `addPunctChunk`. English only.
   */
  cnnBilstm?: string;
  /** Online: BPE vocabulary used by the CNN-BiLSTM model (e.g. `bpe.vocab`). */
  bpeVocab?: string;
  numThreads?: number;
  debug?: boolean;
  provider?: SpeechProvider;
}

/**
 * Punctuation restoration hybrid object.
 *
 * Two independent models may be loaded on one instance:
 * - Offline CT-Transformer (`ctTransformer`) for whole-text punctuation via
 *   `addPunct`.
 * - Online CNN-BiLSTM (`cnnBilstm` + `bpeVocab`) for streaming text chunks via
 *   `addPunctChunk`.
 *
 * Each method throws when its backing model was not configured in `load`.
 */
export interface Punctuation extends HybridObject<SpeechPlatforms> {
  load(config: PunctuationConfig): Promise<void>;
  isLoaded(): boolean;
  /** Whether the offline (CT-Transformer) model is available. */
  isOfflineLoaded(): boolean;
  /** Whether the online (CNN-BiLSTM) model is available. */
  isOnlineLoaded(): boolean;
  /** Offline: add punctuation to a complete text without punctuation. */
  addPunct(text: string): Promise<string>;
  /**
   * Online: add punctuation to one streaming text chunk. The CNN-BiLSTM
   * model processes each fragment independently, so feed chunks in order and
   * concatenate the results.
   */
  addPunctChunk(text: string): Promise<string>;
  unload(): Promise<void>;
}

// ------------------------------------------------------------------------------
// Module entry point
// ------------------------------------------------------------------------------

export interface OnnxSpeech extends HybridObject<SpeechPlatforms> {
  /** Create a VAD instance. */
  createVad(): Vad;
  /** Create an offline ASR instance. */
  createOfflineAsr(): OfflineAsr;
  /** Create a streaming ASR instance. */
  createStreamingAsr(): StreamingAsr;
  /** Create a TTS instance. */
  createTts(): Tts;
  /** Create a speaker manager for voice cloning and identification. */
  createSpeakerManager(): SpeakerManager;
  /** Create an offline speaker diarization instance. */
  createSpeakerDiarization(): SpeakerDiarization;
  /** Create a streaming speaker diarization instance. */
  createStreamingDiarization(): StreamingDiarization;
  /** Create a forced aligner (word-level timestamps) instance. */
  createForcedAligner(): ForcedAligner;
  /** Create a spoken language identification instance. */
  createLanguageId(): LanguageId;
  /** Create a speech enhancement (denoising) instance. */
  createSpeechEnhancement(): SpeechEnhancement;
  /** Create a streaming keyword spotter / wake-word detector. */
  createKeywordSpotter(): KeywordSpotter;
  /** Create a punctuation restoration instance. */
  createPunctuation(): Punctuation;
  /** Create an environmental audio tagging instance. */
  createAudioTagging(): AudioTagging;
  /** Create a music source separation instance. */
  createSourceSeparation(): SourceSeparation;
  /** Get the module version. */
  readonly version: string;
  /**
   * Number of hardware threads (logical CPU cores) available on the device,
   * e.g. 8. Useful for picking `numThreads` for a model. Returns 0 if the
   * value is not computable on this platform.
   */
  getCpuCoreCount(): number;
  /** Returns the Qualcomm SoC model (e.g. "SM8550") on Android, or empty string on iOS / non-Qualcomm. */
  getQualcommSoc(): string;
}
