import type { AudioFormat, OnnxSpeech } from "./specs/OnnxSpeech.nitro.js";
export type { AudioFormat, Result, VadConfig, VadSegment, VadEvents, VadTrimOptions, VadTrimResult, Vad, AsrModelType, AsrModelConfig, AsrResult, StreamingAsrEvents, OfflineAsr, StreamingAsr, TtsModelType, TtsModelConfig, TtsResult, TtsReference, TtsGenerationOptions, TtsAudioChunk, Tts, SpeakerEmbeddingConfig, RegisteredSpeaker, SpeakerMatch, SpeakerManager, SpeakerDiarizationConfig, DiarizationSegment, DiarizationResult, SpeakerDiarization, StreamingDiarizationConfig, StreamingDiarizationSegment, StreamingDiarization, ForcedAlignerConfig, ForcedAlignmentInterval, ForcedAlignmentTier, ForcedAlignmentResult, ForcedAligner, LanguageIdConfig, LanguageIdResult, LanguageId, DenoiserType, SpeechEnhancementConfig, EnhancedAudio, SpeechEnhancement, KeywordSpotterConfig, KeywordSpotterResult, KeywordSpotter, PunctuationConfig, Punctuation, SourceSeparationConfig, SourceSeparationStem, SourceSeparationResult, SourceSeparation, AudioTaggingConfig, AudioTaggingEvent, AudioTagging, OnnxSpeech, } from "./specs/OnnxSpeech.nitro.js";
/**
 * Get the shared OnnxSpeech Nitro module instance.
 * Heavy AI models are loaded on demand and cached as singletons behind
 * the individual hybrid objects (Vad, Asr, Tts, SpeakerManager,
 * SpeakerDiarization, StreamingDiarization, ForcedAligner, LanguageId,
 * SpeechEnhancement, KeywordSpotter, Punctuation).
 */
export declare function getOnnxSpeech(): OnnxSpeech;
/** Default 16 kHz mono f32 PCM format used by every audio interface. */
export declare const DEFAULT_AUDIO_FORMAT: AudioFormat;
//# sourceMappingURL=index.d.ts.map