# @react-native-nitro-onnx/speech

Speech engines for React Native, built on
[react-native-nitro-modules](https://nitro.margelo.com) for the JSI bridge and
[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) 2.0.3 for inference. This
package owns the TypeScript specs, the C++ glue, the Kotlin/Swift wiring and the
iOS sherpa binary. The Android binaries live in two sibling packages,
`@react-native-nitro-onnx/speech-android` (CPU, plus NNAPI on arm64-v8a) and
`@react-native-nitro-onnx/speech-android-qnn` (CPU + QNN for the Hexagon NPU).
They are not alternatives: install both and the build picks the arm64-v8a
variant that matches the app's `QNN_ROOT` — see [Installation](#installation).
Examples for every engine are in [`docs/examples/`](docs/examples/).

- **ASR** (Automatic Speech Recognition) - offline and streaming, with **hotword biasing**
- **TTS** (Text-to-Speech)
- **VAD** (Voice Activity Detection) with sliding pre-buffer
- **Keyword spotting** - streaming wake-word detection
- **Voice cloning** via speaker embeddings and reference-audio TTS
- **Speaker identification** - search / verify / best-matches over enrolled speakers
- **Speaker diarization** - who spoke when (offline and streaming)
- **Spoken language identification** - detect the language of an utterance
- **Speech enhancement** - noise suppression (offline and streaming)
- **Audio tagging** - AudioSet sound-event classification
- **Source separation** - music stem separation (Spleeter / UVR)
- **Forced alignment** - word/phone timestamps for a transcript
- **Punctuation** - restore punctuation and casing

All audio I/O uses zero-copy `ArrayBuffer` with **16 kHz mono f32 PCM**.

Platforms: iOS 15.0+ (arm64 device, arm64/x86_64 simulator); Android minSdk 24
across armeabi-v7a, x86, x86_64 and arm64-v8a.

> **Note:** Every ASR / TTS model type is wired to the corresponding sherpa-onnx C API config segment. Coverage is complete at the binding layer; per-model quality still depends on the downloaded sherpa-onnx model files.

> The ONNX Runtime binaries these engines link against are published separately as
> `@react-native-nitro-onnx/runtime-ios`, `runtime-android` and `runtime-android-qnn`,
> and arrive automatically as dependencies of this package.

## Documentation

- [API reference](docs/API.md)
- [Examples](docs/examples/)
- [Model downloads & file requirements](#model-file-requirements)

## Table of Contents

- [Architecture](#architecture)
- [Supported Models](#supported-models)
  - [ASR](#asr)
  - [TTS](#tts)
  - [VAD](#vad)
- [Model Downloads](#model-downloads)
- [Model File Requirements](#model-file-requirements)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Examples](#examples)
- [Execution Providers](#execution-providers)
- [VAD Pre-buffer](#vad-pre-buffer)
- [Threading](#threading)
- [Testing](#testing)
- [License](#license)

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                         JS / TS                             │
│  getOnnxSpeech() → createVad() / createTts() /              │
│                    createOfflineAsr() / createStreamingAsr() │
│                    createSpeakerManager() /                  │
│                    createSpeakerDiarization() /              │
│                    createLanguageId() /                      │
│                    createSpeechEnhancement() /               │
│                    createKeywordSpotter() /                  │
│                    createPunctuation()                       │
└──────────────────────┬──────────────────────────────────────┘
│  react-native-nitro-modules (zero-copy ArrayBuffer)
┌──────────────────────┴──────────────────────────────────────┐
│                         C++                                 │
│  NitroOnnxSpeech → Vad / OfflineAsr / StreamingAsr / Tts /  │
│                    SpeakerManager / SpeakerDiarization /    │
│                    LanguageId / SpeechEnhancement /         │
│                    KeywordSpotter / Punctuation             │
│  ModelSingleton caches heavy recognizer / TTS instances     │
└──────────────────────┬──────────────────────────────────────┘
│  sherpa-onnx C API
┌──────────────────────┴──────────────────────────────────────┐
│                      ONNX Runtime                           │
└─────────────────────────────────────────────────────────────┘
```

Key design decisions:

- **Singleton preloading:** `OfflineAsrEngine`, `StreamingAsrEngine`, `TtsEngine`, `SpeakerEngine`, `SpeakerDiarizationEngine`, `LanguageIdEngine`, `SpeechEnhancementEngine`, `KeywordSpotterEngine` and `PunctuationEngine` use `ModelSingleton`. The cache key covers model dir, type, provider, thread count and other identity-relevant options, so loading the same configuration twice returns the same native instance while a changed option creates a new one.
- **Background inference:** Every heavy operation runs on a background task pool provided by `react-native-nitro-modules` (`Promise::async`) so the JS thread never blocks. VAD additionally uses a dedicated processor thread for streaming segmentation.
- **External model download:** The module does not bundle an internal downloader. Download model files in the background with a library such as [`@kesha-antonov/react-native-background-downloader`](https://github.com/kesha-antonov/react-native-background-downloader), then pass the local file paths to `load()` / `initialize()`.
- **Zero-copy transport:** audio crosses the JS/native boundary via a shared `ArrayBuffer` (no serialization); samples are expected to be 16 kHz mono little-endian f32 PCM. The native side performs one byte→float decode on the JS thread before offloading inference.
- **Storage:** Bundled assets (e.g. `silero_vad.onnx`) live in the platform resource dir. Registered speakers are written under the app document dir (`Application Support` on iOS, excluded from iCloud backup; `filesDir` on Android) at `<documentDir>/speakers/`.

### File input (`tagFile`, `recognizeFile`, `alignFile`, …)

The file readers accept **WAV** and treat anything else as **raw 16 kHz mono f32le
PCM**. The container is detected from the `RIFF`/`WAVE` magic bytes, not the file
name extension, so `.WAV` and extension-less WAV files are handled correctly.

WAV support is deliberately narrow: PCM16, PCM32 and IEEE float32, any channel
count (downmixed to mono), and any sample rate. **PCM24 is not supported**, nor
are A-law/µ-law or ADPCM. Resampling to 16 kHz uses a linear interpolation with
**no anti-alias low-pass filter**, so 44.1/48 kHz content above 8 kHz folds back
into the band — fine for speech models trained on ordinary recordings, but it
does colour the input of audio tagging and any other file-based inference. If you
need a clean path, resample to 16 kHz yourself before calling the file APIs.

### File read limits

Every file-based call (`recognizeFile`, `alignFile`, `identifyFile`,
`denoiseFile`, `processFile`, `tagFile`, `registerSpeakerFromFile`,
`setVoiceSampleFile`) takes an optional `AudioReadLimits`:

```ts
// defaults: 1 hour decoded, 256 MiB for raw PCM
await asr.recognizeFile(path);
// reject anything longer than two minutes before it is decoded
await asr.recognizeFile(path, { maxDurationSeconds: 120 });
// bound the raw PCM path by bytes instead, since it declares no duration
await enhancement.denoiseFile(path, { maxFileBytes: 32 * 1024 * 1024 });
```

`maxDurationSeconds` bounds the **decoded** audio. It has to exist because the
offline recognizers take the whole utterance in a single call, so the 16 kHz mono
result must be one contiguous buffer. WAV is bounded by it alone: the file is
decoded in blocks of 8192 frames and never fully resident, so its size on disk
does not matter. `maxFileBytes` exists for the raw PCM path, which carries no
header and therefore cannot declare a duration. Both fields default to the values
above; `0` disables the corresponding bound.

## Supported Models

### ASR

| Model family | Type slug | Architecture | Best for | Streaming | Notes |
|---|---|---|---|---|---|
| Whisper | `whisper` | encoder-decoder | Multi-language, accuracy | No | Needs `encoder.onnx`, `decoder.onnx`, `tokens.txt` |
| Transducer | `transducer` | RNN-T / RNNT | Streaming accuracy | Yes | Needs `encoder.onnx`, `decoder.onnx`, `joiner.onnx` |
| Paraformer | `paraformer` | non-autoregressive | Fast offline Chinese/English | No | Single `model.onnx` |
| Zipformer | `zipformer` | fast conformer variant | Streaming, low latency | Yes | Transducer triple |
| Conformer | `conformer` | attention-convolution | Streaming accuracy | Yes | Transducer triple |
| Wenet | `wenet` | U2++ / CTC | Chinese industrial | No | Single `model.onnx` |
| Telespeech | `telespeech` | telephony ASR | 8 kHz telco audio | No | Single `model.onnx` |
| Moonshine | `moonshine` | lightweight encoder-decoder | Edge devices | No | `preprocessor.onnx` + `encoder.onnx` + decoder pair (see below) |
| Dolphin | `dolphin` | CTC | English | No | Single `model.onnx` |
| NeMo | `nemo` | CTC | NVIDIA NeMo exported models | No | `model.onnx` + tokens |
| SenseVoice | `sense_voice` | multilingual | Alibaba SenseVoice | No | Single `model.onnx` |

### TTS

| Model family | Type slug | Vocoder | Quality | Speed | Notes |
|---|---|---|---|---|---|
| Kokoro | `kokoro` | internal | High, multi-speaker | Medium | Needs `model.onnx`, `voices.bin`, `tokens.txt`, `lexicon.txt` |
| VITS | `vits` | internal | High quality | Medium | Needs `model.onnx`, `tokens.txt`; `lexicon.txt` is accepted but optional (see below) |
| Matcha | `matcha` | external (e.g. Hifigan) | Fast, natural | Fast | Needs acoustic model + vocoder ONNX |
| Pocket | `pocket` | internal | Lightweight zero-shot | Very fast | Multi-file (lm / encoder / decoder, see below). Voice-cloned from a reference audio prompt |
| ZipVoice | `zipvoice` | internal | Dedicated encoder/decoder | Fast | Needs `zipvoiceEncoder`, `zipvoiceDecoder`, `vocoder` (separate `vocos_24khz.onnx`), tokens. Voice-cloned from a reference audio + transcript prompt |

### VAD

The module uses sherpa-onnx's Silero VAD implementation. The `silero_vad.onnx` model is bundled with the module, so you can initialize VAD without specifying `modelPath`. You may still pass a custom `modelPath` if you want to use your own ONNX VAD model.

## Model Downloads

Pretrained sherpa-onnx model families are published as GitHub release assets. Download the required files to the device (for example with [`@kesha-antonov/react-native-background-downloader`](https://github.com/kesha-antonov/react-native-background-downloader)) and pass the local paths to `load()` / `initialize()`.

- **TTS models:** https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models
- **ASR models:** https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models
- **Speaker embedding / diarization:** https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models (e.g. `3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx`)
- **Spoken language identification:** use a Whisper model from the ASR models tag (`sherpa-onnx-whisper-tiny`)
- **Speech enhancement:** https://github.com/k2-fsa/sherpa-onnx/releases/tag/speech-enhancement-models
- **Keyword spotting:** https://github.com/k2-fsa/sherpa-onnx/releases/tag/kws-models
- **Punctuation:** https://github.com/k2-fsa/sherpa-onnx/releases/tag/punctuation-models (`sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12`, `sherpa-onnx-online-punct-en-2024-08-06`)

> The Silero VAD model (`silero_vad.onnx`) is bundled with the module, so no separate download is required for VAD.

## Model File Requirements

Each model family expects a specific set of ONNX and metadata files. When you call `load()` / `initialize()`, you must point every relevant path at the downloaded files on the device. The exact files depend on the model family:

### Whisper (offline ASR)

```
whisper/
  encoder.onnx
  decoder.onnx
  tokens.txt
```

### Transducer / Zipformer / Conformer (streaming ASR)

```
transducer/
  encoder.onnx
  decoder.onnx
  joiner.onnx
  tokens.txt
```

### Paraformer / Telespeech / Dolphin / SenseVoice (offline ASR)

```
model/
  model.onnx
  tokens.txt
```

### Wenet (offline ASR)

```
wenet/
  model.onnx
  tokens.txt
```

### Moonshine (offline ASR)

```
moonshine/
  preprocessor.onnx       → model
  encoder.onnx            → encoder
  uncached_decoder.onnx   → decoder
  cached_decoder.onnx     → joiner
  tokens.txt
```

Alternatively, pass `merged_decoder.onnx` as `decoder` and leave `joiner` unset.

### NeMo (offline ASR)

```
nemo/
  model.onnx
  tokens.txt
```

### Kokoro (TTS)

```
kokoro/
  model.onnx
  voices.bin
  tokens.txt
  lexicon.txt
```

### VITS (TTS)

```
vits/
  model.onnx
  tokens.txt
  lexicon.txt   (optional: parsed by the CLI for compatibility, but the VITS model does not read it — see "Lexicon coverage" below)
```

### Matcha (TTS)

```
matcha/
  acoustic_model.onnx
  vocoder.onnx
  tokens.txt
  lexicon.txt
```

### Pocket (TTS)

```
pocket/
  lm_main.onnx
  lm_flow.onnx
  encoder.onnx
  decoder.onnx
  text_conditioner.onnx
  vocab.json
  token_scores.json
```

Map these to `lmMain`, `lmFlow`, `pocketEncoder`, `pocketDecoder`, `textConditioner`, `vocabJson`, `tokenScoresJson`.

### ZipVoice (TTS)

```
zipvoice/
  encoder.onnx      → zipvoiceEncoder
  decoder.onnx      → zipvoiceDecoder
  vocos_24khz.onnx  → vocoder (required; download separately from sherpa-onnx vocoder-models release)
  tokens.txt
  lexicon.txt       → lexicon (required: sherpa-onnx 2.0 no longer phonemizes with espeak-ng)
```

### Lexicon coverage after sherpa-onnx 2.0

sherpa-onnx 2.0 removed the bundled espeak-ng frontend, so the models that phonemize through a lexicon — Kokoro, Matcha and ZipVoice — can only pronounce words their `lexicon.txt` contains. **Check that the lexicon covers the language you intend to synthesize** — an incomplete lexicon does not fail loudly, it produces missing words or empty audio.

VITS is the exception: in sherpa-onnx 2.0.3 `vits-lexicon` is registered and existence-checked, but the VITS model never reads it (`OfflineTtsVitsModel` takes only `model`, and text-to-token mapping comes from `tokens.txt`). Passing `lexicon.txt` for a VITS model is therefore harmless but has no effect; only `model.onnx` and `tokens.txt` are actually consulted.

Two failure modes are silent, which is why this needs checking up front:

- **OOV word**: text is split into words, a word without a lexicon entry logs `OOV <word>. Ignore it!` and is skipped. If every word is missing, the result is an empty audio buffer.
- **unknown phone**: a lexicon line whose phones are not all listed in `tokens.txt` is dropped as a whole (only `Unknown token` is logged), so the word behaves as OOV.

Hard rules taken from `sherpa-onnx/csrc/lexicon.cc`:

- one entry per line: `word phone phone ...` (spaces or tabs), the word is lowercased before lookup;
- a word may appear only once — the first entry wins, later duplicates are ignored, so do not emit pronunciation variants;
- the blank token (`" "`) cannot be used as a phone in a lexicon;
- Chinese lexicons are keyed by single character, non-Chinese by whitespace-separated word.

#### Audit an existing lexicon

```bash
python3 scripts/build-lexicon.py --tokens /path/to/tokens.txt --check /path/to/lexicon.txt
```

It reports entries that sherpa would drop, which phones are missing from `tokens.txt`, and which `tokens.txt` phones the lexicon never uses (a sign that words for your target language are absent). Exit code is non-zero when anything is wrong, so it works in CI.

#### Fill the gaps (espeak-ng or CMUdict)

```bash
# IPA backends: espeak-ng (install it: brew install espeak-ng / apt install espeak-ng)
python3 scripts/build-lexicon.py \
  --tokens /path/to/tokens.txt \
  --words words.txt \
  --backend espeak --voice en-us \
  --out lexicon.txt

# ARPABET: CMUdict (download cmudict-0.7b first)
python3 scripts/build-lexicon.py \
  --tokens /path/to/tokens.txt \
  --words words.txt \
  --backend cmudict --cmudict cmudict-0.7b \
  --out lexicon.txt
```

- `--words words.txt` (one word per line) or `--text text.txt` (free text, split on whitespace).
- Pick the backend that matches your `tokens.txt`: piper-style models ship espeak IPA phones (use `--backend espeak`), while ARPABET models such as the classic LJSpeech VITS need `--backend cmudict`. Run `--check` on a lexicon produced by the model's own release to see which symbol set it uses.
- CMUdict: `curl -O https://raw.githubusercontent.com/cmusphinx/cmudict/master/cmudict.dict` (same format as `cmudict-0.7b`, rename or pass it via `--cmudict`).
- `--base-lexicon existing.txt` merges into an existing lexicon: words already present are kept, and their lines are validated before being carried over.
- espeak-ng output is segmented into phones by longest match against `tokens.txt`, so multi-character phones such as `tʃ` work. Stress marks are stripped by default (`--keep-stress` keeps them, only if your tokens contain them).
- `--report skipped.txt` records every skipped word with the reason, `--strict` turns any skip into a non-zero exit, `--dry-run` only counts.
- Nothing is written unless every generated phone exists in `tokens.txt`, so the result always loads.

If you would rather not maintain a lexicon at all, `Tts.synthesizePhonemes()` accepts pre-phonemized codepoints directly (see [TTS](#tts)); that bypasses the lexicon entirely but needs your own G2P and is unsupported by the Pocket model.

### Silero VAD

`silero_vad.onnx` is bundled with the module and used by default. A custom model can be provided via `VadConfig.modelPath`.

### Speaker embedding (voice cloning / identification)

```
speaker/
  3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx
```

This is a **speaker embedding (speaker verification) model**, not a TTS or ASR model. `SpeakerManager` / `SpeakerEngine` uses it to turn a short voice clip into a fixed-length embedding vector for identity operations (`registerSpeaker`, `registerSpeakerFromFile`, `computeEmbedding`, `search`, `verify`, `getBestMatches`).

A good default is **`3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx`** from the [3D-Speaker](https://github.com/modelscope/3D-Speaker) **ERes2Net** family (shipped in the sherpa-onnx [speaker-recongition-models](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models) release). It is a 16 kHz speaker-verification model that produces robust embeddings even from a few seconds of audio. Any other sherpa-onnx speaker embedding model works too (e.g. `3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx` — CAM++, or the WeSpeaker / NeMo Titanet variants); just pass its path as `model`.

> **When is this model required?**
>
> | Use case | Needs speech_eres2net / embedding model? |
> |---|---|
> | Pocket / ZipVoice zero-shot via `tts.synthesize(text, speed, reference)` | **No** — the TTS model consumes the raw reference audio itself |
> | `tts.synthesizeWithSpeaker(text, registeredId)` with a registered speaker | **Yes** — `registerSpeakerFromFile` computes an embedding and stores the reference audio in one record |
> | Speaker ID: `search` / `verify` / `getBestMatches` / `computeEmbedding` | **Yes** |
>
> In short: pure Pocket/ZipVoice prompt cloning does not need it; anything that goes through `SpeakerManager` does.

Pass it via `SpeakerEmbeddingConfig.model`:

```typescript
const speaker = speech.createSpeakerManager();
await speaker.load({
  modelDir: `${RNFS.DocumentDirectoryPath}/speaker`,
  model: "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx",
  numThreads: 4,
});
```

### Speaker embedding dimension and stored vectors

`dim()` reports the embedding dimension of the loaded model (`0` when nothing is loaded), and `getEmbedding(id)` returns the embedding stored for a registered speaker as an `ArrayBuffer` of mono **f32** floats — the same layout `computeEmbedding` returns:

```typescript
const dimension = speaker.dim();
const embedding = await speaker.getEmbedding("alice"); // throws when "alice" is not registered
```

The native copy is released right after the call, so the returned `ArrayBuffer` is owned by JS and there is nothing to free manually.

### Speaker diarization (model files)

```
diarization/
  segmentation.onnx    # pyannote-style segmentation model
  embedding.onnx       # speaker embedding extractor (e.g. speech_eres2net / campplus)
```

### Streaming diarization (model files)

```
streaming-diarization/
  campplus.onnx        # speaker embedding extractor (any SpeakerManager-compatible model)
  silero_vad.onnx      # optional; the bundled VAD is used when omitted
```

`sherpa-onnx` only ships offline diarization, so `createStreamingDiarization()` builds
the streaming variant from the pieces that are available: VAD cuts the turns as audio
arrives, every finished turn is embedded and assigned to an existing speaker (cosine
similarity against running centroids, `threshold`, default 0.7) or starts a new one.
Turns are therefore VAD cuts rather than pyannote segmentation cuts, and ids are
assigned greedily in order of appearance — use the offline `createSpeakerDiarization()`
when the whole recording is available and accuracy matters more than latency.

### Forced alignment (MFA model files)

```
english-mfa-v3.1.0/
  meta.json       # feature chain + silence/OOV parameters
  final.alimdl    # kaldi alignment model (TransitionModel + AmDiagGmm)
  tree            # context dependency tree
  lda.mat         # only for splice+LDA chains
  lexicon.txt     # pronunciation dictionary (one pronunciation per line)
```

Alignment models come from the `fa-models` release of sherpa-onnx (MFA-trained GMM
models, e.g. `english-mfa-v2.2.1`, `zh-aishell3-pinyin`). The lexicon decides
phonemization exactly like VITS after sherpa-onnx 2.0, so it has to match the model.

The diarization `embedding.onnx` is the same class of model as the `SpeakerManager` embedding model above (e.g. `3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx`). The two stages use it differently: diarization extracts embeddings for every speech segment to cluster them into speakers, while `SpeakerManager` extracts embeddings for enrollment / search. You can share one ONNX file between both if you want.

### Spoken language identification (model files)

```
slid/
  tiny-encoder.int8.onnx
  tiny-decoder.int8.onnx
```

### Speech enhancement (model files)

```
denoiser/
  gtcrn_simple.onnx    # or a DPDFNet model
```

### Keyword spotting (model files)

```
kws/
  encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx
  decoder-epoch-12-avg-2-chunk-16-left-64.onnx
  joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx
  tokens.txt
  keywords.txt
```

## Installation

```bash
# the engines plus the Android arm64 binaries (iOS runtime comes in through speech)
yarn add @react-native-nitro-onnx/speech

# optional: arm64-v8a switches to the QNN (Hexagon NPU) build
yarn add @react-native-nitro-onnx/speech-android-qnn
```

`speech` declares exact-version dependencies so one install covers both platforms:

| Dependency | Why |
| --- | --- |
| `@react-native-nitro-onnx/speech-android` | sherpa `.so` for Android, all four ABIs (brings `runtime-android`) |
| `@react-native-nitro-onnx/runtime-ios` | ONNX Runtime for iOS (`RNNitroOnnxRuntimeIos` pod) |

The QNN packages are additive, not a replacement. `speech-android-qnn` and
`runtime-android-qnn` only carry arm64-v8a files, and arm64-v8a uses them whenever
the app is built with `QNN_ROOT`. Without `QNN_ROOT` — or with
`-PnitroOnnxForcePlainArm64=true` — arm64-v8a keeps the plain CPU + NNAPI binaries,
so one install set serves both kinds of device; the inactive copy simply stays out
of the APK, which is what keeps Gradle from reporting "2 files found with path
lib/arm64-v8a/libsherpa-onnx-c-api.so".

NNAPI and QNN cannot share one `libonnxruntime.so` (see [NNAPI Support](#nnapi-support)),
so a build picks one for arm64-v8a: QNN when `QNN_ROOT` is set, NNAPI otherwise.

Every package pins its dependencies to the exact same version — binaries and code must
match, so there is no caret range to drift out of sync.

### CocoaPods

```ruby
pod 'RNNitroOnnxSpeechIos', :path => '../node_modules/@react-native-nitro-onnx/speech'
pod 'RNNitroOnnxRuntimeIos', :path => '../node_modules/@react-native-nitro-onnx/runtime-ios'
```

### Build requirements


- React Native >= 0.78
- react-native-nitro-modules >= 0.35.8
- Xcode 15 / Android NDK 26

Prebuilt binaries ship inside the packages that publish them, so nothing is
downloaded at install, configure, or build time:

| Package | Payload |
| --- | --- |
| `@react-native-nitro-onnx/runtime-ios` | `onnxruntime.xcframework`, sherpa-onnx v2.0.3 split archive in `speech` |
| `@react-native-nitro-onnx/runtime-android` | `libonnxruntime.so`, 4 ABIs (arm64-v8a has NNAPI + XNNPACK) |
| `@react-native-nitro-onnx/runtime-android-qnn` | `libonnxruntime.so`, arm64-v8a with QNN + XNNPACK, no NNAPI |
| `@react-native-nitro-onnx/speech-android` | `libsherpa-onnx-{c,cxx}-api.so`, 4 ABIs |
| `@react-native-nitro-onnx/speech-android-qnn` | the same sherpa `.so` files, arm64-v8a, QNN build |

To rebuild them from source, run `scripts/build-android-libs.sh`. It clones sherpa-onnx
v2.0.3 and onnxruntime 1.28.2 into `build/` (gitignored), builds all four ABIs and
installs the results straight into `packages/speech-android` and
`packages/speech-android-qnn`. Set `ABIS` to build a subset, and set `QNN_ROOT` for the
QNN variant (arm64-v8a only).

### QNN (Qualcomm NPU) on Android

QNN is opt-in and arm64-v8a only, and it comes entirely from two sibling packages:
`@react-native-nitro-onnx/speech-android-qnn` (the QNN build of the sherpa binaries) and
`@react-native-nitro-onnx/runtime-android-qnn` (the QNN ONNX Runtime plus the QAIRT
runtime libraries). They are additive: install both next to the plain packages and
arm64-v8a switches to QNN whenever the app is built with `QNN_ROOT`, while builds without
it keep the plain CPU + NNAPI binaries. Which package contributes which `.so`, the
`QNN_ROOT` / `QNN_HTP_VERSIONS` knobs and the QNN API version floor are documented in
[`@react-native-nitro-onnx/speech-android-qnn`](../speech-android-qnn/README.md).

QNN HTP models must be quantized with static shapes; the regular float `.onnx` files
cannot run on the HTP backend.

#### QNN routes: native context binary vs ORT QNN EP

`provider: "qnn"` has two distinct routes, and their scope differs:

- **Native `.bin` / `.so` context binary** — routed to sherpa's own QNN backend.
  These are Qualcomm-compiled with static shapes and are the supported HTP path,
  for both online and offline ASR where a dedicated QNN recognizer exists.
- **Plain `.onnx` via the ORT QNN Execution Provider** — wired only on the
  **online (streaming) transducer/CTC session** path. **Offline ASR does not
  route a `.onnx` to the QNN EP:** an offline `.onnx` loaded with `provider:
  "qnn"` is rejected at recognizer creation and retried on CPU. For offline QNN,
  ship a native static-shape `.bin` / `.so` context binary.

The EP exists and appends, but it is **not** guaranteed to run a real speech
model:

- Streaming transducer/CTC graphs are full of shape-related operators
  (`Shape`, `Gather`, `Slice`, `Reshape`, `Where`, `Concat`, `Unsqueeze`) and
  quantized ops (`MatMulInteger`, `ConvInteger`, `DynamicQuantizeLinear`,
  `DynamicQuantizeLSTM`) that the HTP backend rejects; the rejected nodes fall
  back to ORT CPU.
- A sub-graph that reaches the HTP can still fail at graph prepare/execute
  (`1007`/`1011`, FastRPC transport failure, backend SSR), and in some cases the
  failure corrupts the QNN backend's heap and kills the process (SIGABRT /
  SIGSEGV). These are native fatal errors: the C++ exception guards added in
  `cpp/` only convert ORT/sherpa C++ exceptions into JS errors, they **cannot**
  recover a segfault or heap corruption.

**Before relying on the QNN EP for any `.onnx` model, run it on the actual
target device** — same model, same audio, real audio input (not a dummy buffer),
warm up once, and confirm: the session creates, the decoder produces the expected
transcript/score, and the app does not crash under repeated load/infer/unload. If
the EP partitions nothing or crashes, keep `provider: "cpu"`, or ship a native
static-shape `.bin`/`.so` context binary instead.

#### NPU acceleration can be slower than CPU — measure first

Do not assume QNN, NNAPI or CoreML is faster than the CPU provider. In a streaming
transducer the joiner runs once per frame — a 480 ms chunk with 10 ms frames is
~1800 calls for 18 s of audio — and every call pays a fixed cross-device cost
(FastRPC / dispatch, typically 4–7 ms per invocation on HTP). That fixed cost
easily exceeds the compute it saves, so a whole-model `provider: "qnn"` setup can
end up slower than plain CPU.

A large encoder is not automatically a win either: at batch=1 there is no
batching to amortise launch overhead, so the DSP stays underutilised. On a
325 MB encoder measured for this module, HTP took ~50 ms per call against ~30 ms
on CPU.

The same holds for NNAPI: on an SM6435 / Android 16 device the streaming int8
zipformer took **12.4 s on `cpu`** and **51.7 s on `nnapi`** for one end-to-end
pass — 4× slower. CoreML on iOS has the same failure mode (partitioned graph,
CoreML cross-boundary events and per-call copies), so treat it as unverified until measured.

Before shipping an NPU backend, take a CPU baseline:

1. Pass `provider: "cpu"` explicitly (it is also the default, but be explicit so
   the result is unambiguous).
2. Same audio, same models, same decoding options; record wall-clock time **and**
   the transcript — quantized QNN context binaries are often faster but less
   accurate, and both effects ship together.
3. Break the time down per component (encoder / decoder / joiner call count and
   per-call latency). If `joiner calls × 4–7 ms` dominates the total, whole-model
   offload is the wrong choice; consider encoder-only offload, and only if the
   encoder's NPU per-call latency really beats CPU.
4. Warm up before timing: the first `provider: "qnn"` creation loads
   `libQnnHtpPrepare.so` and prepares the HTP graphs, which adds noticeable
   start-up time that must not be averaged into steady-state latency.
5. Keep the verdict in the app — make the provider an explicit constant with the
   measured numbers and the date in a comment, so nobody re-runs the same
   experiment later.

### Git LFS

Binary artifacts (Android `*.so`, the iOS xcframework Mach-O) are tracked with
**Git LFS**; install [`git-lfs`](https://git-lfs.com) before cloning so the
pointers are smudged to real files. Text headers, plists and module maps stay in
ordinary git. The host static libraries under `lib/` are local-only and are not
committed.

The `postinstall` script only runs `generate-version.js`, which keeps
`cpp/Version.hpp` in sync with `package.json`.

iOS:

```bash
cd ios && pod install
```

Android:

```bash
cd android
./gradlew assembleDebug
```

## Quick start

```typescript
import { getOnnxSpeech } from "@react-native-nitro-onnx/speech";

const speech = getOnnxSpeech();
const asr = speech.createOfflineAsr();
await asr.load({ type: "whisper", modelDir, language: "en" });
const { text } = await asr.recognize(pcm);
```

Audio crosses the bridge as zero-copy `ArrayBuffer`, 16 kHz mono f32 PCM.

## Examples

Every engine has a runnable example; each page states the model files it needs and links back here for installation.

| Feature | Example |
| --- | --- |
| Load a model and transcribe audio with createOfflineAsr | [`docs/examples/asr.md`](docs/examples/asr.md) |
| Kokoro / VITS / Matcha / Pocket / ZipVoice synthesis, incremental playback and WAV export | [`docs/examples/tts.md`](docs/examples/tts.md) |
| Streaming voice activity detection with a sliding pre-buffer | [`docs/examples/vad.md`](docs/examples/vad.md) |
| One-shot silence removal that keeps the original timeline mapping | [`docs/examples/vad-silence-trimming.md`](docs/examples/vad-silence-trimming.md) |
| Bias the decoder toward product names, contacts and other domain terms | [`docs/examples/hotwords.md`](docs/examples/hotwords.md) |
| Streaming wake-word detection with sherpa-onnx's keyword spotter | [`docs/examples/keyword-spotting.md`](docs/examples/keyword-spotting.md) |
| Restore punctuation and case, and apply FST-based inverse text normalization | [`docs/examples/punctuation.md`](docs/examples/punctuation.md) |
| Word-level timestamps for a known transcript (MFA TextGrid) | [`docs/examples/forced-alignment.md`](docs/examples/forced-alignment.md) |
| Enroll speakers and clone voices with Pocket / ZipVoice prompt audio | [`docs/examples/voice-cloning.md`](docs/examples/voice-cloning.md) |
| 1:N search and 1:1 verification over enrolled speaker embeddings | [`docs/examples/speaker-identification.md`](docs/examples/speaker-identification.md) |
| Who spoke when: offline clustering, streaming turns and progress reporting | [`docs/examples/speaker-diarization.md`](docs/examples/speaker-diarization.md) |
| Incremental diarization over microphone chunks | [`docs/examples/speaker-diarization-streaming.md`](docs/examples/speaker-diarization-streaming.md) |
| Detect the language of an utterance with a Whisper-based SLID model | [`docs/examples/language-identification.md`](docs/examples/language-identification.md) |
| Noise suppression (GTCRN / DPDFNet) and VoxLock target-speaker extraction | [`docs/examples/speech-enhancement.md`](docs/examples/speech-enhancement.md) |
| Split music into stems with Spleeter or a UVR / MDX-Net model | [`docs/examples/source-separation.md`](docs/examples/source-separation.md) |
| AudioSet sound-event classification to gate ASR or route files | [`docs/examples/audio-tagging.md`](docs/examples/audio-tagging.md) |

### VAD example

See [`docs/examples/vad.md`](docs/examples/vad.md).

### Silence trimming example

See [`docs/examples/vad-silence-trimming.md`](docs/examples/vad-silence-trimming.md).

### Streaming diarization example

See [`docs/examples/speaker-diarization-streaming.md`](docs/examples/speaker-diarization-streaming.md).

### Forced alignment example

See [`docs/examples/forced-alignment.md`](docs/examples/forced-alignment.md).

### TTS example

See [`docs/examples/tts.md`](docs/examples/tts.md).

## Hotwords

See [`docs/examples/hotwords.md`](docs/examples/hotwords.md).

## Keyword Spotting

See [`docs/examples/keyword-spotting.md`](docs/examples/keyword-spotting.md).

## Punctuation and ITN

See [`docs/examples/punctuation.md`](docs/examples/punctuation.md).

## Execution Providers

The default provider is **`cpu` on every platform**. Accelerators are opt-in, because they are either unavailable on the device or slower than CPU for this workload — measure before enabling one:

- **`cpu`** (default) — ONNX Runtime CPU EP. Works on every device and every model.
- **`nnapi`** — Android, arm64-v8a. Compiled into the default prebuilts, so nothing to enable at build time; see [NNAPI Support](#nnapi-support). Falls back to CPU for unsupported operators, and to CPU outright when the device has no NNAPI driver. Deprecated from Android 15 on. On the reference device only the NNAPI CPU reference device enumerates; GPU/NPU accelerator execution is `not-verified` in this release.
- **`qnn`** — Android, arm64-v8a only, and only usable when the app was built with `QNN_ROOT`. Qualcomm HTP; unsupported operators fall back to CPU. Never selected automatically.
- **`coreml`** — iOS; the CoreML EP. CoreML may place a subgraph on CPU, GPU, or the Neural Engine, but this release has no device-level partition report, so ANE execution is not verified; unsupported operators fall back to CPU.

> ⚠️ **Every accelerator here can be a pessimisation, not just NNAPI.** `qnn`, `nnapi` and `coreml` all partition the graph, and the cost of crossing a partition boundary (tensor copy + quant/dequant + per-step driver dispatch) can exceed what the accelerator saves — especially for a streaming transducer, where the joiner runs once per frame and the encoder re-runs on every chunk. A device that "supports" the EP says nothing about whether it wins for this model. Treat every EP as guilty until a benchmark on the actual device says otherwise; see [NPU acceleration can be slower than CPU](#npu-acceleration-can-be-slower-than-cpu--measure-first) for the measured numbers and the method.

| SoC | Starting point |
| --- | --- |
| Apple A-series / M-series (iOS) | `cpu`; try `coreml` and benchmark against it |
| Qualcomm Snapdragon 8-series | `cpu`; `qnn` verified only on SM8750 / v79 in this release — benchmark any other SoC before relying on it |
| MediaTek Dimensity and other vendors with an NNAPI driver | `cpu`; try `nnapi` (ships in the arm64-v8a prebuilts) and benchmark against it |
| Anything else, or a model the EP rejects | `cpu` |

> ⚠️ **Accelerators are the risky half of `load()`.** When ONNX Runtime cannot initialise the execution provider (an NPU that rejects the whole graph, a vendor driver that is present but unusable), `load()` retries the model **once on `cpu`** and logs the downgrade, so the engine still comes up. What is *not* covered is the first *inference* call failing after a successful load — NPU partitioning happens lazily for some models. If you see that, explicitly set `provider: "cpu"`.

To use an accelerator, opt in explicitly:

```typescript
await asr.load({
  type: "whisper",
  // ... other config
  provider: "nnapi", // or "coreml" (iOS)
});
```

`provider: "qnn"` on this offline recognizer expects a native `.bin` / `.so`
context binary; a plain offline `.onnx` is rejected and retried on CPU. The `.onnx`
→ QNN EP append is available only on the streaming transducer/CTC path.

This applies to every `load()` / `initialize()` that accepts a `provider` field: `AsrModelConfig`, `TtsModelConfig`, `KeywordSpotterConfig`, `SpeakerDiarizationConfig`, `LanguageIdConfig` and `SpeechEnhancementConfig`.

### Qualcomm SoC Detection

Use `getQualcommSoc()` to detect Qualcomm chipsets. Returns the SoC model string (e.g. `"SM8550"`, `"SM8650"`) on Qualcomm Android devices, or an empty string on iOS and non-Qualcomm chips.

On Android, it first reads the `ro.soc.model` system property, then falls back to parsing `/proc/cpuinfo`.

```typescript
const speech = getOnnxSpeech();
const soc = speech.getQualcommSoc();

if (soc) {
  console.log(`Qualcomm SoC: ${soc}`);
  // "qnn" only works when the app was built with QNN_ROOT. On this offline
  // recognizer it needs a native .bin/.so context binary; a plain .onnx falls
  // back to CPU. The .onnx → QNN EP append applies to a streaming recognizer,
  // not to this offline one.
  await asr.load({ type: "whisper", /* ... */ provider: "cpu" });
} else {
  // Non-Qualcomm (or iOS): stay on the default CPU provider.
  await asr.load({ type: "whisper", /* ... */ provider: "cpu" });
}
```

> **Note:** `getQualcommSoc()` returns `""` on iOS.

### NNAPI Support

NNAPI is compiled into the **arm64-v8a** prebuilts by default — there is no build flag to turn it on or a separate module variant to install. It is useful when the device has no QNN SDK path — most notably MediaTek Dimensity, where NeuroPilot exposes only the NNAPI driver to apps, and there is no publicly distributable ONNX Runtime EP.

What that means in practice:

- `arm64-v8a` ships `libonnxruntime.so` built with `--use_nnapi` at **API 27**, plus a matching `libsherpa-onnx-c-api.so` compiled with `__ANDROID_API__ >= 27`. 32-bit ABIs stay at API 21 with the CPU EP only.
- `provider: "nnapi"` reaches the vendor NNAPI driver instead of logging `Android NNAPI requires API level >= 27. Current API level ... Fallback to cpu!`.

> ⚠️ **QNN and NNAPI cannot live in the same `libonnxruntime.so`.** The two static providers both define the shared attribute helpers: the QNN provider `#include`s `onnxruntime/core/providers/shared/utils/utils.cc` into its own `qnn/ort_api.cc.o`, while the NNAPI provider compiles `utils.cc` as a separate object. Enabling both at once links cleanly right up to 74 %, then fails with
>
> ```
> ld.lld: error: duplicate symbol: onnxruntime::NodeAttrHelper::NodeAttrHelper(onnxruntime::Node const&)
> >>> defined at ort_api.cc.o in archive libonnxruntime_providers_qnn.a
> >>> defined at utils.cc.o in archive libonnxruntime_providers_nnapi.a
> ```
>
> This is why one `libonnxruntime.so` cannot enable both: the plain arm64-v8a build is **CPU + NNAPI** and the QNN build is **CPU + QNN**. Neither is a separate flavour of the app — each build picks one for arm64-v8a (`QNN_ROOT` set → QNN, otherwise → NNAPI), so the same dependency set serves both kinds of device. Making both work at once would require either patching ORT's `qnn/ort_api.cc` to stop inlining `utils.cc`, or building the QNN EP as a `shared_lib` provider so the symbols stop colliding at link time — neither is done here.

> ⚠️ **Loader floor: API 24.** ONNX Runtime reaches NNAPI through `dlopen("libneuralnetworks.so")`, so there is **no** hard `DT_NEEDED` dependency and the library is not rejected just because NNAPI is missing. But the API-27 toolchain pulls in libc symbols introduced at API 24 (measured: `__write_chk` in `libonnxruntime.so`, `__register_atfork` / `__cxa_thread_atexit_impl` in `libsherpa-onnx-c-api.so`). On an API 21–23 device the loader therefore fails on the whole library, and **every** provider — including `cpu` — breaks. This is why the Gradle build refuses `minSdk` below 24; React Native 0.76+ already requires 24, so it costs nothing in practice.

> ℹ️ **Runtime fallback.** `provider: "nnapi"` is downgraded to `"cpu"` before the model loads when the linked ONNX Runtime has no NNAPI EP (the QNN variant and the 32-bit prebuilts are built without it) or when `dlopen("libneuralnetworks.so")` fails — device below API 27, a vendor without an NNAPI driver, or a future Android release that drops the library. `provider: "qnn"` likewise downgrades (`qnn` → `nnapi` → `cpu`, or straight to `cpu` when the build has no NNAPI) when `libcdsprpc.so` is missing, which rules out every non-Qualcomm SoC. When the library exists but session creation still fails, `load()` retries once on `cpu`. Each downgrade prints one stderr line instead of failing.

> ⚠️ **NNAPI is deprecated from Android 15 and often slower than CPU.** The NDK API is deprecated, but the Neural Networks HAL is still supported and `libneuralnetworks.so` remains on the device, so the path keeps working. Get your own number before shipping it: measured on an SM6435 / Android 16 device with the streaming zipformer int8 model, one full pass took **12.4 s on `cpu` and 51.7 s on `nnapi`**. That total includes NNAPI compiling the partitioned subgraphs when the session is created (the driver only caches compilation from API 29 up, and caching is not guaranteed to be on), so it is not purely per-frame time — but it is exactly the latency a user feels on first load. Benchmark cold load and steady state separately, and fall back to `cpu` when either loses.

Rebuilding the Android libraries from sources:

```bash
cd /path/to/react-native-nitro-onnx
# all CPU/NNAPI prebuilts (arm64-v8a gets NNAPI)
SKIP_QNN=1 ./scripts/build-android-libs.sh

# CPU + QNN for arm64-v8a (NNAPI cannot be added to this one, see above)
SKIP_PLAIN=1 QNN_ROOT=/path/to/qairt ./scripts/build-android-libs.sh
```

The artifacts land in `packages/speech-android/android/src/main/jniLibs/<abi>/` and `packages/speech-android-qnn/android/src/main/jniLibs/arm64-v8a/` (`libsherpa-onnx-c-api.so`, `libsherpa-onnx-cxx-api.so`, `libonnxruntime.so`).

### Building with QNN Support

QNN is **opt-in**. Without `QNN_ROOT`, Android builds do not define
`SHERPA_ONNX_ENABLE_QNN`, the default provider is `cpu`, and no QNN runtime libraries are
linked.

With `QNN_ROOT` set, the build defines `SHERPA_ONNX_ENABLE_QNN` and compiles sherpa-onnx's
own QNN backend (`csrc/qnn/*` — its direct QNN model classes rather than an ONNX Runtime
EP); the default provider stays `cpu`, so `provider: "qnn"` still has to be passed
explicitly. Where the QAIRT SDK comes from, the API version it must satisfy, and how the
runtime libraries are copied out of it at build time are covered in
[`@react-native-nitro-onnx/runtime-android-qnn`](../runtime-android-qnn/README.md).

QNN is configured per model via `AsrModelConfig`:

| Field | Default | Meaning |
| --- | --- | --- |
| `qnnBackendLib` | soname `libQnnHtp.so` | QNN HTP backend to load |
| `qnnSystemLib` | soname `libQnnSystem.so` | `libQnnSystem.so`; required when context binaries are used |

There is no separate field for context binaries: set `encoder`, `decoder` and
`joiner` to `*.bin` files and they are passed to sherpa in that order, see
[QNN context binaries](#qnn-context-binaries).

Empty values cover the common case: the libraries copied from `QNN_ROOT` are
resolvable by soname from the app's native library dir. The native QNN route
needs pre-compiled artifacts (`*.so` encoder/decoder/joiner or a `.bin` context
binary); an offline plain float `.onnx` passed with `provider: "qnn"` is rejected
and retried on CPU. The `.onnx` → QNN Execution Provider append is a separate,
online-only path — see [`.onnx` via the QNN EP](#qnn-routes-native-context-binary-vs-ort-qnn-ep).

### QNN SDK version compatibility

The QNN prebuilts are compiled against **QNN API 2.30.0** (QAIRT 2.40.0), and an older SDK
is a crash risk rather than a clean error on the sherpa path. Floors, the
`QNN_MIN_API_MINOR` override and the single-SDK rule are in
[`@react-native-nitro-onnx/speech-android-qnn`](../speech-android-qnn/README.md).

### QNN context binaries

A streaming transducer may instead ship as three pre-compiled HTP graphs. sherpa
requires **exactly three** context binaries and maps them **positionally** to
encoder, decoder and joiner. There is no separate field for them — point the three
model fields at the `.bin` files:

```ts
await asr.load({
  type: "zipformer",
  modelDir: "/sdcard/Download/zipformer-qnn",
  tokensPath: "tokens.txt",
  encoder: "encoder.bin",
  decoder: "decoder.bin",
  joiner: "joiner.bin",
  provider: "qnn",
});
```

- The module joins `encoder`, `decoder`, `joiner` (in that order) into sherpa's
  comma-separated context binary list, but only when **all three** end in `.bin`.
  A partial set is rejected by sherpa, which is why the rule is all-or-nothing:
  mixed `.bin` / `.so` leaves the list empty and the `.bin` entry then has no
  usable model lib.
- Relative paths are resolved against `modelDir`; absolute paths are used as is.
  Bare sonames such as `libQnnHtp.so` are deliberately **not** joined — they are
  looked up by the dynamic loader.
- Once the three binaries exist they are loaded directly, and `encoder` /
  `decoder` / `joiner` are no longer opened as model libs.
- `qnnSystemLib` is mandatory in this mode; it defaults to the bundled
  `libQnnSystem.so`.
- If a listed binary is missing, sherpa falls back to treating that slot as a
  model lib (`*.so`) and regenerates the binary on first run.
- The context binary is generated for one HTP architecture and QNN SDK version;
  it has to match the runtime the app ships (`QNN_HTP_VERSIONS` + the QAIRT
  version used to generate it).

> **Note:** QNN support is Android-only. On iOS, `coreml` is available but opt-in; the default is `cpu` there too.

## VAD Pre-buffer

A common problem with streaming VAD is that `onSpeechStart` is delivered asynchronously, so the first few frames of speech are already inside the native VAD before JS is notified. When JS later receives the segment at `onSpeechEnd`, the leading audio is clipped.

This module solves that with a **sliding pre-buffer queue**:

1. Every incoming chunk is appended to a fixed-size ring buffer (`preBufferMs`).
2. When sherpa-onnx detects speech, the pre-buffer is captured as the start of the active segment.
3. `onSpeechStart` is emitted immediately with the buffered leading audio.
4. Subsequent chunks are accumulated into the same segment.
5. When speech ends, the full accumulated segment is emitted via `onSpeechEnd` and made available through `pullSegments()`.

The result is that no speech frames are lost between detection and JS delivery.

## Voice Cloning

See [`docs/examples/voice-cloning.md`](docs/examples/voice-cloning.md).

## Speaker Identification

See [`docs/examples/speaker-identification.md`](docs/examples/speaker-identification.md).

## Speaker Diarization

See [`docs/examples/speaker-diarization.md`](docs/examples/speaker-diarization.md).

## Spoken Language Identification

See [`docs/examples/language-identification.md`](docs/examples/language-identification.md).

## Speech Enhancement

See [`docs/examples/speech-enhancement.md`](docs/examples/speech-enhancement.md).

## Source Separation (music stems)

See [`docs/examples/source-separation.md`](docs/examples/source-separation.md).

## Audio Tagging (environmental sound classification)

See [`docs/examples/audio-tagging.md`](docs/examples/audio-tagging.md).

## Threading

Every native inference task runs on a background thread pool (`Promise::async` from react-native-nitro-modules):

- VAD processing (plus a dedicated processor thread for streaming segmentation)
- Offline / streaming ASR decode (including hotword-biased decode)
- TTS synthesis
- Speaker embedding extraction, search / verify
- Speaker diarization
- Spoken language identification
- Speech enhancement
- Audio tagging
- Source separation
- Keyword spotting

JS calls return promises that resolve on the JS thread when the background work completes. Native event callbacks (VAD speech start/end, streaming partial/final results, ASR/TTS errors) are dispatched to JS without blocking inference.

### Choosing `numThreads`

Each model config takes a `numThreads` option (default `2`) passed straight to ONNX Runtime. To size it from the device, use `getCpuCoreCount()`:

```typescript
const speech = getOnnxSpeech();
const cores = speech.getCpuCoreCount(); // e.g. 8
await asr.load({ /* ... */ numThreads: Math.max(1, cores) });
```

It reports the hardware threads (logical CPU cores) currently available — the value returned by `std::thread::hardware_concurrency()`, so it reflects online cores on big.LITTLE chipsets. It returns `0` when the value is not computable, hence the `Math.max(1, ...)` guard.

## Testing

TypeScript tests:

```bash
yarn test
```

C++ unit tests (no model needed, registered with CTest):

```bash
yarn test:cpp
```

Functional tests drive the real engines and need the model tree under
`SHERPA_TEST_DATA` (~1.6 GB, and minutes of runtime), so they are a separate
target that CTest does not register:

```bash
SHERPA_TEST_DATA=$HOME/models-sherpa yarn test:functional
```

The C++ test suite covers:

- Audio sample / millisecond conversions
- Float vector / byte buffer round-trip
- Speaker record write/read round-trip (embedding + reference audio)
- `tryParseSpeakerIndex` edge cases (empty, negative, non-numeric, oversized)

## License

MIT
