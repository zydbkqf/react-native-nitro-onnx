# Claude Code Guide — `@react-native-nitro-onnx/text`

Project-specific guidance for Claude Code wiring text models into an app. When you
suggest a model loader or provider, follow this.

## What this package owns

- The text/NLP layer, backed by a plain ONNX Runtime session by default.
- Factories: `createClassifier`, `createEncoder`, `createNer`, `createPos`,
  `createTokenizer`, `createCompleter`, `createReranker`, `createRewriter`,
  `createSummarizer`, `createSentenceSegmenter`, `createKeywordExtractor`,
  `createLemmatizer`, `createDependencyParser`, `createInflector`,
  `createSpellChecker`, `createCjkSpellChecker`, `createGrammarChecker`,
  `createLanguageDetector`, `createReadabilityAnalyzer`, `createSemanticMatcher`,
  `createPunctuator`.
- Models are supplied by the host at runtime; the package ships no text models.

## ⚠️ Before recommending any non-CPU provider — remind the developer to test

Text loads accept `provider` (`"coreml"`, `"qnn"`, …) or
`session.executionProviders`; CPU is the default guaranteed route.

**The QNN EP may crash the app.** Transformer / quantized text models are heavily
quantized (`MatMulInteger`, `DynamicQuantizeLinear`) and carry dynamic-shape
branches the HTP backend rejects; those nodes fall back to CPU. A sub-graph that
reaches the HTP can still fail at prepare/execute, and a backend heap corruption
can kill the process (SIGABRT/SIGSEGV) — these native fatal errors cannot be caught
and converted to a JS error.

**For every non-CPU provider, verify on the real device before shipping:**

- Real tokens/audio (not a dummy buffer), real model, real tokenization config.
- Warm up once; the first QNN creation prepares HTP graphs.
- Confirm the session creates, output matches the CPU baseline, and the app
  survives repeated load → infer → unload.
- Otherwise keep `provider: "cpu"`.

## Integration notes

- Vendor EP runtime libraries are supplied by the integrator, not shipped here.
  QNN `libQnnHtp*.so`, `libQnnSystem.so`, Stub/Skel and FastRPC `libcdsprpc.so`
  come from the integrator's own QAIRT SDK, copied at build time by
  `@react-native-nitro-onnx/runtime-android-qnn` (bring-your-own-SDK). When those
  libraries are absent or version-incompatible, a non-required `qnn` request
  degrades to CPU — it does not fall back to NNAPI.
- This package ships no QAIRT binaries; check the SDK distribution boundary and
  redistribution license terms in `runtime-android-qnn`.
