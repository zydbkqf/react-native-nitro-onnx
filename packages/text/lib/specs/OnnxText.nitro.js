// ------------------------------------------------------------------------------
// Nitro TypeScript specifications for @react-native-nitro-onnx/text.
//
// Contract (dev/P0-design.md §8): every data-returning method is async, the
// factory creates objects synchronously, and all numeric arrays cross the
// boundary as ArrayBuffer with a fixed dtype and shape. Stage 1 covers the
// tokenizer path only; the model tasks (encoder / classifier / ner / pos) and
// the dictionary-backed objects are added to this file as their stages land.
//
// Strings arrive already validated by the JS wrapper: the native side only
// re-checks UTF-8 legality, because a lone surrogate cannot survive the JSI
// string conversion (design §4.4, §19.3).
// ------------------------------------------------------------------------------
export {};
