// ------------------------------------------------------------------------------
// Nitro TypeScript specifications for @react-native-nitro-onnx/vision.
//
// Contract: image pixels stay native. JS only materialises them when it asks
// for a copy (`Image.toArrayBuffer`) or receives a preprocessed tensor
// (`ImageTensor.data`). Tensors cross module boundaries as plain structures
// (`shape` / `dtype` / `data`), never as shared hybrid objects, so vision and
// core do not have to know about each other.
// ------------------------------------------------------------------------------
export {};
