// ------------------------------------------------------------------------------
// Nitro TypeScript specifications for @react-native-nitro-onnx/tabular.
//
// Contract: dev/tabular-design.md v0.6 §8 (input/output binding), §9 (Nitro
// contract). Rows cross the boundary as plain records; the semantic feature
// layer produces a feature-name -> scalar map, and the binding layer maps that
// onto the model's actual inputs. The model family and tensor layout stay out
// of the feature layer.
//
// M1 native scope: the reader accepts only the raw direct-read subset (raw
// continuous features, scalar numeric inputs, fp32 tensors). Derived operators,
// categorical encoding, history/window config and any `cast` are rejected at
// load; see the package README "M1 boundary".
//
// Every data-returning method is async; the factory creates the session object
// synchronously. Schema/metadata/session errors surface as a coded rejection
// (see ../internal/errors.js).
// ------------------------------------------------------------------------------
export {};
