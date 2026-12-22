// ------------------------------------------------------------------------------
// Nitro TypeScript specifications for @react-native-nitro-onnx/tabular.
//
// Contract: dev/tabular-design.md v0.6 §8 (input/output binding), §9 (Nitro
// contract). Rows cross the boundary as plain records; the semantic feature
// layer produces a feature-name -> scalar map, and the binding layer maps that
// onto the model's actual inputs. The model family and tensor layout stay out
// of the feature layer.
//
// M2-A native scope: the reader accepts raw direct-read continuous features,
// single-row derived operators (`difference` / `ratio` / `unit_price`), the
// ordered transform pipeline and categorical vocab encoding. `share`,
// `time_component`, history/window grouping and any `cast` are rejected at
// load; see the package README "Boundary".
//
// Every data-returning method is async; the factory creates the session object
// synchronously. Schema/metadata/session errors surface as a coded rejection
// (see ../internal/errors.js).
// ------------------------------------------------------------------------------
export {};
