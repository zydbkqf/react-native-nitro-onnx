// ------------------------------------------------------------------------------
// Nitro TypeScript specifications for @react-native-nitro-onnx/tabular.
//
// Contract: dev/tabular-design.md v0.6 §8 (input/output binding), §9 (Nitro
// contract). Rows cross the boundary as plain records; the semantic feature
// layer produces a feature-name -> scalar map, and the binding layer maps that
// onto the model's actual inputs. The model family and tensor layout stay out
// of the feature layer.
//
// Feature scope (M2): single-row operators (`difference` / `ratio` /
// `unit_price` / `time_component`), the ordered transform pipeline,
// categorical vocab encoding, share scopes, `rows`/`duration` rolling windows,
// `cumsum`, `trend_slope`, `yoy`/`mom` period growth, and explicit history
// rows. A `feature` dependency may reference a single-row node only; batch-
// scope outputs are not visible to other nodes. See the README "Boundary".
//
// Every data-returning method is async; the factory creates the session object
// synchronously. Schema/metadata/session errors surface as a coded rejection
// (see ../internal/errors.js).
// ------------------------------------------------------------------------------
export {};
