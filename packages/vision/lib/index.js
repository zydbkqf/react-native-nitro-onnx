// ------------------------------------------------------------------------------
// Public entry point for @react-native-nitro-onnx/vision.
//
// One install, one surface: a detector that owns its session, its preprocessing
// plan and its label table. Pixels and tensors stay native; JavaScript only
// hands bytes or a path in and gets boxes out.
// ------------------------------------------------------------------------------
import { NitroModules } from "react-native-nitro-modules";
import { asVisionRejection } from "./errors.js";
export { VisionError } from "./errors.js";
// In-place method wrapper for a Nitro hybrid. Two narrow jobs only:
//  1. Map a rejected Promise from a method through `asVisionRejection` so coded
//     native failures surface as `VisionError`.
//  2. Wrap a hybrid returned synchronously by a method the same way.
// It deliberately does NOT:
//  - unwrap a Promise and wrap the hybrid it resolves to (async results such as
//    `Image` are returned raw);
//  - catch a synchronous native exception thrown by `method.apply`; those remain
//    a plain `Error`.
// Methods are shadowed on the object itself rather than through a Proxy: a Proxy
// hides the JSI NativeState and fails when the hybrid is passed back to native.
function wrapHybrid(object) {
    const prototype = Object.getPrototypeOf(object);
    const descriptors = Object.assign({}, prototype ? Object.getOwnPropertyDescriptors(prototype) : {}, Object.getOwnPropertyDescriptors(object));
    for (const [key, descriptor] of Object.entries(descriptors)) {
        if (key === "constructor" || typeof descriptor.value !== "function") {
            continue;
        }
        const method = descriptor.value;
        Object.defineProperty(object, key, {
            configurable: true,
            writable: true,
            value: (...args) => {
                const result = method.apply(object, args);
                if (result instanceof Promise) {
                    return asVisionRejection(result);
                }
                if (result !== null && typeof result === "object" && !Array.isArray(result)) {
                    return wrapHybrid(result);
                }
                return result;
            },
        });
    }
    return object;
}
/** The shared module: everything else hangs off it. */
export function getOnnxVision() {
    const raw = NitroModules.createHybridObject("OnnxVision");
    return wrapHybrid(raw);
}
