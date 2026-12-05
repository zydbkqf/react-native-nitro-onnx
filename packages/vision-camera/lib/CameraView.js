import { createElement } from 'react';
import { callback, getHostComponent, } from 'react-native-nitro-modules';
import CameraViewConfig from '../nitrogen/generated/shared/json/CameraViewConfig.json';
/**
 * `getHostComponent` needs the generated config, not a codegen spec: the view
 * class itself is registered by the Nitro autolinking on both platforms.
 */
const CameraViewNative = getHostComponent('CameraView', () => CameraViewConfig);
/**
 * The React face of the view: it only wraps `onResult` the way React requires
 * — a plain function prop would be turned into `true` by the renderer — and
 * puts `children` above the preview. Everything else is native.
 */
export function CameraView({ onResult, hybridRef, children, ...props }) {
    return createElement(CameraViewNative, {
        ...props,
        onResult: onResult ? callback(onResult) : undefined,
        hybridRef: hybridRef ? callback(hybridRef) : undefined,
    }, children);
}
