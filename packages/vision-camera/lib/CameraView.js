import { createElement } from 'react';
import { StyleSheet } from 'react-native';
import { callback, getHostComponent, } from 'react-native-nitro-modules';
import CameraViewConfig from '../nitrogen/generated/shared/json/CameraViewConfig.json';
/**
 * `getHostComponent` needs the generated config, not a codegen spec: the view
 * class itself is registered by the Nitro autolinking on both platforms.
 */
const CameraViewNative = getHostComponent('CameraView', () => CameraViewConfig);
/**
 * The React face of the view: it only wraps the two callback props the way
 * React requires — a plain function prop would be turned into `true` by the
 * renderer — and puts `children` above the preview. Everything else is native.
 */
export function CameraView({ onResult, onPayloads, hybridRef, children, style, previewAspectRatio, ...props }) {
    // Yoga resolves the box before the view is laid out, so native only ever sees
    // the result and cannot know that a side was left free. A pinned side means
    // the other side should follow the picture, which is what `aspectRatio` does;
    // with both sides given (or an explicit ratio) the picture is contained.
    const flat = StyleSheet.flatten(style) ?? {};
    const derivedStyle = flat.aspectRatio != null || (flat.width != null) === (flat.height != null)
        ? style
        : [style, { aspectRatio: previewAspectRatio ?? 3 / 4 }];
    return createElement(CameraViewNative, {
        ...props,
        style: derivedStyle,
        onResult: onResult ? callback(onResult) : undefined,
        onPayloads: onPayloads ? callback(onPayloads) : undefined,
        hybridRef: hybridRef ? callback(hybridRef) : undefined,
    }, children);
}
