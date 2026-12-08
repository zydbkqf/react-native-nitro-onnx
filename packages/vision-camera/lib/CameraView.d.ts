import { type ReactNode } from 'react';
import { type StyleProp, type ViewStyle } from 'react-native';
import { type HybridView, type HybridViewMethods } from 'react-native-nitro-modules';
import type { CameraViewMethods, CameraViewProps } from './specs/CameraView.nitro';
export interface CameraViewComponentProps extends CameraViewProps {
    children?: ReactNode;
    /** Gives JS the hybrid: `getMaxZoom`, `focusAt`, and the props as properties. */
    hybridRef?: (view: HybridView<CameraViewProps, CameraViewMethods>) => void;
    style?: StyleProp<ViewStyle>;
    /**
     * Used only when the style pins one side and leaves the other free: that
     * side then follows this ratio. Defaults to the upright sensor ratio, 3:4.
     */
    previewAspectRatio?: number;
}
/**
 * The React face of the view: it only wraps the two callback props the way
 * React requires — a plain function prop would be turned into `true` by the
 * renderer — and puts `children` above the preview. Everything else is native.
 */
export declare function CameraView({ onResult, onPayloads, hybridRef, children, style, previewAspectRatio, ...props }: CameraViewComponentProps): import("react").FunctionComponentElement<Omit<{
    hybridRef?: import("react-native-nitro-modules").NitroViewWrappedCallback<((ref: HybridView<CameraViewProps, CameraViewMethods>) => void) | undefined> | undefined;
    active: boolean;
    pipeline?: import(".").PipelineEntry[] | undefined;
    facing?: import("./specs/CameraView.nitro").CameraFacing | undefined;
    resizeMode?: import("./specs/CameraView.nitro").CameraResizeMode | undefined;
    zoom?: number | undefined;
    tapToFocus?: boolean | undefined;
    onResult?: import("react-native-nitro-modules").NitroViewWrappedCallback<((resultJson: string) => void) | undefined> | undefined;
    onPayloads?: import("react-native-nitro-modules").NitroViewWrappedCallback<((resultJson: string, payloads: import(".").PipelinePayload[]) => void) | undefined> | undefined;
} & import("react-native").ViewProps, "ref"> & {
    ref?: React.Ref<import("react-native").HostInstance> | undefined;
}>;
export type { CameraViewMethods, CameraViewProps, HybridViewMethods };
