import type { HybridView, HybridViewMethods, HybridViewProps } from 'react-native-nitro-modules';
import type { PipelineEntry, PipelinePayload, VisionCamera } from './VisionCamera.nitro';
/**
 * The preview side of the camera: it owns a `VisionCamera` controller, opens
 * the capture session, feeds every frame through `pipeline` and draws the
 * primitives that came back with the last result. One `active` state manages
 * both the session and the pipeline.
 *
 * The controller is private to the view — `getController()` hands it out for
 * the escape hatches (stats, a processor), but the view keeps the result slot
 * while mounted, so `setResultListener` on it would fight the view.
 *
 * One process has one capture session, so mounting this view while a headless
 * controller runs throws: there would be two bindings to one camera.
 */
export interface CameraViewProps extends HybridViewProps {
    /** Starts and stops the session. Dropping to `false` keeps the frame that is
     * already in flight; the session itself stops immediately. */
    active: boolean;
    /**
     * Stages the view feeds, in order. Replaced as a whole; an empty or missing
     * pipeline keeps the frames flowing with nothing to run.
     */
    pipeline?: PipelineEntry[];
    /** Draws the overlay. Defaults to true; false keeps the frames flowing. */
    showOverlay?: boolean;
    /**
     * Zoom ratio, 1 = wide. Values outside the device range are clamped, and
     * `undefined` leaves whatever the user last pinched. Writing it also works
     * after a pinch, because the prop is applied on every update.
     */
    zoom?: number;
    /**
     * One tap focuses (and meters exposure) at that point. Defaults to true.
     * Set false when a JS gesture handler owns the surface.
     */
    tapToFocus?: boolean;
    /**
     * The same JSON `setResultListener` would receive, minus the payload bytes.
     * The view owns the result slot while mounted, so set this instead of calling
     * `setResultListener` — a second listener would fight for the same slot.
     */
    onResult?: (resultJson: string) => void;
    /**
     * The tensors that belong to the JSON just published: embedding, masks.
     * Separate from `onResult` because a hybrid view prop cannot carry bytes
     * mixed into the JSON, and most listeners do not want them.
     */
    onPayloads?: (resultJson: string, payloads: PipelinePayload[]) => void;
}
export interface CameraViewMethods extends HybridViewMethods {
    /**
     * Focus at a point in **view** coordinates, 0..1 on both axes. The view
     * converts it to the sensor's point of interest, so JS never guesses.
     */
    focusAt(x: number, y: number): void;
    /** The device's maximum zoom ratio; 1 before a session exists. */
    getMaxZoom(): number;
    /** The controller the view owns, built once on mount and stopped on unmount. */
    getController(): VisionCamera;
}
export type CameraView = HybridView<CameraViewProps, CameraViewMethods>;
