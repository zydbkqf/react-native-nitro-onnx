import type { HybridView, HybridViewMethods, HybridViewProps } from 'react-native-nitro-modules';
import type { VisionCamera } from './VisionCamera.nitro';
/**
 * The preview side of the camera: it opens its own capture session, hands every
 * frame to `controller` and draws the primitives that came back with the last
 * result. `controller` is a hybrid prop, not a number, so the view and the
 * pipeline always belong to the same instance.
 *
 * One process has one capture session, so mounting this view while the headless
 * `controller.start()` runs throws: there would be two bindings to one camera.
 */
export interface CameraViewProps extends HybridViewProps {
    /** Starts and stops the session. Dropping to `false` keeps the frame that is
     * already in flight; the session itself stops immediately. */
    active: boolean;
    /** The pipeline this view feeds. Its result slot is owned by the view. */
    controller: VisionCamera;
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
}
export interface CameraViewMethods extends HybridViewMethods {
    /**
     * Focus at a point in **view** coordinates, 0..1 on both axes. The view
     * converts it to the sensor's point of interest, so JS never guesses.
     */
    focusAt(x: number, y: number): void;
    /** The device's maximum zoom ratio; 1 before a session exists. */
    getMaxZoom(): number;
}
export type CameraView = HybridView<CameraViewProps, CameraViewMethods>;
