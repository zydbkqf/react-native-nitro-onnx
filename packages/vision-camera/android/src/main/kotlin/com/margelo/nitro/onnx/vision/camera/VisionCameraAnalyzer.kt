package com.margelo.nitro.onnx.vision.camera

import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy

/**
 * The adapter side of the bridge: hand every image to the camera and let the
 * native scheduler decide what happens to it.
 *
 * Must be installed as an `ImageAnalysis.Analyzer`: the frame stays retained
 * until the native lease is released, which is what keeps the pixel pointers
 * valid while the processor runs.
 */

class VisionCameraAnalyzer(
  private val camera: HybridVisionCamera,
  /** Frame geometry, for the overlay: the buffer's size and its rotation. */
  private val onFrame: ((width: Int, height: Int, rotationDegrees: Int) -> Unit)? = null,
) : ImageAnalysis.Analyzer {
  /** Frames the native layer refused; already closed, nothing to do here. */
  var dropped: Long = 0L
    private set

  override fun analyze(image: ImageProxy) {
    onFrame?.invoke(image.width, image.height, image.imageInfo.rotationDegrees)
    val timestampNs = image.imageInfo.timestamp
    // Rotation has to reach the native metadata, not only the overlay: the
    // snapshot encoder has no other way of knowing the frame is sideways.
    if (camera.submitFrame(image, timestampNs, image.imageInfo.rotationDegrees) != 0) {
      dropped += 1
    }
  }
}
