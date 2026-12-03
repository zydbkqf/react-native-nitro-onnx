package com.margelo.nitro.onnx.vision

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import androidx.exifinterface.media.ExifInterface
import java.io.ByteArrayInputStream
import java.nio.ByteBuffer

/**
 * Android side of the platform image decoder. BitmapFactory covers JPEG, PNG,
 * WebP and (API 28+) HEIC, which is the set ImageIO covers on iOS.
 *
 * The full-size RGBA result is written straight into a direct buffer owned by
 * the native ImageBuffer. No IntArray, no RGBA ByteArray, and no JNI byte-array
 * copy: at 4K that was eight transient bytes per pixel on top of the bitmap
 * (IntArray plus RGBA ByteArray). When the native row stride has padding, a tight direct scratch is
 * returned instead and the native side copies rows into the padded buffer.
 */
object VisionImageDecoder {
  @JvmStatic
  fun probe(
    bytes: ByteArray,
    maxWidth: Int,
    maxHeight: Int,
    maxDecodedBytes: Long,
    applyOrientation: Boolean,
  ): IntArray {
    // Bounds-only pass: a header claiming a huge extent must be rejected before
    // BitmapFactory allocates the pixels.
    val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    BitmapFactory.decodeByteArray(bytes, 0, bytes.size, bounds)
    val width = bounds.outWidth
    val height = bounds.outHeight
    if (width <= 0 || height <= 0) {
      throw IllegalArgumentException("platform decode: image has no extent")
    }
    // Axis limits are applied to the oriented extent below. A 4000x3000 image
    // with EXIF Rotate 90 becomes 3000x4000, so rejecting the raw axes here
    // would refuse an image that fits. Pixel count is orientation-invariant.
    if (width.toLong() * height.toLong() * 4L > maxDecodedBytes) {
      throw IllegalArgumentException("platform decode: image exceeds maxDecodedBytes")
    }

    val orientation = if (applyOrientation) {
      readOrientation(bytes)
    } else {
      ExifInterface.ORIENTATION_NORMAL
    }
    val outputWidth = if (swapsAxes(orientation)) height else width
    val outputHeight = if (swapsAxes(orientation)) width else height
    if (outputWidth > maxWidth || outputHeight > maxHeight ||
      outputWidth.toLong() * outputHeight.toLong() * 4L > maxDecodedBytes
    ) {
      throw IllegalArgumentException("platform decode: oriented image exceeds limits")
    }
    return intArrayOf(outputWidth, outputHeight, orientation)
  }

  /**
   * Decodes [bytes] and writes straight RGBA8888 into [target], whose row pitch
   * is [targetRowStride]. [orientation] is the EXIF value from [probe].
   *
   * Returns null when the write was direct, or a tight direct buffer of raw,
   * un-oriented pixels. The native side rotates/mirrors that scratch into the
   * destination: Bitmap.createBitmap draws through a Canvas, and a Canvas
   * rejects the non-premultiplied bitmaps this decoder needs for straight alpha.
   */
  @JvmStatic
  fun decodeInto(
    bytes: ByteArray,
    target: ByteBuffer,
    targetRowStride: Int,
    orientation: Int,
    maxWidth: Int,
    maxHeight: Int,
    maxDecodedBytes: Long,
  ): ByteBuffer? {
    val options = BitmapFactory.Options().apply {
      inPreferredConfig = Bitmap.Config.ARGB_8888
      // Vision stores straight alpha; BitmapFactory premultiplies by default.
      inPremultiplied = false
    }
    val decoded = BitmapFactory.decodeByteArray(bytes, 0, bytes.size, options)
      ?: throw IllegalArgumentException("platform decode: unrecognised image data")

    try {
      val swaps = swapsAxes(orientation)
      val outputWidth = if (swaps) decoded.height else decoded.width
      val outputHeight = if (swaps) decoded.width else decoded.height
      if (outputWidth > maxWidth || outputHeight > maxHeight ||
        outputWidth.toLong() * outputHeight.toLong() * 4L > maxDecodedBytes
      ) {
        throw IllegalArgumentException("platform decode: oriented image exceeds limits")
      }

      if (orientation != ExifInterface.ORIENTATION_NORMAL) {
        // Raw pixels, still in source order. C++ applies the EXIF transform.
        val scratchBytes = decoded.width.toLong() * decoded.height * 4L
        if (scratchBytes > Int.MAX_VALUE) {
          throw IllegalArgumentException("platform decode: scratch exceeds buffer capacity")
        }
        val scratch = ByteBuffer.allocateDirect(scratchBytes.toInt())
        decoded.copyPixelsToBuffer(scratch)
        return scratch
      }

      if (outputWidth > Int.MAX_VALUE / 4) {
        throw IllegalArgumentException("platform decode: image row is too large")
      }
      val pixelBytes = outputWidth * 4
      if (targetRowStride == pixelBytes) {
        target.position(0)
        decoded.copyPixelsToBuffer(target)
        return null
      }

      // The native buffer pads rows to its 64-byte alignment. copyPixelsToBuffer
      // cannot insert that padding, so hand back one tight scratch and let C++
      // memcpy each row into the padded destination.
      val scratchBytes = outputWidth.toLong() * outputHeight * 4L
      if (scratchBytes > Int.MAX_VALUE) {
        throw IllegalArgumentException("platform decode: scratch exceeds buffer capacity")
      }
      val scratch = ByteBuffer.allocateDirect(scratchBytes.toInt())
      decoded.copyPixelsToBuffer(scratch)
      return scratch
    } finally {
      decoded.recycle()
    }
  }

  private fun swapsAxes(orientation: Int): Boolean = when (orientation) {
    ExifInterface.ORIENTATION_TRANSPOSE,
    ExifInterface.ORIENTATION_ROTATE_90,
    ExifInterface.ORIENTATION_TRANSVERSE,
    ExifInterface.ORIENTATION_ROTATE_270 -> true
    else -> false
  }

  private fun readOrientation(bytes: ByteArray): Int = try {
    val orientation = ExifInterface(ByteArrayInputStream(bytes)).getAttributeInt(
      ExifInterface.TAG_ORIENTATION,
      ExifInterface.ORIENTATION_NORMAL,
    )
    // AndroidX reports UNDEFINED (0) for a PNG with no eXIf chunk; that is a
    // normal image, not a transform.
    if (orientation == ExifInterface.ORIENTATION_UNDEFINED) {
      ExifInterface.ORIENTATION_NORMAL
    } else {
      orientation
    }
  } catch (_: Exception) {
    ExifInterface.ORIENTATION_NORMAL
  }

}
