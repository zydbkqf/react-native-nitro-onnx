package com.margelo.nitro.onnx.vision

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.media.ExifInterface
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
  fun probe(bytes: ByteArray, maxWidth: Int, maxHeight: Int, maxDecodedBytes: Long): IntArray {
    // Bounds-only pass: a header claiming a huge extent must be rejected before
    // BitmapFactory allocates the pixels.
    val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    BitmapFactory.decodeByteArray(bytes, 0, bytes.size, bounds)
    val width = bounds.outWidth
    val height = bounds.outHeight
    if (width <= 0 || height <= 0) {
      throw IllegalArgumentException("platform decode: image has no extent")
    }
    if (width > maxWidth || height > maxHeight) {
      throw IllegalArgumentException("platform decode: image exceeds maxWidth/maxHeight")
    }
    if (width.toLong() * height.toLong() * 4L > maxDecodedBytes) {
      throw IllegalArgumentException("platform decode: image exceeds maxDecodedBytes")
    }

    val orientation = readOrientation(bytes)
    val outputWidth = if (swapsAxes(orientation)) height else width
    val outputHeight = if (swapsAxes(orientation)) width else height
    if (outputWidth > maxWidth || outputHeight > maxHeight ||
      outputWidth.toLong() * outputHeight.toLong() * 4L > maxDecodedBytes
    ) {
      throw IllegalArgumentException("platform decode: oriented image exceeds limits")
    }
    return intArrayOf(outputWidth, outputHeight)
  }

  /**
   * Decodes [bytes] and writes straight RGBA8888 into [target], whose row pitch
   * is [targetRowStride]. Returns null when the write was direct, or a tight
   * direct buffer that the caller must copy row by row.
   */
  @JvmStatic
  fun decodeInto(
    bytes: ByteArray,
    target: ByteBuffer,
    targetRowStride: Int,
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

    val oriented = applyOrientation(decoded, readOrientation(bytes))
    try {
      val outputWidth = oriented.width
      val outputHeight = oriented.height
      if (outputWidth > maxWidth || outputHeight > maxHeight ||
        outputWidth.toLong() * outputHeight.toLong() * 4L > maxDecodedBytes
      ) {
        throw IllegalArgumentException("platform decode: oriented image exceeds limits")
      }

      val pixelBytes = outputWidth * 4
      if (targetRowStride == pixelBytes) {
        target.position(0)
        oriented.copyPixelsToBuffer(target)
        return null
      }

      // The native buffer pads rows to its 64-byte alignment. copyPixelsToBuffer
      // cannot insert that padding, so hand back one tight scratch and let C++
      // memcpy each row into the padded destination.
      val scratch = ByteBuffer.allocateDirect(outputWidth * outputHeight * 4)
      oriented.copyPixelsToBuffer(scratch)
      return scratch
    } finally {
      if (oriented !== decoded) {
        oriented.recycle()
      }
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
    ExifInterface(ByteArrayInputStream(bytes)).getAttributeInt(
      ExifInterface.TAG_ORIENTATION,
      ExifInterface.ORIENTATION_NORMAL,
    )
  } catch (_: Exception) {
    ExifInterface.ORIENTATION_NORMAL
  }

  // BitmapFactory ignores EXIF orientation, so the transform is applied here to
  // match the vendored decoder's Orientation::Apply behaviour.
  private fun applyOrientation(source: Bitmap, orientation: Int): Bitmap {
    val matrix = Matrix()
    when (orientation) {
      ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.setScale(-1f, 1f)
      ExifInterface.ORIENTATION_ROTATE_180 -> matrix.setRotate(180f)
      ExifInterface.ORIENTATION_FLIP_VERTICAL -> {
        matrix.setRotate(180f)
        matrix.postScale(-1f, 1f)
      }
      ExifInterface.ORIENTATION_TRANSPOSE -> {
        matrix.setRotate(90f)
        matrix.postScale(-1f, 1f)
      }
      ExifInterface.ORIENTATION_ROTATE_90 -> matrix.setRotate(90f)
      ExifInterface.ORIENTATION_TRANSVERSE -> {
        matrix.setRotate(-90f)
        matrix.postScale(-1f, 1f)
      }
      ExifInterface.ORIENTATION_ROTATE_270 -> matrix.setRotate(-90f)
      else -> return source
    }
    return Bitmap.createBitmap(source, 0, 0, source.width, source.height, matrix, true)
  }
}
