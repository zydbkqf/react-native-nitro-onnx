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
 * The result is an RGBA8888 byte array preceded by an 8-byte big-endian
 * width/height header, so C++ can allocate the ImageBuffer without a second
 * JNI round trip.
 */
object VisionImageDecoder {
  @JvmStatic
  fun decode(bytes: ByteArray, maxWidth: Int, maxHeight: Int, maxDecodedBytes: Long): ByteArray {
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

      val pixels = IntArray(outputWidth * outputHeight)
      oriented.getPixels(pixels, 0, outputWidth, 0, 0, outputWidth, outputHeight)

      val header = ByteBuffer.allocate(8).putInt(outputWidth).putInt(outputHeight).array()
      val output = ByteArray(8 + pixels.size * 4)
      System.arraycopy(header, 0, output, 0, 8)
      var offset = 8
      for (pixel in pixels) {
        output[offset] = ((pixel shr 16) and 0xFF).toByte()
        output[offset + 1] = ((pixel shr 8) and 0xFF).toByte()
        output[offset + 2] = (pixel and 0xFF).toByte()
        output[offset + 3] = ((pixel ushr 24) and 0xFF).toByte()
        offset += 4
      }
      return output
    } finally {
      if (oriented !== decoded) {
        oriented.recycle()
      }
      decoded.recycle()
    }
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
