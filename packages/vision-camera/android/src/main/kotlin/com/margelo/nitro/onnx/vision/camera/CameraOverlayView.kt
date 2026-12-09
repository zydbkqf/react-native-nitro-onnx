package com.margelo.nitro.onnx.vision.camera

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.view.View
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.max
import kotlin.math.min

/**
 * Draws the primitives the pipeline put in `overlay` and nothing else: it never
 * learns what a detection or a text line is, so a new task type needs no change
 * here as long as `overlay::describe` maps it to one of the five shapes.
 *
 * Points are source pixels. One matrix — cover scale, sensor rotation and the
 * front mirror — maps them onto the preview, which is the only place that knows
 * the view's size.
 */
internal class CameraOverlayView(context: Context) : View(context) {
  private companion object {
    // Header offsets of the frame blob, mirroring pipeline_frame.hpp.
    const val kHeaderSize = 56
    const val kVersionOffset = 4
    const val kVersion = 1
    const val kImageWidthOffset = 44
    const val kImageHeightOffset = 48
    const val kKeyCountOffset = 52
    const val kSectionCountOffset = 54
    const val kKeysOffset = 56
    const val kSectionEntrySize = 20
    const val kSectionOverlay = 4

    // Overlay primitive kinds, in the same order as overlay::Kind.
    const val kKindRect = 0
    const val kKindPolygon = 1
    const val kKindLine = 2
    const val kKindPoint = 3
  }

  private data class Primitive(
    val kind: String,
    val points: FloatArray,
  )

  private val primitives = ArrayList<Primitive>()
  /**
   * One immutable geometry, replaced as a whole. The analyzer writes it from its
   * own thread while `onDraw` reads it on the UI thread: separate fields would
   * let a draw pair a new rotation with an old size.
   */
  private class Geometry(val width: Int, val height: Int, val rotation: Int, val mirrored: Boolean)

  @Volatile
  private var geometry = Geometry(0, 0, 0, false)
  /** Camera rectangle in this view's coordinates; null means the whole view. */
  @Volatile
  private var pictureRect: RectF? = null

  private val stroke = Paint(Paint.ANTI_ALIAS_FLAG).apply {
    style = Paint.Style.STROKE
    color = Color.rgb(0, 220, 130)
  }
  private val fill = Paint(Paint.ANTI_ALIAS_FLAG).apply {
    style = Paint.Style.STROKE
    color = Color.rgb(255, 190, 40)
  }
  private val matrix = Matrix()

  /**
   * Frame geometry comes from the analyzer, which sees every buffer first and
   * runs on its own thread: it only swaps one immutable value and asks for a
   * redraw, so the fields are never written while a draw reads them.
   *
   * `rotation` is the clockwise turn that takes the buffer to the pose shown on
   * screen, which is what the picture does with it.
   */
  fun setFrameGeometry(width: Int, height: Int, rotation: Int, mirrored: Boolean) {
    val current = geometry
    if (current.width == width && current.height == height &&
      current.rotation == rotation && current.mirrored == mirrored
    ) {
      return
    }
    geometry = Geometry(width, height, rotation, mirrored)
    postInvalidate()
  }

  /**
   * Keeps the overlay section of one frame blob.
   *
   * The bytes are the same ones JS receives (see pipeline_frame.hpp): overlay
   * primitives are the first section, so the preview needs neither JSON nor its
   * own idea of what a detection looks like.
   */
  fun accept(frame: ByteBuffer) {
    if (frame.remaining() < kHeaderSize) return
    val buffer = frame.order(ByteOrder.LITTLE_ENDIAN)
    // Magic is checked before any offset is trusted: a stale or foreign buffer
    // would otherwise be read as geometry.
    if (buffer.get(0) != 'N'.code.toByte() || buffer.get(1) != 'X'.code.toByte() ||
      buffer.get(2) != 'R'.code.toByte() || buffer.get(3) != 'F'.code.toByte()
    ) return
    if (buffer.getShort(kVersionOffset).toInt() and 0xFFFF != kVersion) return

    val width = buffer.getInt(kImageWidthOffset)
    val height = buffer.getInt(kImageHeightOffset)
    if (width > 0 && height > 0) {
      val current = geometry
      if (current.width != width || current.height != height) {
        geometry = Geometry(width, height, current.rotation, current.mirrored)
      }
    }

    val keyCount = buffer.getShort(kKeyCountOffset).toInt() and 0xFFFF
    val sectionCount = buffer.getShort(kSectionCountOffset).toInt() and 0xFFFF
    // The key table is variable length, so the section table starts where the
    // key lengths say it does, not at a constant offset.
    var cursor = kKeysOffset
    repeat(keyCount) {
      val length = buffer.getInt(cursor)
      cursor += 4 + length
    }
    val blobStart = cursor + sectionCount * kSectionEntrySize
    primitives.clear()
    for (index in 0 until sectionCount) {
      val entry = cursor + index * kSectionEntrySize
      if (buffer.get(entry + 2).toInt() != kSectionOverlay) continue
      val offset = buffer.getInt(entry + 12)
      val length = buffer.getInt(entry + 16)
      if (length < 4) continue
      readOverlay(buffer, blobStart + offset)
    }
    postInvalidate()
  }

  /** u32 count, then per item u8 kind, u8 reserved, i32 classId, f32 score, u16 points, f32 pairs. */
  private fun readOverlay(buffer: ByteBuffer, start: Int) {
    val count = buffer.getInt(start)
    var cursor = start + 4
    for (index in 0 until count) {
      val kind = buffer.get(cursor).toInt()
      val pointCount = buffer.getShort(cursor + 10).toInt() and 0xFFFF
      cursor += 12
      val points = FloatArray(pointCount) { buffer.getFloat(cursor + it * 4) }
      cursor += pointCount * 4
      // A malformed shape is skipped, never drawn as a degenerate box.
      if (points.size < 2) continue
      val name = when (kind) {
        kKindRect -> "rect"
        kKindPolygon -> "polygon"
        kKindLine -> "line"
        kKindPoint -> "point"
        else -> continue
      }
      primitives.add(Primitive(kind = name, points = points))
    }
  }

  override fun onDraw(canvas: Canvas) {
    super.onDraw(canvas)
    val frame = geometry
    if (primitives.isEmpty() || frame.width <= 0 || frame.height <= 0) return
    canvas.save()
    val drawn = computeMatrix(frame)
    canvas.concat(drawn)
    // The matrix scales source pixels up to view pixels, so a fixed source width
    // would get heavier as the crop gets smaller. Dividing by the scale keeps one
    // weight on screen whatever the frame size is.
    val scale = drawn.mapRadius(1f).takeIf { it > 0f } ?: 1f
    stroke.strokeWidth = 2.5f / scale
    fill.strokeWidth = 4f / scale
    for (primitive in primitives) {
      when (primitive.kind) {
        "rect" -> drawRect(canvas, primitive.points)
        "polygon" -> drawPolygon(canvas, primitive.points)
        "line" -> drawLine(canvas, primitive.points)
        "point" -> drawPoint(canvas, primitive.points)
      }
    }
    canvas.restore()
  }

  /** The rectangle the preview actually draws the picture into; may exceed the view. */
  fun setPictureRect(bounds: RectF) {
    val current = pictureRect
    if (current != null && current == bounds) return
    pictureRect = RectF(bounds)
    invalidate()
  }

  private fun computeMatrix(frame: Geometry): Matrix {
    // The picture the preview draws, as the view measured it: letterboxed inside
    // this view under `contain`, and larger than it under `cover`. Scaling the
    // frame into that rectangle — rather than into the view — is what keeps the
    // aspect right when the window and the picture disagree, which is every
    // landscape pose.
    val picture = pictureRect
    val centerX = picture?.centerX() ?: (width / 2f)
    val centerY = picture?.centerY() ?: (height / 2f)
    val pictureWidth = picture?.width()?.takeIf { it > 0f } ?: width.toFloat()
    val pictureHeight = picture?.height()?.takeIf { it > 0f } ?: height.toFloat()

    val rotated = frame.rotation % 180 != 0
    val sourceWidth = if (rotated) frame.height else frame.width
    val sourceHeight = if (rotated) frame.width else frame.height
    if (sourceWidth <= 0 || sourceHeight <= 0) return Matrix()
    val scale = max(pictureWidth / sourceWidth, pictureHeight / sourceHeight)
    matrix.reset()
    matrix.postTranslate(-frame.width / 2f, -frame.height / 2f)
    // rotationDegrees runs clockwise, which is the direction canvas angles take
    // with y pointing down, so the same value carries straight over.
    matrix.postRotate(frame.rotation.toFloat())
    matrix.postScale(scale, scale)
    matrix.postTranslate(centerX, centerY)
    if (frame.mirrored) matrix.postScale(-1f, 1f, centerX, centerY)
    return matrix
  }

  private fun drawRect(canvas: Canvas, points: FloatArray) {
    if (points.size < 4) return
    canvas.drawRect(points[0], points[1], points[2], points[3], stroke)
  }

  private fun drawPolygon(canvas: Canvas, points: FloatArray) {
    if (points.size < 6) return
    val path = Path()
    path.moveTo(points[0], points[1])
    var index = 2
    while (index + 1 < points.size) {
      path.lineTo(points[index], points[index + 1])
      index += 2
    }
    path.close()
    canvas.drawPath(path, stroke)
  }

  private fun drawLine(canvas: Canvas, points: FloatArray) {
    if (points.size < 4) return
    canvas.drawLine(points[0], points[1], points[2], points[3], fill)
  }

  private fun drawPoint(canvas: Canvas, points: FloatArray) {
    if (points.size < 2) return
    canvas.drawCircle(points[0], points[1], 6f, fill)
  }
}
