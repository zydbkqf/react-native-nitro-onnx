package com.margelo.nitro.onnx.vision.camera

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.view.View
import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.max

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
  private data class Primitive(
    val kind: String,
    val points: FloatArray,
    val text: String,
    val rotation: Float,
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
  /** Upright camera rectangle in this view's coordinates; null means the whole view. */
  @Volatile
  private var viewport: RectF? = null

  private val stroke = Paint(Paint.ANTI_ALIAS_FLAG).apply {
    style = Paint.Style.STROKE
    strokeWidth = 3f
    color = Color.rgb(0, 220, 130)
  }
  private val fill = Paint(Paint.ANTI_ALIAS_FLAG).apply {
    style = Paint.Style.STROKE
    strokeWidth = 6f
    color = Color.rgb(255, 190, 40)
  }
  private val label = Paint(Paint.ANTI_ALIAS_FLAG).apply {
    textSize = 32f
    color = Color.WHITE
  }
  private val matrix = Matrix()

  /**
   * Frame geometry comes from the analyzer, which sees every buffer first and
   * runs on its own thread: it only swaps one immutable value and asks for a
   * redraw, so the fields are never written while a draw reads them.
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

  /** Takes the result JSON; the primitives are already flattened by native code. */
  fun accept(resultJson: String, contextObject: JSONObject?) {
    val root = runCatching { JSONObject(resultJson) }.getOrNull() ?: return
    val context = contextObject ?: root.optJSONObject("context")
    if (context != null) {
      val width = context.optInt("imageWidth", 0)
      val height = context.optInt("imageHeight", 0)
      if (width > 0 && height > 0) {
        val current = geometry
        if (current.width != width || current.height != height) {
          geometry = Geometry(width, height, current.rotation, current.mirrored)
        }
      }
    }
    val array: JSONArray = root.optJSONArray("overlay") ?: JSONArray()
    primitives.clear()
    for (index in 0 until array.length()) {
      val item = array.optJSONObject(index) ?: continue
      val pointsJson = item.optJSONArray("points") ?: JSONArray()
      // A malformed shape is skipped, never drawn as a degenerate box.
      if (pointsJson.length() < 2) continue
      val points = FloatArray(pointsJson.length()) { pointsJson.optDouble(it, 0.0).toFloat() }
      primitives.add(
        Primitive(
          kind = item.optString("kind"),
          points = points,
          text = item.optString("text"),
          rotation = item.optDouble("rotation", 0.0).toFloat(),
        )
      )
    }
    // posted from the pipeline thread; the draw itself stays on the UI thread.
    postInvalidate()
  }

  override fun onDraw(canvas: Canvas) {
    super.onDraw(canvas)
    val frame = geometry
    if (primitives.isEmpty() || frame.width <= 0 || frame.height <= 0) return
    canvas.save()
    canvas.concat(computeMatrix(frame))
    for (primitive in primitives) {
      when (primitive.kind) {
        "rect" -> drawRect(canvas, primitive.points)
        "polygon" -> drawPolygon(canvas, primitive.points)
        "line" -> drawLine(canvas, primitive.points)
        "point" -> drawPoint(canvas, primitive.points)
        "text" -> drawText(canvas, primitive)
      }
    }
    canvas.restore()
  }

  fun setViewport(bounds: RectF) {
    val current = viewport
    if (current != null && current == bounds) return
    viewport = RectF(bounds)
    invalidate()
  }

  private fun computeMatrix(frame: Geometry): Matrix {
    // The preview is letterboxed inside this view, so the source image maps onto
    // the preview rectangle, not onto the whole overlay.
    val bounds = viewport
    val left = bounds?.left ?: 0f
    val top = bounds?.top ?: 0f
    val viewWidth = bounds?.width()?.takeIf { it > 0 } ?: width.toFloat()
    val viewHeight = bounds?.height()?.takeIf { it > 0 } ?: height.toFloat()

    val rotated = frame.rotation % 180 != 0
    val sourceWidth = if (rotated) frame.height else frame.width
    val sourceHeight = if (rotated) frame.width else frame.height
    if (sourceWidth <= 0 || sourceHeight <= 0) return Matrix()
    val scale = max(viewWidth / sourceWidth, viewHeight / sourceHeight)
    matrix.reset()
    matrix.postTranslate(-frame.width / 2f, -frame.height / 2f)
    matrix.postRotate(frame.rotation.toFloat())
    matrix.postScale(scale, scale)
    matrix.postTranslate(left + viewWidth / 2f, top + viewHeight / 2f)
    if (frame.mirrored) matrix.postScale(-1f, 1f, left + viewWidth / 2f, top + viewHeight / 2f)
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

  private fun drawText(canvas: Canvas, primitive: Primitive) {
    if (primitive.points.size < 2 || primitive.text.isEmpty()) return
    canvas.save()
    // `rotation` is counter-clockwise degrees; Android's canvas turns clockwise.
    canvas.rotate(-primitive.rotation, primitive.points[0], primitive.points[1])
    canvas.drawText(primitive.text, primitive.points[0], primitive.points[1], label)
    canvas.restore()
  }
}
