import UIKit
import NitroModules

/**
 Draws the primitives the pipeline put in `overlay` and nothing else: it never
 learns what a detection or a text line is, so a new task type needs no change
 here as long as `overlay::describe` maps it to one of the five shapes.

 Points are source pixels. One matrix — contain scale, sensor rotation and the
 front mirror — maps them onto the preview, which is the only place that knows
 the view's size. Contain (not cover) keeps the overlay in the same centered
 rect the preview layer produces with `resizeAspect`.
 */
final class CameraOverlayView: UIView {
  private struct Primitive {
    let kind: String
    let points: [CGFloat]
  }

  private var primitives: [Primitive] = []
  /** Source-to-view scale used by the last draw, so strokes keep one weight. */
  private var drawScale: CGFloat = 1
  private var imageWidth: CGFloat = 0
  private var imageHeight: CGFloat = 0
  private var rotationDegrees: CGFloat = 0
  private var mirrored = false
  /** Aspect-fill like the preview layer; `false` keeps the whole frame visible. */
  var fills = true {
    didSet { if fills != oldValue { setNeedsDisplay() } }
  }

  private let strokeColor = UIColor(red: 0, green: 0.86, blue: 0.51, alpha: 1)
  private let fillColor = UIColor(red: 1, green: 0.75, blue: 0.16, alpha: 1)

  override init(frame: CGRect) {
    super.init(frame: frame)
    backgroundColor = .clear
    isOpaque = false
    isUserInteractionEnabled = false
    contentMode = .redraw
  }

  required init?(coder: NSCoder) { fatalError("init(coder:) is not supported") }

  func setFrameGeometry(width: Int, height: Int, rotationDegrees: Int, mirrored: Bool) {
    let width = CGFloat(width), height = CGFloat(height), rotation = CGFloat(rotationDegrees)
    if imageWidth == width && imageHeight == height && self.rotationDegrees == rotation && self.mirrored == mirrored {
      return
    }
    imageWidth = width
    imageHeight = height
    self.rotationDegrees = rotation
    self.mirrored = mirrored
    setNeedsDisplay()
  }

  // Header offsets of the frame blob, mirroring pipeline_frame.hpp.
  private static let headerSize = 56
  private static let versionOffset = 4
  private static let imageWidthOffset = 44
  private static let imageHeightOffset = 48
  private static let keyCountOffset = 52
  private static let sectionCountOffset = 54
  private static let keysOffset = 56
  private static let sectionEntrySize = 20
  private static let sectionOverlay: UInt8 = 4
  private static let frameVersion: UInt16 = 1

  /**
   * Takes one frame buffer; the overlay primitives are a section of it, in
   * source pixels, so nothing is re-derived here.
   *
   * Magic and version are checked before any offset is trusted: a stale or
   * foreign buffer read as geometry is worse than a frame that does not draw.
   */
  func accept(_ frame: ArrayBuffer) {
    let size = Int(frame.size)
    guard size >= Self.headerSize else { return }
    let base = frame.data
    let bytes = UnsafeRawBufferPointer(start: base, count: size)
    guard bytes[0] == 0x4E, bytes[1] == 0x58, bytes[2] == 0x52, bytes[3] == 0x46 else { return }
    let version = readU16(bytes, Self.versionOffset)
    guard version == Self.frameVersion else { return }

    let width = readU32(bytes, Self.imageWidthOffset)
    let height = readU32(bytes, Self.imageHeightOffset)
    if width > 0, height > 0 {
      imageWidth = CGFloat(width)
      imageHeight = CGFloat(height)
    }

    let keyCount = Int(readU16(bytes, Self.keyCountOffset))
    let sectionCount = Int(readU16(bytes, Self.sectionCountOffset))
    // The key table is variable length, so the section table starts where the
    // key lengths say it does, not at a constant offset.
    var cursor = Self.keysOffset
    for _ in 0..<keyCount {
      let length = Int(readU32(bytes, cursor))
      cursor += 4 + length
    }
    let blobStart = cursor + sectionCount * Self.sectionEntrySize

    var parsed: [Primitive] = []
    for index in 0..<sectionCount {
      let entry = cursor + index * Self.sectionEntrySize
      guard entry + Self.sectionEntrySize <= size else { break }
      guard bytes[entry + 2] == Self.sectionOverlay else { continue }
      let offset = Int(readU32(bytes, entry + 12))
      let length = Int(readU32(bytes, entry + 16))
      guard length >= 4, blobStart + offset + length <= size else { continue }
      parsed = readOverlay(bytes, blobStart + offset)
    }
    primitives = parsed
    setNeedsDisplay()
  }

  /** u32 count, then per item u8 kind, u8 reserved, i32 classId, f32 score, u16 points, f32 pairs. */
  private func readOverlay(_ bytes: UnsafeRawBufferPointer, _ start: Int) -> [Primitive] {
    let count = Int(readU32(bytes, start))
    var cursor = start + 4
    var out: [Primitive] = []
    out.reserveCapacity(count)
    let names = ["rect", "polygon", "line", "point"]
    for _ in 0..<count {
      guard cursor + 12 <= bytes.count else { break }
      let kind = bytes[cursor]
      // The header's u16 counts floats, not pairs: a rect writes four of them.
      let pointCount = Int(readU16(bytes, cursor + 10))
      cursor += 12
      guard cursor + pointCount * 4 <= bytes.count else { break }
      var values: [CGFloat] = []
      values.reserveCapacity(pointCount)
      for index in 0..<pointCount {
        values.append(CGFloat(readF32(bytes, cursor + index * 4)))
      }
      cursor += pointCount * 4
      guard kind < names.count else { continue }
      out.append(Primitive(kind: names[Int(kind)], points: values))
    }
    return out
  }

  private func readU16(_ bytes: UnsafeRawBufferPointer, _ offset: Int) -> UInt16 {
    UInt16(bytes[offset]) | (UInt16(bytes[offset + 1]) << 8)
  }

  private func readU32(_ bytes: UnsafeRawBufferPointer, _ offset: Int) -> UInt32 {
    UInt32(bytes[offset]) | (UInt32(bytes[offset + 1]) << 8) |
      (UInt32(bytes[offset + 2]) << 16) | (UInt32(bytes[offset + 3]) << 24)
  }

  private func readF32(_ bytes: UnsafeRawBufferPointer, _ offset: Int) -> Float {
    Float(bitPattern: readU32(bytes, offset))
  }

  override func draw(_ rect: CGRect) {
    guard !primitives.isEmpty, imageWidth > 0, imageHeight > 0,
          let context = UIGraphicsGetCurrentContext() else { return }
    context.saveGState()
    let transform = computeTransform()
    context.concatenate(transform)
    // Magnitude of the transform's basis, so mirroring cannot make it negative.
    drawScale = max(sqrt(transform.a * transform.a + transform.b * transform.b), 0.001)
    for primitive in primitives {
      switch primitive.kind {
      case "rect": drawRect(context, primitive.points)
      case "polygon": drawPolygon(context, primitive.points)
      case "line": drawLine(context, primitive.points)
      case "point": drawPoint(context, primitive.points)
      default: break
      }
    }
    context.restoreGState()
  }

  private func computeTransform() -> CGAffineTransform {
    let rotated = Int(rotationDegrees) % 180 != 0
    let sourceWidth = rotated ? imageHeight : imageWidth
    let sourceHeight = rotated ? imageWidth : imageHeight
    // Mirrors the preview layer's gravity: cover crops, contain letterboxes.
    let scale = fills
      ? max(bounds.width / sourceWidth, bounds.height / sourceHeight)
      : min(bounds.width / sourceWidth, bounds.height / sourceHeight)
    // `concatenating` applies the appended step after the existing one; the `...By`
    // helpers prepend, which put the half-size translation first and pushed every
    // primitive off the canvas.
    var transform = CGAffineTransform(translationX: -imageWidth / 2, y: -imageHeight / 2)
    transform = transform.concatenating(CGAffineTransform(rotationAngle: rotationDegrees * .pi / 180))
    transform = transform.concatenating(CGAffineTransform(scaleX: scale, y: scale))
    transform = transform.concatenating(
      CGAffineTransform(translationX: bounds.width / 2, y: bounds.height / 2))
    if mirrored {
      // Negate x, then shift back into the view: x' = bounds.width - x.
      transform = transform.concatenating(CGAffineTransform(scaleX: -1, y: 1))
      transform = transform.concatenating(CGAffineTransform(translationX: bounds.width, y: 0))
    }
    return transform
  }

  private func drawRect(_ context: CGContext, _ points: [CGFloat]) {
    guard points.count >= 4 else { return }
    context.setStrokeColor(strokeColor.cgColor)
    // Line widths are in source pixels and the transform scales them up, so the
    // weight is divided by the same scale: one thickness on screen at any crop.
    context.setLineWidth(2.5 / drawScale)
    context.stroke(CGRect(x: points[0], y: points[1],
                          width: points[2] - points[0], height: points[3] - points[1]))
  }

  private func drawPolygon(_ context: CGContext, _ points: [CGFloat]) {
    guard points.count >= 6 else { return }
    context.setStrokeColor(strokeColor.cgColor)
    context.setLineWidth(2.5 / drawScale)
    context.beginPath()
    context.move(to: CGPoint(x: points[0], y: points[1]))
    var index = 2
    while index + 1 < points.count {
      context.addLine(to: CGPoint(x: points[index], y: points[index + 1]))
      index += 2
    }
    context.closePath()
    context.strokePath()
  }

  private func drawLine(_ context: CGContext, _ points: [CGFloat]) {
    guard points.count >= 4 else { return }
    context.setStrokeColor(fillColor.cgColor)
    context.setLineWidth(4 / drawScale)
    context.move(to: CGPoint(x: points[0], y: points[1]))
    context.addLine(to: CGPoint(x: points[2], y: points[3]))
    context.strokePath()
  }

  private func drawPoint(_ context: CGContext, _ points: [CGFloat]) {
    guard points.count >= 2 else { return }
    context.setFillColor(fillColor.cgColor)
    context.fillEllipse(in: CGRect(x: points[0] - 6, y: points[1] - 6, width: 12, height: 12))
  }
}
