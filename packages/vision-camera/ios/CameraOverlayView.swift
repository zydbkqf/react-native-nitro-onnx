import UIKit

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
    let text: String
    let rotation: CGFloat
  }

  private var primitives: [Primitive] = []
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

  /** Takes the result JSON; the primitives are already flattened by native code. */
  func accept(_ resultJson: String) {
    guard let data = resultJson.data(using: .utf8),
          let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return }
    if let context = root["context"] as? [String: Any],
       let width = context["imageWidth"] as? NSNumber,
       let height = context["imageHeight"] as? NSNumber,
       width.intValue > 0, height.intValue > 0 {
      imageWidth = CGFloat(width.intValue)
      imageHeight = CGFloat(height.intValue)
    }
    let items = root["overlay"] as? [[String: Any]] ?? []
    primitives = items.compactMap { item in
      guard let kind = item["kind"] as? String,
            let points = item["points"] as? [NSNumber], points.count >= 2 else { return nil }
      return Primitive(kind: kind,
                       points: points.map { CGFloat($0.doubleValue) },
                       text: item["text"] as? String ?? "",
                       rotation: CGFloat((item["rotation"] as? NSNumber)?.doubleValue ?? 0))
    }
    setNeedsDisplay()
  }

  override func draw(_ rect: CGRect) {
    guard !primitives.isEmpty, imageWidth > 0, imageHeight > 0,
          let context = UIGraphicsGetCurrentContext() else { return }
    context.saveGState()
    context.concatenate(computeTransform())
    for primitive in primitives {
      switch primitive.kind {
      case "rect": drawRect(context, primitive.points)
      case "polygon": drawPolygon(context, primitive.points)
      case "line": drawLine(context, primitive.points)
      case "point": drawPoint(context, primitive.points)
      case "text": drawText(context, primitive)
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
    context.setLineWidth(3)
    context.stroke(CGRect(x: points[0], y: points[1],
                          width: points[2] - points[0], height: points[3] - points[1]))
  }

  private func drawPolygon(_ context: CGContext, _ points: [CGFloat]) {
    guard points.count >= 6 else { return }
    context.setStrokeColor(strokeColor.cgColor)
    context.setLineWidth(3)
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
    context.setLineWidth(6)
    context.move(to: CGPoint(x: points[0], y: points[1]))
    context.addLine(to: CGPoint(x: points[2], y: points[3]))
    context.strokePath()
  }

  private func drawPoint(_ context: CGContext, _ points: [CGFloat]) {
    guard points.count >= 2 else { return }
    context.setFillColor(fillColor.cgColor)
    context.fillEllipse(in: CGRect(x: points[0] - 6, y: points[1] - 6, width: 12, height: 12))
  }

  private func drawText(_ context: CGContext, _ primitive: Primitive) {
    guard primitive.points.count >= 2, !primitive.text.isEmpty else { return }
    context.saveGState()
    // `rotation` is counter-clockwise degrees; the flipped context turns that
    // into UIKit's clockwise rotation, hence the sign below.
    context.translateBy(x: primitive.points[0], y: primitive.points[1])
    context.rotate(by: -primitive.rotation * .pi / 180)
    let attributes: [NSAttributedString.Key: Any] = [
      .font: UIFont.systemFont(ofSize: 16),
      .foregroundColor: UIColor.white
    ]
    (primitive.text as NSString).draw(at: .zero, withAttributes: attributes)
    context.restoreGState()
  }
}
