import AppKit

// Draws the input method's icon: a filled rounded square with 「首」 knocked
// out of it, as a template image that macOS tints for light and dark mode.
// The input menu draws a third-party icon file in a 16×16 pt slot and squeezes
// a wider one to fit (measured: a 23×16 icon's glyph was squeezed to about
// 0.65 of its width). Apple's wider boxes, like 注 (22×16), are drawn by the system from
// TISIconLabels instead, so a square icon is the closest match.
//
// Usage: swift make_icon.swift icon.tiff [preview.png]
// The TIFF carries 1x and 2x bitmaps of a 16×16 pt icon, the size of Apple's
// own (TCIM's zhuyin.tiff). The optional PNG shows it at 8x as the menu bar
// would draw it, on dark and light.

let points = NSSize(width: 16, height: 16)

func drawIcon(in rect: NSRect) {
    // The full 16 pt height, with the corner radius of the system's own boxes
    // (注, A: about 23% of their height, measured from a menu screenshot).
    let radius = rect.height * 0.23
    let box = NSBezierPath(roundedRect: rect, xRadius: radius, yRadius: radius)
    NSColor.black.setFill()
    box.fill()
    let glyph = "首" as NSString
    let attrs: [NSAttributedString.Key: Any] = [
        .font: NSFont.systemFont(ofSize: rect.height * 0.72, weight: .semibold),
        .foregroundColor: NSColor.black,
    ]
    let size = glyph.size(withAttributes: attrs)
    NSGraphicsContext.current?.compositingOperation = .destinationOut
    glyph.draw(
        at: NSPoint(x: rect.midX - size.width / 2, y: rect.midY - size.height / 2),
        withAttributes: attrs)
    NSGraphicsContext.current?.compositingOperation = .sourceOver
}

func bitmap(width: Int, height: Int, draw: (NSRect) -> Void) -> NSBitmapImageRep {
    let rep = NSBitmapImageRep(
        bitmapDataPlanes: nil, pixelsWide: width, pixelsHigh: height,
        bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
        colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    draw(NSRect(x: 0, y: 0, width: width, height: height))
    NSGraphicsContext.restoreGraphicsState()
    return rep
}

let icon = NSImage(size: points)
for scale in [1, 2] {
    let rep = bitmap(
        width: Int(points.width) * scale, height: Int(points.height) * scale, draw: drawIcon)
    rep.size = points
    icon.addRepresentation(rep)
}
icon.isTemplate = true
guard let tiff = icon.tiffRepresentation else { exit(1) }
try tiff.write(to: URL(fileURLWithPath: CommandLine.arguments[1]))

if CommandLine.arguments.count > 2 {
    // Preview: the template tinted as the menu bar tints it, beside "ABC"-style text.
    let scale: CGFloat = 8
    let cell = NSSize(width: 90 * scale / 2, height: 24 * scale / 2)
    let preview = NSBitmapImageRep(
        bitmapDataPlanes: nil, pixelsWide: Int(cell.width), pixelsHigh: Int(cell.height) * 2,
        bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
        colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: preview)
    let themes: [(NSColor, NSColor)] = [
        (NSColor(white: 0.18, alpha: 1), NSColor(white: 0.92, alpha: 1)),  // dark
        (NSColor(white: 0.93, alpha: 1), NSColor(white: 0.10, alpha: 1)),  // light
    ]
    for (row, (background, ink)) in themes.enumerated() {
        let band = NSRect(x: 0, y: CGFloat(1 - row) * cell.height, width: cell.width, height: cell.height)
        background.setFill()
        band.fill()
        let size = NSSize(width: points.width * scale / 2, height: points.height * scale / 2)
        let iconRect = NSRect(
            x: band.minX + 4 * scale / 2, y: band.midY - size.height / 2,
            width: size.width, height: size.height)
        // Tint: draw the mask into a layer, then fill the ink through it.
        let tinted = NSImage(size: iconRect.size, flipped: false) { r in
            drawIcon(in: r)
            ink.set()
            r.fill(using: .sourceIn)
            return true
        }
        tinted.draw(in: iconRect)
        let label = "首碼注音" as NSString
        label.draw(
            at: NSPoint(x: iconRect.maxX + 6 * scale / 2, y: band.midY - 7 * scale / 2),
            withAttributes: [.font: NSFont.systemFont(ofSize: 11 * scale / 2), .foregroundColor: ink])
    }
    NSGraphicsContext.restoreGraphicsState()
    try preview.representation(using: .png, properties: [:])!
        .write(to: URL(fileURLWithPath: CommandLine.arguments[2]))
}
