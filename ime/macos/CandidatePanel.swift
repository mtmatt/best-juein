import Cocoa

/// A borderless panel under the caret: one page of candidates, one a line,
/// the highlighted one inverted, then the page number or a status. The typed
/// Zhuyin is not repeated: the marked text shows it, and a long one made the
/// panel as wide as itself.
final class CandidatePanel {
    private let panel: NSPanel
    private let label = NSTextField(labelWithString: "")
    private let padding: CGFloat = 6

    init() {
        panel = NSPanel(
            contentRect: NSRect(x: 0, y: 0, width: 200, height: 40),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered, defer: true)
        panel.level = .popUpMenu
        panel.hasShadow = true
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hidesOnDeactivate = false
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]

        let box = NSVisualEffectView()
        box.material = .popover
        box.state = .active
        box.wantsLayer = true
        box.layer?.cornerRadius = 6
        label.font = NSFont.systemFont(ofSize: 16)
        label.translatesAutoresizingMaskIntoConstraints = false
        box.addSubview(label)
        NSLayoutConstraint.activate([
            label.leadingAnchor.constraint(equalTo: box.leadingAnchor, constant: padding),
            label.topAnchor.constraint(equalTo: box.topAnchor, constant: padding),
        ])
        panel.contentView = box
    }

    /// - Parameters:
    ///   - page: the candidates of the current page
    ///   - selected: index into `page` to highlight, or nil
    ///   - stale: the page answers an earlier key: drawn dimmed
    ///   - footer: e.g. "1/3", or a status such as "載入中…"
    ///   - caret: the caret's rectangle in screen coordinates
    func show(page: [String], selected: Int?, stale: Bool, footer: String, caret: NSRect) {
        let text = NSMutableAttributedString()
        let dim: [NSAttributedString.Key: Any] = [
            .foregroundColor: NSColor.secondaryLabelColor,
            // Same-width digits: ⇧1..⇧4 line up, and the page number (2/12, 9/12)
            // keeps its width as you turn pages.
            .font: NSFont.monospacedDigitSystemFont(ofSize: 13, weight: .regular),
        ]
        for (i, word) in page.enumerated() {
            if i > 0 { text.append(NSAttributedString(string: "\n")) }
            let number = NSAttributedString(string: "⇧\(i + 1) ", attributes: dim)
            var attrs: [NSAttributedString.Key: Any] = [
                .font: NSFont.systemFont(ofSize: 16),
                .foregroundColor: stale ? NSColor.tertiaryLabelColor : NSColor.labelColor,
            ]
            if i == selected {
                attrs[.backgroundColor] = NSColor.selectedContentBackgroundColor
                attrs[.foregroundColor] = NSColor.alternateSelectedControlTextColor
            }
            text.append(number)
            text.append(NSAttributedString(string: word, attributes: attrs))
        }
        if !footer.isEmpty {
            if !page.isEmpty { text.append(NSAttributedString(string: "\n")) }
            text.append(NSAttributedString(string: footer, attributes: dim))
        }
        label.attributedStringValue = text
        label.sizeToFit()
        let size = NSSize(width: label.frame.width + 2 * padding,
                          height: label.frame.height + 2 * padding)

        // Below the caret; above it when that would leave the screen.
        let screen = NSScreen.screens.first { $0.frame.intersects(caret) } ?? NSScreen.main
        let bounds = screen?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        var origin = NSPoint(x: caret.minX, y: caret.minY - size.height - 4)
        if origin.y < bounds.minY { origin.y = caret.maxY + 4 }
        origin.x = min(max(origin.x, bounds.minX), bounds.maxX - size.width)
        panel.setFrame(NSRect(origin: origin, size: size), display: true)
        panel.orderFrontRegardless()
    }

    func hide() {
        panel.orderOut(nil)
    }
}
