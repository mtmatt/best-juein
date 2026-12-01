import Cocoa

/// A borderless panel under the caret: the typed Zhuyin on the first line,
/// one page of candidates on the second, the highlighted one inverted.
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
    ///   - typed: the Zhuyin typed so far
    ///   - page: the candidates of the current page
    ///   - selected: index into `page` to highlight, or nil
    ///   - footer: e.g. "1/3", or a status such as "載入中…"
    ///   - caret: the caret's rectangle in screen coordinates
    func show(typed: String, page: [String], selected: Int?, footer: String, caret: NSRect) {
        let text = NSMutableAttributedString()
        let dim: [NSAttributedString.Key: Any] = [
            .foregroundColor: NSColor.secondaryLabelColor,
            .font: NSFont.systemFont(ofSize: 13),
        ]
        text.append(NSAttributedString(string: typed + "\n", attributes: dim))
        for (i, word) in page.enumerated() {
            let number = NSAttributedString(string: "⇧\(i + 1) ", attributes: dim)
            var attrs: [NSAttributedString.Key: Any] = [
                .font: NSFont.systemFont(ofSize: 16),
                .foregroundColor: NSColor.labelColor,
            ]
            if i == selected {
                attrs[.backgroundColor] = NSColor.selectedContentBackgroundColor
                attrs[.foregroundColor] = NSColor.alternateSelectedControlTextColor
            }
            text.append(number)
            text.append(NSAttributedString(string: word, attributes: attrs))
            text.append(NSAttributedString(string: "   "))
        }
        if !footer.isEmpty {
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
