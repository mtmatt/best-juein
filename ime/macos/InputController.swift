import Cocoa
import InputMethodKit

/// Dachen (大千) layout, as engine.DACHEN; space is the first tone.
private let dachen: [String: String] = [
    "1": "ㄅ", "q": "ㄆ", "a": "ㄇ", "z": "ㄈ",
    "2": "ㄉ", "w": "ㄊ", "s": "ㄋ", "x": "ㄌ",
    "3": "ˇ", "e": "ㄍ", "d": "ㄎ", "c": "ㄏ",
    "4": "ˋ", "r": "ㄐ", "f": "ㄑ", "v": "ㄒ",
    "5": "ㄓ", "t": "ㄔ", "g": "ㄕ", "b": "ㄖ",
    "6": "ˊ", "y": "ㄗ", "h": "ㄘ", "n": "ㄙ",
    "7": "˙", "u": "ㄧ", "j": "ㄨ", "m": "ㄩ",
    "8": "ㄚ", "i": "ㄛ", "k": "ㄜ", ",": "ㄝ",
    "9": "ㄞ", "o": "ㄟ", "l": "ㄠ", ".": "ㄡ",
    "0": "ㄢ", "p": "ㄣ", ";": "ㄤ", "/": "ㄥ",
    "-": "ㄦ", " ": "ˉ",
]
private let tones: Set<String> = ["ˇ", "ˋ", "ˊ", "˙", "ˉ"]
private let punctuation: [String: String] = [
    "<": "，", ">": "。", "?": "？", ":": "：", "\"": "、", "!": "！",
    "[": "「", "]": "」", "{": "『", "}": "』",
    "\\": "、",
]
private let pageSize = 4  // more is more to read
private let maxSymbols = 40  // past this, ranking a word takes most of a second
private let contextChars = 200  // text before the cursor sent; CLIENT_CONTEXT_CHARS in engine.py
private let shiftDigits = Array("!@#$%^&*(".prefix(pageSize)).map(String.init)

/// The user's choices, from the input menu (both off by default).
enum Settings {
    static let englishUntilEnterKey = "EnglishUntilEnter"
    static let shiftTogglesKey = "ShiftToggles"
    /// An English word started with Shift goes on through spaces and
    /// punctuation until Enter (a phrase), not only letters and digits.
    static var englishUntilEnter: Bool { UserDefaults.standard.bool(forKey: englishUntilEnterKey) }
    /// Shift pressed and released alone switches between Zhuyin and English
    /// (keys straight to the app, as under Caps Lock).
    static var shiftToggles: Bool { UserDefaults.standard.bool(forKey: shiftTogglesKey) }
}

private enum Key {
    static let returnKey: UInt16 = 36, enter: UInt16 = 76, tab: UInt16 = 48
    static let delete: UInt16 = 51, forwardDelete: UInt16 = 117, escape: UInt16 = 53
    static let left: UInt16 = 123, right: UInt16 = 124, down: UInt16 = 125, up: UInt16 = 126
    static let pageUp: UInt16 = 116, pageDown: UInt16 = 121
    static let leftShift: UInt16 = 56, rightShift: UInt16 = 60
}

/// One per client text view. Keys follow proto.py's AB mode: type Zhuyin
/// (first symbol per character, or more), Enter commits the highlighted
/// candidate, Shift+1..4 commits the Nth of the page, Tab/↓ and Shift-Tab/↑
/// move the highlight, →/← turn the page, Esc cancels, Backspace deletes a
/// symbol, Shift+Backspace deletes them all. A word given up (Esc, or every
/// symbol deleted) is logged as abandoned, never learned.
///
/// English: Shift+letter starts an English word (Rust, DMA, Qwen3) that
/// letters and digits extend until a space, punctuation or Enter (or, with
/// Settings.englishUntilEnter, everything but Enter extends; Tab cycles it
/// through as typed, lowercase and uppercase); it is
/// reported to the daemon, which learns it as a candidate term. Under Caps
/// Lock keys pass straight through (terms typed so are learned from context).
@objc(BestJueinInputController)
final class BestJueinInputController: IMKInputController {
    private static let panel = CandidatePanel()

    private var symbols: [String] = []
    private var keys: [String] = []
    private var context: String?  // text before the cursor when composing began
    private var contextAfter: String?  // and the first few characters after it
    private var contextCut: Bool?  // whether `context` stops short of the document's start
    private var contextDeleted = 0  // deleting keys the app got before `context` was read
    private var deletedSinceInsert = 0  // deleting keys passed to the app since we last inserted text
    private var candidates: [String] = []
    private var total = 0
    private var rankedFor = ""  // the symbols `candidates` answer
    private var hasRanking = false  // the daemon answered for `rankedFor`
    private var selected = 0
    private var lastMs: Double = 0
    private var status = ""
    private var serial = 0
    private var english: String?  // an English word started with Shift, as typed
    private var englishCase = 0  // which of englishForms is shown and committed (Tab cycles)
    private var peak = ""  // the longest Zhuyin typed for this word
    private var peakShown: [String] = []  // the first page ranked for `peak`

    private var typed: String { symbols.joined() }

    /// What a commit picks: the highlighted candidate, or the Nth of its page.
    private enum Pick {
        case highlighted
        case onPage(Int)
    }
    private var composing: Bool { !symbols.isEmpty }

    /// English mode switched on by Shift alone (Settings.shiftToggles); one
    /// for all apps, as the input menu's choice is.
    private static var bypass = false
    private static var flashSerial = 0  // the 中/英 flash a delayed hide belongs to
    private var shiftAlone = false  // one Shift is down and nothing else happened since
    private var shiftDownAt: TimeInterval = 0  // when it went down (event time)

    override func recognizedEvents(_ sender: Any!) -> Int {
        let mask: NSEvent.EventTypeMask = [
            .keyDown, .flagsChanged, .leftMouseDown, .rightMouseDown, .otherMouseDown,
        ]
        return Int(mask.rawValue)
    }

    override func menu() -> NSMenu! {
        let menu = NSMenu()
        for (title, key, action) in [
            ("英文直到按 Enter 才結束", Settings.englishUntilEnterKey, #selector(toggleEnglishUntilEnter(_:))),
            ("單按 Shift 切換中英", Settings.shiftTogglesKey, #selector(toggleShiftToggles(_:))),
        ] {
            let item = NSMenuItem(title: title, action: action, keyEquivalent: "")
            item.state = UserDefaults.standard.bool(forKey: key) ? .on : .off
            menu.addItem(item)
        }
        return menu
    }

    @objc func toggleEnglishUntilEnter(_ sender: Any?) {
        UserDefaults.standard.set(!Settings.englishUntilEnter, forKey: Settings.englishUntilEnterKey)
    }

    @objc func toggleShiftToggles(_ sender: Any?) {
        UserDefaults.standard.set(!Settings.shiftToggles, forKey: Settings.shiftTogglesKey)
        if !Settings.shiftToggles { Self.bypass = false }
    }

    /// One Shift pressed and released within a second, with no key, other
    /// modifier, click or scroll in between, switches Zhuyin/English.
    private func handleFlags(_ event: NSEvent, client: IMKTextInput) {
        let flags = event.modifierFlags.intersection(.deviceIndependentFlagsMask)
        let isShift = event.keyCode == Key.leftShift || event.keyCode == Key.rightShift
        // Which Shift keys are down (the device-dependent bits of the flags;
        // events from remote desktops and remappers may carry none: then
        // a Shift event with Shift down counts as this one going down).
        let raw = event.modifierFlags.rawValue
        let ownBit: UInt = event.keyCode == Key.leftShift ? 0x2 : 0x4
        let hasBits = raw & 0x6 != 0
        let shiftsDown = hasBits ? (raw & 0x2 != 0 ? 1 : 0) + (raw & 0x4 != 0 ? 1 : 0) : 1
        let ownDown = hasBits ? raw & ownBit != 0 : flags.contains(.shift)
        if isShift && ownDown && flags == .shift && shiftsDown == 1 && !shiftAlone {
            shiftAlone = true  // one Shift went down, alone
            shiftDownAt = event.timestamp
            return
        }
        let released = isShift && !flags.contains(.shift)
        if released && shiftAlone && Settings.shiftToggles
            && event.timestamp - shiftDownAt < 1 && !mouseOrScroll(since: shiftDownAt, at: event.timestamp) {
            finishAll(client)
            Self.bypass.toggle()
            flashMode(client)
        }
        shiftAlone = false  // released, both Shifts, or another modifier
    }

    /// Whether a click or scroll happened anywhere since `start` (the system's
    /// own record: clicks outside the client never reach us).
    private func mouseOrScroll(since start: TimeInterval, at now: TimeInterval) -> Bool {
        let held = now - start
        let kinds: [CGEventType] = [.leftMouseDown, .rightMouseDown, .otherMouseDown, .scrollWheel]
        return kinds.contains {
            CGEventSource.secondsSinceLastEventType(.combinedSessionState, eventType: $0) < held
        }
    }

    /// Shows 中 or 英 by the caret (or the mouse, if the app gives no caret)
    /// for a moment.
    private func flashMode(_ client: IMKTextInput) {
        var caret = NSRect.zero
        _ = client.attributes(forCharacterIndex: 0, lineHeightRectangle: &caret)
        if caret == .zero { caret = NSRect(origin: NSEvent.mouseLocation, size: .zero) }
        Self.panel.show(page: [], selected: nil, stale: false, footer: Self.bypass ? "英" : "中", caret: caret)
        Self.flashSerial += 1
        let mine = Self.flashSerial
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.7) {
            if Self.flashSerial == mine { Self.panel.hide() }
        }
    }

    /// Takes down a 中/英 flash at once (a word is starting).
    private func endFlash() {
        Self.flashSerial += 1
        Self.panel.hide()
    }

    override func activateServer(_ sender: Any!) {
        super.activateServer(sender)
        EngineClient.shared.startServerIfNeeded()
    }

    override func deactivateServer(_ sender: Any!) {
        if let client = sender as? IMKTextInput { finishAll(client) }
        clear()
        super.deactivateServer(sender)
    }

    override func commitComposition(_ sender: Any!) {
        if let client = sender as? IMKTextInput { finishAll(client) }
    }

    override func handle(_ event: NSEvent!, client sender: Any!) -> Bool {
        guard let event = event, let client = sender as? IMKTextInput else { return false }
        if event.type == .flagsChanged {
            handleFlags(event, client: client)
            return false
        }
        shiftAlone = false  // a key or click while Shift is down: not Shift alone
        guard event.type == .keyDown else { return false }
        let flags = event.modifierFlags.intersection(.deviceIndependentFlagsMask)
        let chars = event.characters ?? ""
        var appBehind = false  // we inserted text during this key: the app may not show it yet

        // Shortcuts pass through; finish any word first.
        if flags.contains(.command) || flags.contains(.control) || flags.contains(.option) {
            finishAll(client)
            return passToApp(event)
        }

        // Caps Lock: English goes straight to the app. Terms typed this way
        // are learned later, from the text before the cursor.
        if flags.contains(.capsLock) || Self.bypass {
            finishAll(client)
            return passToApp(event)
        }

        if let word = english {
            switch event.keyCode {
            case Key.delete:
                let shorter = flags.contains(.shift) ? "" : String(word.dropLast())
                if shorter.isEmpty { cancel(client) } else { markEnglish(shorter, client: client) }
                return true
            case Key.returnKey, Key.enter, Key.escape:
                finishEnglish(client)
                return true
            case Key.tab:  // as typed → lowercase → uppercase (Shift-Tab: back)
                let count = englishForms(word).count
                englishCase = (englishCase + (flags.contains(.shift) ? count - 1 : 1)) % count
                markEnglish(word, client: client)
                return true
            default:
                break
            }
            if isAsciiAlphanumeric(chars) || (Settings.englishUntilEnter && isPrintableAscii(chars)) {
                markEnglish(word + chars, client: client)
                return true
            }
            finishEnglish(client)  // then the key does what it does after any word
            appBehind = true
        }

        // Shift+letter starts an English word: it and the letters after it stay
        // English until a space, punctuation or Enter (Rust, DMA, Qwen3), or
        // only Enter with Settings.englishUntilEnter.
        if flags.contains(.shift), chars.count == 1, chars.first!.isASCII, chars.first!.isLetter {
            if composing {
                // The engine already holds the word just committed; the app
                // may not show it yet, so its text would be out of date.
                commit(.highlighted, client: client, strict: false)
                forgetContext()
            } else {
                readContext(client)
            }
            englishCase = 0
            markEnglish(chars, client: client)
            return true
        }

        if composing {
            switch event.keyCode {
            case Key.returnKey, Key.enter:
                keys.append("⏎")
                commit(.highlighted, client: client, strict: true)
                return true
            case Key.delete where flags.contains(.shift):
                keys.append("⇧⌫")
                abandon("clear", client: client)
                return true
            case Key.delete:
                symbols.removeLast()
                keys.append("⌫")
                if composing { refresh(client) } else { abandon("backspace", client: client) }
                return true
            case Key.escape:
                keys.append("⎋")
                abandon("esc", client: client)
                return true
            case Key.tab:
                keys.append(flags.contains(.shift) ? "⇤" : "⇥")
                move(by: flags.contains(.shift) ? -1 : 1, client: client)
                return true
            case Key.down:
                keys.append("↓")
                move(by: 1, client: client)
                return true
            case Key.up:
                keys.append("↑")
                move(by: -1, client: client)
                return true
            case Key.right, Key.pageDown:
                keys.append("→")
                turnPage(by: 1, client: client)
                return true
            case Key.left, Key.pageUp:
                keys.append("←")
                turnPage(by: -1, client: client)
                return true
            default:
                break
            }
            if let digit = shiftDigits.firstIndex(of: chars) {
                keys.append(chars)
                commit(.onPage(digit), client: client, strict: true)
                return true
            }
        }

        // Keypad digits and . / - are numbers, not Zhuyin. (Arrow keys carry
        // this flag too, which is why this comes after the switch above.)
        if flags.contains(.numericPad) {
            if composing { commit(.highlighted, client: client, strict: false) }
            return passToApp(event)
        }

        if let mark = punctuation[chars] {
            if composing { commit(.highlighted, client: client, strict: false) }
            insert(mark, client: client)
            EngineClient.shared.send(["op": "commit_text", "text": mark])
            return true
        }

        if !flags.contains(.shift), let symbol = dachen[chars] {
            if !composing {
                if tones.contains(symbol) { return false }  // a lone space or 3/4/6/7
                endFlash()
                if appBehind { forgetContext() } else { readContext(client) }
                keys = []
            }
            if symbols.count >= maxSymbols {
                NSSound.beep()
                return true
            }
            symbols.append(symbol)
            keys.append(chars)
            if typed.count > peak.count {
                peak = typed
                peakShown = []
            }
            refresh(client)
            return true
        }

        if composing {  // anything else: finish the word, then let the app have the key
            commit(.highlighted, client: client, strict: false)
        }
        return passToApp(event)
    }

    /// Lets the app have the key. A deleting key is counted: the engine
    /// unlearns a commit deleted right before new input only after one, not
    /// when the app is merely slow to show it (see deletedSinceInsert).
    private func passToApp(_ event: NSEvent) -> Bool {
        if event.keyCode == Key.delete || event.keyCode == Key.forwardDelete {
            deletedSinceInsert += 1
        }
        return false
    }

    // MARK: - English

    private func isAsciiAlphanumeric(_ chars: String) -> Bool {
        chars.count == 1 && chars.first!.isASCII && (chars.first!.isLetter || chars.first!.isNumber)
    }

    /// A printable ASCII character, space included.
    private func isPrintableAscii(_ chars: String) -> Bool {
        chars.unicodeScalars.count == 1 && (0x20...0x7E).contains(chars.unicodeScalars.first!.value)
    }

    /// The forms Tab cycles an English word through: as typed, lowercase,
    /// uppercase (those that differ).
    private func englishForms(_ word: String) -> [String] {
        var forms: [String] = []
        for form in [word, word.lowercased(), word.uppercased()] where !forms.contains(form) {
            forms.append(form)
        }
        return forms
    }

    /// The English word as shown and committed: the chosen form of what was typed.
    private func englishShown(_ word: String) -> String {
        let forms = englishForms(word)
        return forms[englishCase % forms.count]
    }

    private func markEnglish(_ word: String, client: IMKTextInput) {
        english = word
        let shown = englishShown(word)
        Self.panel.hide()
        client.setMarkedText(
            NSAttributedString(
                string: shown, attributes: [.underlineStyle: NSUnderlineStyle.single.rawValue]),
            selectionRange: NSRange(location: shown.utf16.count, length: 0),
            replacementRange: NSRange(location: NSNotFound, length: 0))
    }

    private func finishEnglish(_ client: IMKTextInput) {
        guard let typed = english else { return }
        let word = englishShown(typed)
        english = nil
        englishCase = 0
        insert(word, client: client)
        EngineClient.shared.send(["op": "commit_english", "word": word].merging(contextFields()) { a, _ in a })
    }

    /// Ends whatever is being typed: the Zhuyin word or the English one.
    private func finishAll(_ client: IMKTextInput) {
        if composing { commit(.highlighted, client: client, strict: false) }
        finishEnglish(client)
    }

    // MARK: - Composition

    private func refresh(_ client: IMKTextInput) {
        let text = typed
        let marked = NSAttributedString(
            string: text,
            attributes: [.underlineStyle: NSUnderlineStyle.single.rawValue])
        client.setMarkedText(
            marked, selectionRange: NSRange(location: text.utf16.count, length: 0),
            replacementRange: NSRange(location: NSNotFound, length: 0))
        let mine = EngineClient.shared.nextGeneration()
        serial = mine
        showPanel(client)
        EngineClient.shared.request(rankRequest(text), generation: mine) { [weak self] reply in
            guard let self = self, mine == self.serial else { return }  // a newer key won
            self.accept(reply, for: text)
            self.showPanel(client)
        }
    }

    private func rankRequest(_ text: String) -> [String: Any] {
        ["op": "rank", "symbols": text].merging(contextFields()) { a, _ in a }
    }

    private func accept(_ reply: [String: Any]?, for text: String) {
        candidates = reply?["candidates"] as? [String] ?? []
        total = reply?["total"] as? Int ?? candidates.count
        lastMs = reply?["ms"] as? Double ?? 0
        rankedFor = text
        hasRanking = reply != nil
        selected = 0
        if text == peak { peakShown = Array(candidates.prefix(pageSize)) }
        status = reply == nil ? "排序服務啟動中…（Enter 送出注音）" : (candidates.isEmpty ? "沒有符合的詞" : "")
    }

    private func move(by step: Int, client: IMKTextInput) {
        guard !candidates.isEmpty else { return }
        selected = (selected + step + candidates.count) % candidates.count
        showPanel(client)
    }

    private func turnPage(by step: Int, client: IMKTextInput) {
        guard !candidates.isEmpty else { return }
        let pages = (candidates.count - 1) / pageSize + 1
        selected = (((selected / pageSize) + step + pages) % pages) * pageSize
        showPanel(client)
    }

    /// Commits a candidate of the current ranking, fetching it first (waiting
    /// at most 0.3 s) if the latest keystroke has not been answered yet; a
    /// fresh ranking resets the highlight to its first candidate.
    ///
    /// Without a ranking (the daemon is down or slow) the typed Zhuyin is
    /// inserted, so nothing typed is lost. With a ranking but no such
    /// candidate: `strict` (Enter, Shift+N: a deliberate pick) beeps and keeps
    /// composing; otherwise (leaving the word) the Zhuyin is inserted.
    private func commit(_ pick: Pick, client: IMKTextInput, strict: Bool) {
        let text = typed
        if rankedFor != text || !hasRanking {
            accept(EngineClient.shared.requestSync(rankRequest(text)), for: text)
        }
        let index: Int
        switch pick {
        case .highlighted: index = selected
        case .onPage(let n): index = (selected / pageSize) * pageSize + n
        }
        guard hasRanking, index < candidates.count else {
            if hasRanking && strict {
                NSSound.beep()
                showPanel(client)
                return
            }
            insert(text, client: client)
            EngineClient.shared.send(["op": "commit_text", "text": text])
            clear()
            return
        }
        let word = candidates[index]
        insert(word, client: client)
        let log: [String: Any] = [
            "mode": "ime", "keys": keys, "symbols": text, "rank": index + 1,
            "candidates": total, "ms": lastMs,
        ]
        EngineClient.shared.send(["op": "commit", "word": word, "log": log].merging(contextFields()) { a, _ in a })
        clear()
    }

    /// Gives up the word: logs what was typed at most and what it showed
    /// first, so the typing report can count words that never got committed.
    private func abandon(_ how: String, client: IMKTextInput) {
        let log: [String: Any] = [
            "mode": "ime", "how": how, "keys": keys, "symbols": peak, "shown": peakShown,
        ]
        EngineClient.shared.send(["op": "abandon", "log": log])
        cancel(client)
    }

    private func cancel(_ client: IMKTextInput) {
        client.setMarkedText(
            "", selectionRange: NSRange(location: 0, length: 0),
            replacementRange: NSRange(location: NSNotFound, length: 0))
        clear()
    }

    private func insert(_ text: String, client: IMKTextInput) {
        client.insertText(text, replacementRange: NSRange(location: NSNotFound, length: 0))
        deletedSinceInsert = 0
    }

    private func clear() {
        english = nil
        englishCase = 0
        symbols = []
        keys = []
        peak = ""
        peakShown = []
        candidates = []
        rankedFor = ""
        hasRanking = false
        selected = 0
        status = ""
        serial = EngineClient.shared.nextGeneration()  // drop replies still in flight
        Self.panel.hide()
    }

    // MARK: - Panel and context

    private func showPanel(_ client: IMKTextInput) {
        guard composing else {
            Self.panel.hide()
            return
        }
        // While the latest key's ranking is pending, the previous one's page
        // stays up dimmed, with nothing highlighted: a pick then takes the
        // new ranking (see commit), not that page. On a word's first key
        // there is no page yet, and the panel stays hidden.
        let fresh = rankedFor == typed
        if candidates.isEmpty && status.isEmpty { return }
        let start = (selected / pageSize) * pageSize
        let page = Array(candidates.dropFirst(start).prefix(pageSize))
        var footer = status
        if !candidates.isEmpty {
            let pages = (candidates.count - 1) / pageSize + 1
            footer = "\(start / pageSize + 1)/\(pages)"
        }
        var caret = NSRect.zero
        _ = client.attributes(forCharacterIndex: 0, lineHeightRectangle: &caret)
        Self.panel.show(
            page: page,
            selected: fresh && !candidates.isEmpty ? selected - start : nil,
            stale: !fresh, footer: footer, caret: caret)
    }

    /// Reads what surrounds the cursor as a word starts (see contextFields).
    private func readContext(_ client: IMKTextInput) {
        let range = client.selectedRange()
        context = textBeforeCursor(client)
        contextAfter = textAfterCursor(client)
        contextCut = range.location == NSNotFound ? nil : range.location > contextChars
        contextDeleted = deletedSinceInsert
    }

    /// For a word started right after we inserted text, which the app may
    /// not show yet: the engine keeps its own record instead.
    private func forgetContext() {
        context = nil
        contextAfter = nil
        contextCut = nil
        contextDeleted = 0
    }

    /// What the engine is told about the text around the cursor: before it
    /// ("context", nil when unknown), whether that was cut at 200 characters
    /// ("cut"), what follows it ("after"), and how many deleting keys the app
    /// got since our last insert ("deleted").
    private func contextFields() -> [String: Any] {
        [
            "context": context ?? NSNull(), "after": contextAfter ?? NSNull(),
            "cut": contextCut ?? NSNull(), "deleted": contextDeleted,
        ]
    }

    /// Up to contextChars characters before the cursor, "" at the start of a
    /// document, nil when the app does not say.
    private func textBeforeCursor(_ client: IMKTextInput) -> String? {
        let range = client.selectedRange()
        guard range.location != NSNotFound else { return nil }
        if range.location == 0 { return "" }
        let start = max(0, range.location - contextChars)
        let before = NSRange(location: start, length: range.location - start)
        return client.attributedSubstring(from: before)?.string
    }

    /// Up to 10 characters after the cursor, nil when the app does not say:
    /// with it the engine tells words deleted from words the cursor moved
    /// back over.
    private func textAfterCursor(_ client: IMKTextInput) -> String? {
        let range = client.selectedRange()
        guard range.location != NSNotFound else { return nil }
        let start = range.location + range.length
        let length = min(10, max(0, client.length() - start))
        if length == 0 { return "" }
        return client.attributedSubstring(from: NSRange(location: start, length: length))?.string
    }
}
