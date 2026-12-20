import AppKit
import Combine
import SwiftUI

// The floating progress panel (spec section 16): top-right of the main display while a meeting
// is processed, in the capsule panels' style. It never takes focus, the keyboard or the pointer
// outside its own frame. It only draws `MeetingProcessingController`'s status and memory line.

/// Borderless and non-activating, never key or main, just above normal windows, on every space,
/// not draggable. Its frame is exactly the card (the shadow is the window's own), so it takes no
/// click outside what it shows.
final class MeetingProgressPanel: NSPanel {
    static let width: CGFloat = 320
    static let height: CGFloat = 100
    /// The tallest the card grows for a long failure text.
    static let maxHeight: CGFloat = 200
    static let margin: CGFloat = 12
    /// The card's layout, shared with `MeetingProgressView`.
    static let padding = CGSize(width: 12, height: 9)
    static let spacing: CGFloat = 5
    static let titleHeight: CGFloat = 20
    static let barHeight: CGFloat = 4
    static let dotColumn: CGFloat = 13
    static let stageFont = NSFont.systemFont(ofSize: 12)
    static let memoryFont = NSFont.systemFont(ofSize: 10.5)

    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }

    init() {
        super.init(
            contentRect: NSRect(origin: .zero, size: Self.size(for: nil)),
            styleMask: [.borderless, .nonactivatingPanel, .fullSizeContentView],
            backing: .buffered, defer: true)
        isFloatingPanel = false
        level = NSWindow.Level(rawValue: NSWindow.Level.normal.rawValue + 1)
        hidesOnDeactivate = false
        becomesKeyOnlyIfNeeded = true
        collectionBehavior = [.canJoinAllSpaces, .stationary, .fullScreenAuxiliary, .ignoresCycle]
        isMovable = false
        isMovableByWindowBackground = false
        backgroundColor = .clear
        isOpaque = false
        hasShadow = true
        appearance = NSAppearance(named: .darkAqua)
    }

    /// The card's size from its content: 320 x 100 for a running status; a failure grows with
    /// its text (and the memory line's), up to `maxHeight`.
    static func size(for status: MeetingProcessingStatus?, memoryText: String = MemoryLine.veryTight) -> CGSize {
        let inner = width - 2 * padding.width
        let memory = textHeight(memoryText, font: memoryFont, width: inner - dotColumn, lines: 2)
        var content = padding.height * 2 + titleHeight + spacing + memory
        if case .failed(let message)? = status?.state {
            content += textHeight(message, font: stageFont, width: inner, lines: nil) + spacing
        } else {
            content += textHeight("Ag", font: stageFont, width: inner, lines: 1) + barHeight + 2 * spacing
        }
        return CGSize(width: width, height: min(maxHeight, max(height, content.rounded(.up))))
    }

    /// The height `text` takes in `font` at `width`, at most `lines` lines.
    static func textHeight(_ text: String, font: NSFont, width: CGFloat, lines: Int?) -> CGFloat {
        let line = ceil(font.ascender - font.descender + font.leading)
        let measured = ceil(
            NSAttributedString(string: text, attributes: [.font: font]).boundingRect(
                with: CGSize(width: width, height: .greatestFiniteMagnitude),
                options: [.usesLineFragmentOrigin, .usesFontLeading]
            ).height)
        return lines.map { min(measured, line * CGFloat($0)) } ?? max(measured, line)
    }

    /// The menu-bar screen's visible frame ("the main display"; `NSScreen.main` follows the key
    /// window instead).
    static func displayFrame() -> CGRect {
        (NSScreen.screens.first ?? NSScreen.main)?.visibleFrame ?? .zero
    }

    /// Top-right of `visible` (the screen's `visibleFrame`: below the menu bar, notch included,
    /// and clear of the Dock) with `margin` on both sides.
    static func frame(visible: CGRect, size: CGSize, margin: CGFloat = MeetingProgressPanel.margin) -> CGRect {
        let x = max(visible.minX, visible.maxX - margin - size.width)
        let y = max(visible.minY, visible.maxY - margin - size.height)
        return CGRect(x: x, y: y, width: size.width, height: size.height)
    }
}

enum MeetingProgressButton: Equatable {
    case pause, resume, stop, dismiss
}

/// The panel's card: title and "+N queued", the buttons, the stage line with its percentage, the
/// progress bar (indeterminate while waiting) and the memory line with its coloured dot.
struct MeetingProgressView: View {
    var status: MeetingProcessingStatus
    var memory: MemoryLine
    var engineMemory: GemmaMemory?
    var onPause: () -> Void
    var onResume: () -> Void
    var onStop: () -> Void
    var onDismiss: () -> Void

    static let green = Color(red: 0x4c / 255, green: 0xc3 / 255, blue: 0x6b / 255)
    static let amber = Color(red: 0xf0 / 255, green: 0xa8 / 255, blue: 0x30 / 255)
    static let red = Color(red: 0xff / 255, green: 0x4d / 255, blue: 0x3d / 255)
    static let mute = Color(red: 0xa8 / 255, green: 0x9c / 255, blue: 0x90 / 255)
    /// The waiting bar moves at most 4 times a second (a memory wait can last 30 minutes; each
    /// step is one linear animation, not a redraw per frame).
    static let indeterminateStep: TimeInterval = 0.25

    static func buttons(for status: MeetingProcessingStatus) -> [MeetingProgressButton] {
        switch status.state {
        case .paused: return [.resume, .stop]
        case .finished, .failed: return [.dismiss]
        case .running, .waitingForModel, .waitingForMemory, .waitingWhileDictating: return [.pause, .stop]
        }
    }

    static func dot(_ level: MemoryPressureLevel) -> Color {
        switch level {
        case .normal: return green
        case .warning: return amber
        case .critical: return red
        }
    }

    private var stageText: String { MeetingProcessingText.stage(status, memory: engineMemory) }

    private var failed: Bool {
        if case .failed = status.state { return true }
        return false
    }

    var body: some View {
        let size = MeetingProgressPanel.size(for: status, memoryText: memory.text)
        VStack(alignment: .leading, spacing: MeetingProgressPanel.spacing) {
            HStack(spacing: 6) {
                Text(status.title)
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundColor(.white)
                    .lineLimit(1)
                if status.queued > 0 {
                    Text("+\(status.queued) queued")
                        .font(.system(size: 11))
                        .foregroundColor(Self.mute)
                        .lineLimit(1)
                        .accessibilityLabel("\(status.queued) more meetings queued")
                }
                Spacer(minLength: 4)
                ForEach(Self.buttons(for: status), id: \.self) { button($0) }
            }
            .frame(height: MeetingProgressPanel.titleHeight)
            HStack(spacing: 6) {
                Text(stageText)
                    .font(.system(size: 12))
                    .foregroundColor(failed ? Self.red : MeetingPopupStyle.ghostText)
                    .lineLimit(failed ? 8 : 1)
                    .minimumScaleFactor(failed ? 1 : 0.8)
                    .fixedSize(horizontal: false, vertical: failed)
                    .accessibilityLabel("Status: \(stageText)")
                Spacer(minLength: 4)
                if let fraction = status.fraction, !failed {
                    Text("\(Int((fraction * 100).rounded()))%")
                        .font(.system(size: 12).monospacedDigit())
                        .foregroundColor(MeetingPopupStyle.ghostText)
                        .accessibilityHidden(true)
                }
            }
            if !failed { progressBar }
            memoryLine
        }
        .padding(.horizontal, MeetingProgressPanel.padding.width)
        .padding(.vertical, MeetingProgressPanel.padding.height)
        .frame(width: size.width, height: size.height, alignment: .topLeading)
        .background(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .fill(MeetingPopupStyle.surface))
        .overlay(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .strokeBorder(MeetingPopupStyle.border, lineWidth: 1))
        .environment(\.colorScheme, .dark)
    }

    /// Drawn here, not a ProgressView: the panel is never key, and AppKit greys a control in a
    /// window that is not. Indeterminate (a sliding segment) while waiting.
    @ViewBuilder private var progressBar: some View {
        let track = Color.white.opacity(0.12)
        let fill = status.state == .paused ? Self.mute : MeetingPopupStyle.record
        Group {
            if let fraction = status.fraction {
                GeometryReader { geometry in
                    ZStack(alignment: .leading) {
                        Capsule().fill(track)
                        Capsule().fill(fill).frame(width: max(4, geometry.size.width * fraction))
                    }
                }
                .accessibilityValue("\(Int((fraction * 100).rounded())) percent")
            } else {
                TimelineView(.periodic(from: .now, by: Self.indeterminateStep)) { context in
                    GeometryReader { geometry in
                        let phase = context.date.timeIntervalSinceReferenceDate.truncatingRemainder(dividingBy: 2) / 2
                        let segment = geometry.size.width * 0.3
                        ZStack(alignment: .leading) {
                            Capsule().fill(track)
                            Capsule().fill(fill.opacity(0.8)).frame(width: segment)
                                .offset(x: (geometry.size.width + segment) * phase - segment)
                                .animation(.linear(duration: Self.indeterminateStep), value: phase)
                        }
                        .clipShape(Capsule())
                    }
                }
                .accessibilityValue("waiting")
            }
        }
        .frame(height: MeetingProgressPanel.barHeight)
        .accessibilityElement()
        .accessibilityLabel("Meeting processing progress")
    }

    private var memoryLine: some View {
        HStack(alignment: .firstTextBaseline, spacing: 6) {
            Circle()
                .fill(Self.dot(memory.level))
                .frame(width: 7, height: 7)
                .alignmentGuide(.firstTextBaseline) { $0[.bottom] - 1 }
            Text(memory.text)
                .font(.system(size: 10.5))
                .foregroundColor(Self.mute)
                .lineLimit(2)
                .fixedSize(horizontal: false, vertical: true)
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(memory.text)
    }

    @ViewBuilder private func button(_ kind: MeetingProgressButton) -> some View {
        switch kind {
        case .pause:
            Button("Pause", action: onPause)
                .buttonStyle(MeetingProgressButtonStyle())
                .accessibilityLabel("Pause meeting processing and free its memory")
                .help("Stop the processing for now and unload the language model")
        case .resume:
            Button("Resume", action: onResume)
                .buttonStyle(MeetingProgressButtonStyle(primary: true))
                .accessibilityLabel("Resume meeting processing")
        case .stop:
            Button("Stop", action: onStop)
                .buttonStyle(MeetingProgressButtonStyle())
                .accessibilityLabel("Stop processing this meeting; transcribe it later from Notes")
                .help("Do it later: Notes keeps the meeting with its Transcribe button")
        case .dismiss:
            Button("Dismiss", action: onDismiss)
                .buttonStyle(MeetingProgressButtonStyle())
                .accessibilityLabel("Dismiss the meeting processing panel")
        }
    }
}

private struct MeetingProgressButtonStyle: ButtonStyle {
    var primary = false
    @State private var hover = false

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: 11.5, weight: .medium))
            .foregroundColor(primary ? .white : MeetingPopupStyle.ghostText)
            .padding(.horizontal, 8)
            .padding(.vertical, 3)
            .background(
                RoundedRectangle(cornerRadius: 7, style: .continuous)
                    .fill(
                        primary
                            ? (hover || configuration.isPressed ? MeetingPopupStyle.recordHover : MeetingPopupStyle.record)
                            : (hover || configuration.isPressed ? MeetingPopupStyle.ghostHover : Color.white.opacity(0.06))))
            .contentShape(Rectangle())
            .onHover { hover = $0 }
    }
}

/// Shows the panel while the controller has a status and hides it when it has none. Never makes
/// it key: it is ordered front without activating Phonon.
@MainActor
final class MeetingProgressPanelController {
    private let controller: MeetingProcessingController
    private let link: GemmaModelLink
    private var panel: MeetingProgressPanel?
    private var host: FirstMouseHostingView<AnyView>?
    private var watch: AnyCancellable?
    private var screens: NSObjectProtocol?

    init(controller: MeetingProcessingController, link: GemmaModelLink) {
        self.controller = controller
        self.link = link
        // a display added, removed or rearranged, or the Dock moved: place it again
        screens = NotificationCenter.default.addObserver(
            forName: NSApplication.didChangeScreenParametersNotification, object: nil, queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated { self?.place() }
        }
        watch = controller.$status.combineLatest(controller.$memory, link.$memory)
            .receive(on: DispatchQueue.main)
            .sink { [weak self] status, memory, engine in
                MainActor.assumeIsolated { self?.show(status, memory: memory, engine: engine) }
            }
    }

    private func show(_ status: MeetingProcessingStatus?, memory: MemoryLine, engine: GemmaMemory?) {
        guard let status else {
            panel?.orderOut(nil)
            return
        }
        let panel = self.panel ?? MeetingProgressPanel()
        self.panel = panel
        let view = AnyView(
            MeetingProgressView(
                status: status, memory: memory, engineMemory: engine,
                onPause: { [weak controller] in controller?.pause() },
                onResume: { [weak controller] in controller?.resume() },
                onStop: { [weak controller] in controller?.stop() },
                onDismiss: { [weak controller] in controller?.dismiss() }))
        let size = MeetingProgressPanel.size(for: status, memoryText: memory.text)
        if let host {
            host.rootView = view
        } else {
            let made = FirstMouseHostingView(rootView: view)
            panel.contentView = made
            host = made
        }
        self.size = size
        place()
        if !panel.isVisible { panel.orderFrontRegardless() }  // never makeKey: it must not take focus
    }

    private var size = MeetingProgressPanel.size(for: nil)

    private func place() {
        guard let panel else { return }
        panel.setFrame(
            MeetingProgressPanel.frame(visible: MeetingProgressPanel.displayFrame(), size: size), display: true)
        host?.frame = NSRect(origin: .zero, size: size)
    }
}
