import AppKit
import CoreGraphics
import os

/// Enter while the final correction runs: the dictation goes in as the live card shows it
/// and the correction is dropped. The tap is active (it swallows the Enter, so the app
/// below never sees a stray one before the text lands), so it exists only between `arm`
/// and `disarm`, runs on its own thread, and the main thread never waits on the window
/// server for it: an active tap sits in the path of every key press, and a first version
/// that toggled it from the main thread stalled dictation for seconds.
final class SkipCorrectionKey: @unchecked Sendable {
    private let thread = EventTapThread()
    /// Creation and teardown, off the main thread, one at a time.
    private let queue = DispatchQueue(label: "phonon.skip-correction-key")
    private let armed = OSAllocatedUnfairLock(initialState: false)
    private var tap: CFMachPort?  // queue only
    private var source: CFRunLoopSource?  // queue only
    /// Main thread only. Returns true when it took the key.
    private var handler: (@MainActor () -> Bool)?

    /// Return and the keypad Enter, with no other modifier, not held down repeating.
    static func isPlainEnter(keyCode: Int, flags: CGEventFlags, repeating: Bool) -> Bool {
        guard keyCode == 36 || keyCode == 76, !repeating else { return false }
        let others: CGEventFlags = [.maskCommand, .maskControl, .maskAlternate, .maskShift]
        return flags.intersection(others).isEmpty
    }

    @MainActor
    func arm(_ handler: @escaping @MainActor () -> Bool) {
        self.handler = handler
        armed.withLock { $0 = true }
        queue.async { [self] in
            guard tap == nil, armed.withLock({ $0 }) else { return }
            let callback: CGEventTapCallBack = { _, type, event, refcon in
                guard type == .keyDown, let refcon else { return Unmanaged.passUnretained(event) }
                let key = Unmanaged<SkipCorrectionKey>.fromOpaque(refcon).takeUnretainedValue()
                guard key.armed.withLock({ $0 }),
                    SkipCorrectionKey.isPlainEnter(
                        keyCode: Int(event.getIntegerValueField(.keyboardEventKeycode)),
                        flags: event.flags,
                        repeating: event.getIntegerValueField(.keyboardEventAutorepeat) != 0)
                else { return Unmanaged.passUnretained(event) }
                DispatchQueue.main.async {
                    MainActor.assumeIsolated { key.deliver() }
                }
                return nil
            }
            guard
                let created = CGEvent.tapCreate(
                    tap: .cgSessionEventTap, place: .headInsertEventTap, options: .defaultTap,
                    eventsOfInterest: CGEventMask(1 << CGEventType.keyDown.rawValue),
                    callback: callback, userInfo: Unmanaged.passUnretained(self).toOpaque())
            else { return }  // no Accessibility access: Enter simply does nothing special
            tap = created
            let runLoopSource = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, created, 0)!
            source = runLoopSource
            thread.add(runLoopSource)
        }
    }

    @MainActor
    func disarm() {
        handler = nil
        armed.withLock { $0 = false }
        queue.async { [self] in
            guard let created = tap, !armed.withLock({ $0 }) else { return }
            if let source { thread.remove(source) }
            CFMachPortInvalidate(created)
            tap = nil
            source = nil
        }
    }

    /// The Enter was swallowed; if nothing took it after all, it goes on to the app.
    @MainActor
    private func deliver() {
        guard let handler, handler() else {
            armed.withLock { $0 = false }  // so the repost below passes the tap
            for down in [true, false] {
                let event = CGEvent(keyboardEventSource: nil, virtualKey: 36, keyDown: down)
                event?.post(tap: .cgSessionEventTap)
            }
            return
        }
    }
}
