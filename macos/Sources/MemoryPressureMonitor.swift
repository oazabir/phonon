import Darwin
import Foundation

/// One memory reading of this Mac.
struct MemorySample: Equatable {
    var level: MemoryPressureLevel
    /// Reclaimable bytes (`MeetingCleanupMemory.availableBytes()`); nil when unreadable.
    var reclaimableBytes: UInt64?
}

/// The bar's own memory reading for the progress panel, every 2 s while the panel shows: the
/// kernel's pressure level (`kern.memorystatus_vm_pressure_level`: 1 normal, 2 warning,
/// 4 critical) and reclaimable memory. The panel uses it only while the engine has sent no
/// `memory` object in the last 4 s.
@MainActor
final class MemoryPressureMonitor {
    private(set) var latest: MemorySample
    var onSample: ((MemorySample) -> Void)?
    private let read: () -> MemorySample
    private let interval: TimeInterval
    private var timer: Timer?

    /// `interval` 0: no timer (tests call `sampleNow`).
    init(read: @escaping () -> MemorySample = MemoryPressureMonitor.readThisMac, interval: TimeInterval = 2) {
        self.read = read
        self.interval = interval
        latest = read()
    }

    /// Sample every `interval` until `stop()`; idempotent.
    func start() {
        guard timer == nil, interval > 0 else { return }
        let timer = Timer(timeInterval: interval, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.sampleNow() }
        }
        timer.tolerance = interval / 4
        RunLoop.main.add(timer, forMode: .common)
        self.timer = timer
        // a fresh reading at once, on the next turn (a sample's listener may start us again)
        DispatchQueue.main.async { [weak self] in
            MainActor.assumeIsolated { if self?.timer != nil { self?.sampleNow() } }
        }
    }

    func stop() {
        timer?.invalidate()
        timer = nil
    }

    func sampleNow() {
        latest = read()
        onSample?(latest)
    }

    /// A kernel level as the panel shows it; an unreadable or unknown one shows as normal (the
    /// engine's gate, not this line, is what fails closed).
    nonisolated static func level(_ raw: Int32?) -> MemoryPressureLevel {
        switch raw {
        case 4?: return .critical
        case 2?: return .warning
        default: return .normal
        }
    }

    nonisolated static func pressureLevel() -> Int32? {
        var value: Int32 = 0
        var size = MemoryLayout<Int32>.size
        guard sysctlbyname("kern.memorystatus_vm_pressure_level", &value, &size, nil, 0) == 0 else { return nil }
        return value
    }

    nonisolated static func readThisMac() -> MemorySample {
        MemorySample(level: level(pressureLevel()), reclaimableBytes: MeetingCleanupMemory.availableBytes())
    }
}
