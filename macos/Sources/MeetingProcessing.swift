import Combine
import Foundation

// The floating progress indicator's state (spec section 16): what the panel shows while a meeting
// is transcribed, cleaned up or searched for action items, and its Pause, Resume, Stop and
// Dismiss. The status and the memory line are pure functions of the three queues' job tables,
// the engine's Gemma state and `memory` object, its dictation holds and a memory sample, so the
// panel (MeetingProgressPanel.swift) only draws them.

enum MeetingProcessingStage: Equatable {
    case transcribing, cleaning, findingActions

    fileprivate var order: Int {
        switch self {
        case .transcribing: return 0
        case .cleaning: return 1
        case .findingActions: return 2
        }
    }
}

enum MeetingProcessingState: Equatable {
    case running, waitingForModel, waitingForMemory, waitingWhileDictating, paused, finished
    case failed(String)

    /// Work is under way or waiting (not finished, failed or gone).
    var isLive: Bool {
        switch self {
        case .running, .waitingForModel, .waitingForMemory, .waitingWhileDictating, .paused: return true
        case .finished, .failed: return false
        }
    }
}

struct MeetingProcessingStatus: Equatable {
    var meetingID: String
    var title: String
    var stage: MeetingProcessingStage
    var state: MeetingProcessingState
    /// 0...1; nil while waiting (the bar is indeterminate).
    var fraction: Double?
    /// The other meetings with unfinished work.
    var queued: Int
}

enum MemoryPressureLevel: Equatable {
    case normal, warning, critical
}

/// The panel's memory sentence and its dot's colour (green, amber, red by `level`).
struct MemoryLine: Equatable {
    var level: MemoryPressureLevel
    var text: String
    /// Regular work (dictation, other apps) may slow down.
    var slowdown: Bool

    // The sentences of spec section 16, verbatim.
    static let fine = "Memory is fine. No slowdown expected."
    static let fineNotLoaded = "Memory is fine. No slowdown from this."
    static let tight = "Memory is getting tight. Other apps may feel slower. Pause to free memory."
    static let veryTight = "Memory is very tight. Expect slowdowns. Pause or stop to free memory."
    /// Paused: the language model is already unloaded, so pausing again frees nothing; the
    /// pressure comes from other apps and this job adds none.
    static let tightPaused = "Memory is getting tight. This is paused and holds none."
    static let veryTightPaused = "Memory is very tight. This is paused and holds none."

    /// `modelLoaded`: the job's model sits in memory now (a running Gemma job, or the English
    /// cleanup's adapter); false while paused or waiting and for the English transcript, which
    /// runs on the dictation model. `waitingToLoad`: a job waits for memory to load its model.
    /// Reclaimable memory under the bar counts as critical: once the model is loaded its memory
    /// is already taken, so the bar is the RAM hard floor (1.0 GB, the least a job runs with);
    /// only while waiting to load is it the load need (3.6 GB).
    static func make(
        level: MemoryPressureLevel, reclaimableBytes: UInt64?, modelLoaded: Bool,
        waitingToLoad: Bool = false, paused: Bool = false,
        needBytes: UInt64 = GemmaMemory.defaultNeedBytes,
        floorBytes: UInt64 = GemmaMemory.hardFloorBytes
    ) -> MemoryLine {
        let bar: UInt64? = modelLoaded ? floorBytes : (waitingToLoad ? needBytes : nil)
        let short = bar.map { bar in reclaimableBytes.map { $0 < bar } ?? false } ?? false
        switch level {
        case .critical:
            return MemoryLine(
                level: .critical, text: paused ? veryTightPaused : veryTight, slowdown: !paused)
        case _ where short:
            return MemoryLine(level: .critical, text: veryTight, slowdown: true)
        case .warning:
            return MemoryLine(
                level: .warning, text: paused ? tightPaused : tight, slowdown: !paused)
        case .normal:
            return MemoryLine(level: .normal, text: modelLoaded ? fine : fineNotLoaded, slowdown: false)
        }
    }
}

/// The engine's `memory` object in its `gemma` status (sent at every gate check and every 2 s
/// while a Gemma job waits or runs; absent while the host is idle).
struct GemmaMemory: Equatable {
    nonisolated static let defaultNeedBytes: UInt64 = 3_600_000_000
    /// The engine's `RAM_HARD_FLOOR_BYTES`: the least reclaimable RAM a job runs with.
    nonisolated static let hardFloorBytes: UInt64 = 1_000_000_000

    /// nil: the engine could not read it.
    var level: MemoryPressureLevel?
    var reclaimableBytes: UInt64?
    var swapFreeBytes: UInt64?
    var diskFreeBytes: UInt64?
    var needBytes: UInt64
    /// The memory gate would start a job now.
    var ok: Bool
    var reason: String?

    /// What the panel says the Mac has: reclaimable RAM plus the free swap that exists now. The
    /// engine also counts swap macOS can still grow on the boot disk (`effective_swap`, from
    /// `disk_free_bytes`); the panel leaves that out and says the smaller, certain figure.
    var haveBytes: UInt64? {
        reclaimableBytes.map { $0.addingReportingOverflow(swapFreeBytes ?? 0).partialValue }
    }

    nonisolated static func parseLevel(_ name: String?) -> MemoryPressureLevel? {
        switch name {
        case "normal": return .normal
        case "warning": return .warning
        case "critical": return .critical
        default: return nil
        }
    }

    /// The `memory` value of a `gemma` event; nil when there is none (or it is null).
    nonisolated static func parse(_ value: Any?) -> GemmaMemory? {
        guard let object = value as? [String: Any], let ok = object["ok"] as? Bool else { return nil }
        func bytes(_ key: String) -> UInt64? { (object[key] as? NSNumber)?.uint64Value }
        return GemmaMemory(
            level: parseLevel(object["level"] as? String), reclaimableBytes: bytes("reclaimable_bytes"),
            swapFreeBytes: bytes("swap_free_bytes"), diskFreeBytes: bytes("disk_free_bytes"),
            needBytes: bytes("need_bytes") ?? defaultNeedBytes, ok: ok, reason: object["reason"] as? String)
    }
}

/// The fixed texts of the panel.
enum MeetingProcessingText {
    /// The user-stopped marker: the `error` of a meeting's progress file after Stop, so nothing
    /// restarts it at launch; Notes shows it with the Transcribe button.
    static let stopped = "Stopped. Transcribe again to continue."
    /// The same marker for a stopped cleanup and a stopped action-item job.
    static let cleanupStopped = "Stopped. Clean up to continue."
    static let actionsStopped = "Stopped. Find action items to continue."
    /// The engine's answer to a job a `gemma_release` cut short (engine `RELEASED`).
    static let released = "meeting model released"
    static let defaultTitle = "Note taker"

    /// The stage line: what the meeting is doing, or what it waits for.
    static func stage(_ status: MeetingProcessingStatus, memory: GemmaMemory?) -> String {
        switch status.state {
        case .running:
            switch status.stage {
            case .transcribing: return "Transcribing"
            case .cleaning: return "Cleaning up"
            case .findingActions: return "Finding action items"
            }
        case .waitingForModel: return "Waiting for the language model"
        case .waitingForMemory:
            guard let memory, !memory.ok, let have = memory.haveBytes else { return "Waiting for memory" }
            return String(
                format: "Waiting for memory: needs about %.1f GB, has about %.1f GB", Double(memory.needBytes) / 1e9,
                Double(have) / 1e9)
        case .waitingWhileDictating: return "Waiting while you dictate"
        case .paused: return "Paused"
        case .finished: return "Done"
        case .failed(let message): return message
        }
    }
}

/// What the panel needs to know of a meeting.
struct MeetingProcessingMeeting: Equatable {
    /// The meeting's app name, else "Note taker".
    var title: String
    /// Its transcript and cleanup run on Gemma (any language but English).
    var usesGemma: Bool
}

struct MeetingProcessingInputs {
    var transcription: [String: MeetingTranscriptionJob] = [:]
    var cleanup: [String: MeetingCleanupJob] = [:]
    var actions: [String: MeetingActionsJob] = [:]
    var gemma: GemmaState = .unknown
    var gemmaMessage = ""
    var memory: GemmaMemory?
    /// The engine's `dictation` quiet flag (false: a dictation hold is up).
    var dictationQuiet = true
    var paused = false
    var describe: (String) -> MeetingProcessingMeeting = { _ in
        MeetingProcessingMeeting(title: MeetingProcessingText.defaultTitle, usesGemma: false)
    }
}

/// The status from the job tables (pure).
enum MeetingProcessingStatusBuilder {
    struct Entry: Equatable {
        var id: String
        var stage: MeetingProcessingStage
        var running: Bool
        var fraction: Double?
        /// The transcriber parked it for the model (`.waitingForModel`).
        var parked: Bool
    }

    /// Every meeting with unfinished work, at its earliest unfinished stage (a failed job is
    /// finished work: Notes shows it).
    static func entries(_ inputs: MeetingProcessingInputs) -> [Entry] {
        let ids = Set(inputs.transcription.keys).union(inputs.cleanup.keys).union(inputs.actions.keys)
        return ids.sorted().compactMap { id in
            switch inputs.transcription[id] {
            case .queued?: return Entry(id: id, stage: .transcribing, running: false, fraction: nil, parked: false)
            case .waitingForModel?:
                return Entry(id: id, stage: .transcribing, running: false, fraction: nil, parked: true)
            case .running(let fraction)?:
                return Entry(id: id, stage: .transcribing, running: true, fraction: fraction, parked: false)
            case .failed?, nil: break
            }
            switch inputs.cleanup[id] {
            case .queued?: return Entry(id: id, stage: .cleaning, running: false, fraction: nil, parked: false)
            case .running(let fraction, _)?:
                return Entry(id: id, stage: .cleaning, running: true, fraction: fraction, parked: false)
            case .failed?, nil: break
            }
            switch inputs.actions[id] {
            case .queued?: return Entry(id: id, stage: .findingActions, running: false, fraction: nil, parked: false)
            case .running(let fraction)?:
                return Entry(id: id, stage: .findingActions, running: true, fraction: fraction, parked: false)
            case .failed?, nil: return nil
            }
        }
    }

    /// A model state nothing comes of by itself: not installed, failed, not known yet, or a Mac
    /// too small. A meeting waiting only on it is not progressing, so the panel leaves it to
    /// Notes (its waiting row has the Download button); `loading` and `downloading` show.
    static func modelIsDormant(_ state: GemmaState) -> Bool {
        switch state {
        case .absent, .error, .unknown, .tooSmall: return true
        case .downloading, .loading, .ready: return false
        }
    }

    /// The active meeting (a running job first, by meeting id, else the oldest waiting one) and
    /// what it is doing; nil when no meeting has unfinished work, or when every one only waits
    /// for a dormant model (`modelIsDormant`).
    static func status(_ inputs: MeetingProcessingInputs) -> MeetingProcessingStatus? {
        let modelUsable = inputs.gemma == .ready || inputs.gemma == .loading
        let all = entries(inputs).filter { entry in
            let gemmaStage = entry.stage == .findingActions || inputs.describe(entry.id).usesGemma
            let waitsForModel = entry.parked || (gemmaStage && !modelUsable)
            return !(waitsForModel && !entry.running && modelIsDormant(inputs.gemma))
        }
        guard let active = all.first(where: \.running) ?? all.first else { return nil }
        let meeting = inputs.describe(active.id)
        let gemmaStage = active.stage == .findingActions || meeting.usesGemma
        let state: MeetingProcessingState
        let memoryBlocked =
            inputs.memory?.ok == false
            || (inputs.gemma == .loading && inputs.gemmaMessage == GemmaModelLink.waitingForMemory)
        if inputs.paused {
            state = .paused
        } else if active.parked || (gemmaStage && !modelUsable) {
            state = .waitingForModel
        } else if gemmaStage && memoryBlocked {
            state = .waitingForMemory
        } else if !inputs.dictationQuiet {
            state = .waitingWhileDictating
        } else {
            state = .running
        }
        let fraction = state == .running || state == .paused ? active.fraction : nil
        return MeetingProcessingStatus(
            meetingID: active.id, title: meeting.title, stage: active.stage, state: state,
            fraction: fraction.map { min(max($0, 0), 1) }, queued: all.count - 1)
    }
}

/// Aggregates the transcriber, the cleaner, the action step and the engine's state into the
/// panel's status and memory line, and carries out its buttons. Pause stops all three queues
/// (nothing new is sent) and releases the Gemma model if it is in use; the item a release cuts
/// short comes back "released" and is put back by its queue while it is paused. Resume lets
/// them go on from their cursors. Stop ends the active meeting's processing for now (the
/// progress files keep the user-stopped marker). The status hides 4 s after "Done"; a failure
/// stays until dismissed.
@MainActor
final class MeetingProcessingController: ObservableObject {
    @Published private(set) var status: MeetingProcessingStatus?
    @Published private(set) var memory: MemoryLine
    private(set) var isPaused = false
    /// A meeting was stopped (Notes reloads to show its marker).
    var onStopped: ((String) -> Void)?

    /// How long "Done" stays.
    static let hideAfter: TimeInterval = 4
    /// The engine's `memory` object counts this long; after that the bar's own sample does.
    static let engineMemoryFresh: TimeInterval = 4

    private let transcriber: MeetingTranscriber
    private let cleaner: MeetingCleaner
    private let actions: MeetingActions
    private let link: GemmaModelLink
    private let monitor: MemoryPressureMonitor
    private let describe: (String) -> MeetingProcessingMeeting
    private let now: () -> Date
    private let after: (TimeInterval, @escaping @MainActor () -> Void) -> Void
    private var dictationQuiet = true
    private var described: [String: MeetingProcessingMeeting] = [:]
    /// Failed jobs already seen ("stage:id"), so each failure is noticed once.
    private var failedKeys: Set<String> = []
    /// The newest failure of each meeting still in the pipeline.
    private var failures: [String: (stage: MeetingProcessingStage, message: String)] = [:]
    /// The last live status: when its meeting has no work left, it becomes "Done" or its failure.
    private var lastLive: MeetingProcessingStatus?
    /// Meetings the user stopped: they end with no "Done".
    private var stopped: Set<String> = []
    /// A failure shown until dismissed, even while other meetings go on.
    private var heldFailure: MeetingProcessingStatus?
    private var settleScheduled = false
    private var hideGeneration = 0

    init(
        transcriber: MeetingTranscriber, cleaner: MeetingCleaner, actions: MeetingActions, link: GemmaModelLink,
        monitor: MemoryPressureMonitor, describe: @escaping (String) -> MeetingProcessingMeeting,
        now: @escaping () -> Date = Date.init,
        after: @escaping (TimeInterval, @escaping @MainActor () -> Void) -> Void = { delay, work in
            DispatchQueue.main.asyncAfter(deadline: .now() + delay) { MainActor.assumeIsolated { work() } }
        }
    ) {
        self.transcriber = transcriber
        self.cleaner = cleaner
        self.actions = actions
        self.link = link
        self.monitor = monitor
        self.describe = describe
        self.now = now
        self.after = after
        memory = MemoryLine.make(
            level: monitor.latest.level, reclaimableBytes: monitor.latest.reclaimableBytes, modelLoaded: false)
        monitor.onSample = { [weak self] _ in self?.updateMemory() }
    }

    /// The app's meetings: the title from metadata.json's app name, Gemma by its language.
    nonisolated static func describe(meetings: URL) -> (String) -> MeetingProcessingMeeting {
        { id in
            let folder = meetings.appendingPathComponent(id, isDirectory: true)
            let metadata = (try? Data(contentsOf: folder.appendingPathComponent("metadata.json")))
                .flatMap { try? JSONDecoder().decode(MeetingMetadata.self, from: $0) }
            let name = metadata?.appName?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            return MeetingProcessingMeeting(
                title: name.isEmpty ? MeetingProcessingText.defaultTitle : name,
                usesGemma: (metadata?.effectiveLanguage ?? MeetingLanguages.defaultCode) != MeetingLanguages.defaultCode)
        }
    }

    /// The engine's `{"type":"dictation","quiet":..}`.
    func setDictationQuiet(_ quiet: Bool) {
        dictationQuiet = quiet
        refresh()
    }

    private func meeting(_ id: String) -> MeetingProcessingMeeting {
        if let known = described[id] { return known }
        let found = describe(id)
        described[id] = found
        return found
    }

    private func inputs() -> MeetingProcessingInputs {
        MeetingProcessingInputs(
            transcription: transcriber.jobs, cleanup: cleaner.jobs, actions: actions.jobs, gemma: link.state,
            gemmaMessage: link.message, memory: link.memory, dictationQuiet: dictationQuiet, paused: isPaused,
            describe: { [unowned self] in self.meeting($0) })
    }

    /// Recompute from the job tables and the engine's state: called whenever any of them changes.
    ///
    /// When the shown meeting leaves every table, its end ("Done", its failure, or nothing after
    /// Stop) is decided on the next main-actor turn (`settle`), not now: a stage clears its job
    /// before it hands the meeting to the next one, and in that gap the meeting only seems done.
    func refresh() {
        noteFailures()
        let current = inputs()
        let entries = MeetingProcessingStatusBuilder.entries(current)
        // the pipeline went on past a failed stage (a failed cleanup hands the raw transcript to
        // the action step): that failure is not the meeting's end
        for entry in entries {
            if let failure = failures[entry.id], failure.stage.order < entry.stage.order {
                failures[entry.id] = nil
            }
        }
        let ids = Set(entries.map(\.id))
        described = described.filter { ids.contains($0.key) }
        if let last = lastLive, !ids.contains(last.meetingID) {
            scheduleSettle()
        } else {
            show(MeetingProcessingStatusBuilder.status(current), others: entries.count)
        }
        failures = failures.filter { ids.contains($0.key) || $0.key == lastLive?.meetingID }
        updateMemory()
        syncMonitor()
    }

    /// The live status, unless a failure is held (then only its "+N queued" follows).
    private func show(_ live: MeetingProcessingStatus?, others: Int) {
        if var held = heldFailure {
            held.queued = others
            if status != held { status = held }
            if let live { lastLive = live }
            return
        }
        guard let live else {
            // "Done" stays until its timer, nothing stays nothing; a live line whose meeting now
            // only waits for a dormant model goes (Notes shows it waiting)
            if status?.state.isLive == true {
                status = nil
                lastLive = nil
            }
            return
        }
        if status.map({ !$0.state.isLive }) ?? false { hideGeneration += 1 }
        lastLive = live
        if status != live { status = live }
    }

    private func scheduleSettle() {
        guard !settleScheduled else { return }
        settleScheduled = true
        Task { @MainActor [weak self] in self?.settle() }
    }

    /// The shown meeting left every table and stayed out: it ended. Stopped: nothing; failed:
    /// the failure stays until dismissed; else "Done" when nothing else runs (hidden after 4 s).
    /// With no work left at all a pause has nothing to hold and ends.
    private func settle() {
        settleScheduled = false
        noteFailures()
        let current = inputs()
        let entries = MeetingProcessingStatusBuilder.entries(current)
        let live = MeetingProcessingStatusBuilder.status(current)
        if let last = lastLive, !entries.contains(where: { $0.id == last.meetingID }) {
            lastLive = nil
            if stopped.remove(last.meetingID) != nil {
                if heldFailure == nil, live == nil { status = nil }
            } else if let failure = failures.removeValue(forKey: last.meetingID) {
                heldFailure = MeetingProcessingStatus(
                    meetingID: last.meetingID, title: last.title, stage: failure.stage,
                    state: .failed(failure.message), fraction: nil, queued: entries.count)
                hideGeneration += 1
            } else if live == nil, heldFailure == nil {
                status = MeetingProcessingStatus(
                    meetingID: last.meetingID, title: last.title, stage: last.stage, state: .finished, fraction: 1,
                    queued: 0)
                scheduleHide()
            }
        }
        if live == nil { setQueuesPaused(false) }
        show(live, others: entries.count)
        failures = failures.filter { id, _ in entries.contains { $0.id == id } }
        updateMemory()
        syncMonitor()
    }

    private func noteFailures() {
        var keys = Set<String>()
        func note(_ id: String, _ stage: MeetingProcessingStage, _ message: String) {
            let key = "\(stage.order):\(id)"
            keys.insert(key)
            if !failedKeys.contains(key) { failures[id] = (stage, message) }
        }
        for (id, job) in transcriber.jobs { if case .failed(let message) = job { note(id, .transcribing, message) } }
        for (id, job) in cleaner.jobs { if case .failed(let message) = job { note(id, .cleaning, message) } }
        for (id, job) in actions.jobs { if case .failed(let message) = job { note(id, .findingActions, message) } }
        failedKeys = keys
    }

    private func scheduleHide() {
        hideGeneration += 1
        let generation = hideGeneration
        after(Self.hideAfter) { [weak self] in
            guard let self, self.hideGeneration == generation, self.status?.state == .finished else { return }
            self.status = nil
            self.updateMemory()
            self.syncMonitor()
        }
    }

    /// The memory line: the engine's reading while it is fresh, else the bar's own sample.
    private func updateMemory() {
        let level: MemoryPressureLevel
        let reclaimable: UInt64?
        if let engine = link.memory, let at = link.memoryAt, now().timeIntervalSince(at) < Self.engineMemoryFresh {
            level = engine.level ?? .normal
            reclaimable = engine.reclaimableBytes
        } else {
            level = monitor.latest.level
            reclaimable = monitor.latest.reclaimableBytes
        }
        let line = MemoryLine.make(
            level: level, reclaimableBytes: reclaimable, modelLoaded: modelLoaded,
            waitingToLoad: status?.state == .waitingForMemory, paused: status?.state == .paused)
        if line != memory { memory = line }
    }

    /// The bar's own sampling runs only while the panel shows.
    private func syncMonitor() {
        if status == nil { monitor.stop() } else { monitor.start() }
    }

    /// The active job's model is in memory now: a running Gemma job, or a running cleanup or
    /// action step (the English cleanup's adapter is a model too). Never the dictation model.
    private var modelLoaded: Bool {
        guard let status, status.state == .running else { return false }
        return status.stage != .transcribing || meeting(status.meetingID).usesGemma
    }

    /// Gemma has work in the engine or its server is starting: a release frees something.
    private func gemmaInUse(except excluded: String? = nil) -> Bool {
        func gemma(_ id: String) -> Bool { id != excluded && meeting(id).usesGemma }
        let transcribing = transcriber.jobs.contains { id, job in
            if case .running = job { return gemma(id) }
            return false
        }
        let cleaning = cleaner.jobs.contains { id, job in
            if case .running = job { return gemma(id) }
            return false
        }
        let finding = actions.jobs.contains { id, job in
            if case .running = job { return id != excluded }
            return false
        }
        return transcribing || cleaning || finding
    }

    private func setQueuesPaused(_ paused: Bool) {
        isPaused = paused
        transcriber.isPaused = paused
        cleaner.isPaused = paused
        actions.isPaused = paused
    }

    /// Stop sending work and unload the Gemma model (if it is in use). Nothing when nothing runs.
    func pause() {
        guard let status, status.state.isLive, !isPaused else { return }
        let release = gemmaInUse() || link.memory != nil || link.state == .loading
        setQueuesPaused(true)
        if release {
            link.release()
            // what each queue has in flight comes back "released": a put-back, even after Resume
            transcriber.releaseSent()
            cleaner.releaseSent()
            actions.releaseSent()
        }
        NSLog("phonon meeting processing: paused \(status.meetingID)\(release ? ", model released" : "")")
        refresh()
    }

    /// Go on from the saved cursors; the first Gemma request loads the model again.
    func resume() {
        guard isPaused else { return }
        setQueuesPaused(false)
        NSLog("phonon meeting processing: resumed")
        refresh()
    }

    /// "Do it later": the active meeting's remaining work is cancelled and marked stopped, so it
    /// does not restart at launch; Notes offers Transcribe (or Clean up) from its cursor.
    func stop() {
        guard let status, status.state.isLive else { return }
        let id = status.meetingID
        // Before anything else is sent: the next meeting's first request must come after the
        // release, or the release would cut it short. Not while another meeting's Gemma request
        // runs (it would come back "released" outside a pause and fail), nor when Pause already
        // released the model.
        if !isPaused, gemmaInUse(), !gemmaInUse(except: id) { link.release() }
        stopped.insert(id)
        transcriber.stop(meetingID: id)
        cleaner.stop(meetingID: id)
        actions.stop(meetingID: id)
        NSLog("phonon meeting processing: stopped \(id)")
        // A stop hands nothing on: its end is known now.
        settle()
        onStopped?(id)
    }

    /// Hide "Done" or a failure now.
    func dismiss() {
        guard let status, !status.state.isLive else { return }
        hideGeneration += 1
        heldFailure = nil
        self.status = nil
        // the next meeting's status, if any is going on
        refresh()
    }
}
