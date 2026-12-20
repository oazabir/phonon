import Foundation

/// Cleans finished meeting transcripts one at a time in the background (MeetingCleanup.swift):
/// chunk, clean each chunk on the CPU runtime, check it, save progress after every chunk, and
/// write transcript.cleaned.json at the end. Dictation goes first: the runtime is paused
/// (SIGSTOP) whenever the engine says a dictation is under way (`{"type":"dictation"}`, its
/// meeting holds) or the engine is not up, and no chunk starts until it is quiet again. The
/// runtime process lives only while a meeting is being cleaned. Logs carry meeting ids, counts
/// and timings only, never what was said.
///
/// By the meeting's language (metadata.json): English meetings keep the adapter runtime, its
/// prompt, checks and memory gate exactly as before; any other language is cleaned by Gemma
/// in the engine (EngineLlmRuntime, the Gemma prompt and GemmaCleanupValidator). The engine
/// owns Gemma's memory gate and dictation holds, so neither the adapter's memory gate nor the
/// dictation pause applies to it; a Gemma meeting waits (queued) while the model is not ready.
@MainActor
final class MeetingCleaner {
    struct Environment {
        /// Whether cleanup can run on this Mac at all: the adapter installed or downloadable.
        var available: () -> Bool
        var physicalMemory: () -> UInt64 = { ProcessInfo.processInfo.physicalMemory }
        var availableMemory: () -> UInt64? = { MeetingCleanupMemory.availableBytes() }
        /// Downloads what is missing (runtime, adapter), finds the base model, and returns a
        /// runtime that is not started yet, plus the adapter's sha256 for the cleaned file.
        var makeRuntime: () async throws -> (runtime: MeetingCleanupRuntime, adapterSHA256: String)
        /// The engine's Gemma runtime for meetings in other languages (one instance for the
        /// app); nil: they are not cleaned.
        var gemmaRuntime: (() -> MeetingCleanupRuntime)? = nil
        /// The Gemma model is installed (`GemmaModelLink.state == .ready`).
        var gemmaReady: () -> Bool = { false }
    }

    var onJobsChanged: (([String: MeetingCleanupJob]) -> Void)?
    /// A meeting's transcript.cleaned.json is written.
    var onFinished: ((String) -> Void)?
    /// A meeting's cleanup stopped without transcript.cleaned.json.
    var onFailed: ((String) -> Void)?
    /// Where a meeting's transcript files are (a check can point elsewhere).
    var outputDirectory: (URL) -> URL = { $0 }

    private(set) var jobs: [String: MeetingCleanupJob] = [:] {
        didSet { if jobs != oldValue { onJobsChanged?(jobs) } }
    }
    private let environment: Environment
    private var waiting: [URL] = []
    /// Gemma meetings waiting for the model; `gemmaStateChanged()` lines them up again.
    private var parked: [URL] = []
    private var currentID: String?
    private var currentDirectory: URL?
    /// The running meeting's language code.
    private var currentLanguage = MeetingLanguages.defaultCode
    /// The engine's last refusal in the running Gemma meeting (its own words).
    private var lastEngineError: String?
    /// An engine answer no retry can change (`isTerminalEngineError`): the meeting fails with it
    /// at once, with no second try and no remaining chunks.
    private var terminalEngineError: String?

    /// The engine's errors that say the model cannot run for this meeting now (its memory wait
    /// timed out, it is not installed, this Mac is too small, the host has no data root): each
    /// try waits up to the engine's 30-minute memory wait, so asking again per chunk could keep
    /// a meeting waiting for hours.
    nonisolated static func isTerminalEngineError(_ message: String) -> Bool {
        [
            "Not enough free memory and swap", "not installed", "Needs a Mac with 16 GB", "too_small",
            "The meeting model is unavailable",
        ].contains { message.contains($0) }
    }
    private var task: Task<Void, Never>?
    private var runtime: MeetingCleanupRuntime?
    private var dictationQuiet = false
    private var engineReady = false
    private var gateWaiters: [CheckedContinuation<Void, Never>] = []

    init(environment: Environment) {
        self.environment = environment
    }

    var isIdle: Bool { currentID == nil && waiting.isEmpty && parked.isEmpty }
    var isAvailable: Bool { environment.available() }
    private var currentUsesGemma: Bool { currentLanguage != MeetingLanguages.defaultCode }
    /// A Gemma meeting needs only the engine and the model: the engine holds its requests during
    /// a dictation itself. Nothing runs while the user paused the processing.
    private var runnable: Bool {
        guard !isPaused else { return false }
        return currentUsesGemma ? engineReady && environment.gemmaReady() : dictationQuiet && engineReady
    }

    /// The user paused the processing (the progress panel): no chunk starts (the adapter runtime
    /// is SIGSTOPped as during a dictation), and a Gemma chunk that comes back "released" is
    /// asked again at Resume, counting as no failure.
    var isPaused = false {
        didSet {
            guard isPaused != oldValue else { return }
            applyGate()
            if !isPaused { startNext() }
        }
    }
    /// Gemma requests in flight, and whether Pause's `gemma_release` came while one was.
    private var gemmaAsking = 0
    private var releasePending = false

    /// Pause sent `gemma_release`: a Gemma chunk in flight will come back "released".
    func releaseSent() {
        if gemmaAsking > 0 { releasePending = true }
    }

    /// Stop: the meeting's cleanup is cancelled for now, with nothing handed on to the action
    /// step. Its progress file keeps the chunks done and gets the user-stopped marker, so
    /// `resumePending` leaves it; the Notes button cleans it again from there.
    func stop(meetingID id: String) {
        if currentID == id {
            releasePending = false
            task?.cancel()
            task = nil
            runtime?.setPaused(false)
            runtime?.stop()
            runtime = nil
            if let directory = currentDirectory { markStopped(directory) }
            NSLog("phonon meeting cleanup: \(id) stopped by the user")
            currentID = nil
            currentDirectory = nil
            jobs[id] = nil
            releaseWaiters()  // the cancelled task leaves its gate
            startNext()
            return
        }
        let lined = (waiting + parked).first { $0.lastPathComponent == id }
        waiting.removeAll { $0.lastPathComponent == id }
        parked.removeAll { $0.lastPathComponent == id }
        guard let directory = lined else { return }
        markStopped(directory)
        jobs[id] = nil
    }

    private func markStopped(_ directory: URL) {
        let output = outputDirectory(directory)
        var progress = MeetingCleanupProgress.load(from: output) ?? MeetingCleanupProgress()
        progress.error = MeetingProcessingText.cleanupStopped
        try? progress.save(to: output)
    }

    /// Whether a meeting in `language` can be cleaned on this Mac.
    private func available(language: String) -> Bool {
        guard language != MeetingLanguages.defaultCode else { return isAvailable }
        return environment.gemmaRuntime != nil
            && environment.physicalMemory() >= MeetingLanguages.gemmaMinimumMemory
    }

    /// The meeting's language from its metadata.json; English when there is none (a meeting from
    /// before languages, or a check without metadata).
    nonisolated static func language(of directory: URL) -> String {
        guard
            let data = try? Data(contentsOf: directory.appendingPathComponent("metadata.json")),
            let metadata = try? JSONDecoder().decode(MeetingMetadata.self, from: data)
        else { return MeetingLanguages.defaultCode }
        return metadata.effectiveLanguage
    }

    /// Clean the meeting in `directory` (its transcript was just written, the Notes button,
    /// or a resume), from its progress file when there is one. False when it will not be
    /// cleaned (cleanup unavailable for its language, no turns, or already cleaned): what comes
    /// after cleanup goes on without it.
    @discardableResult
    func enqueue(directory: URL) -> Bool {
        let id = directory.lastPathComponent
        if currentID == id || waiting.contains(where: { $0.lastPathComponent == id }) { return true }
        guard available(language: Self.language(of: directory)) else { return false }
        parked.removeAll { $0.lastPathComponent == id }
        let output = outputDirectory(directory)
        guard let transcript = MeetingTranscript.load(from: output), !transcript.turns.isEmpty else { return false }
        if let cleaned = CleanedTranscript.load(from: output), cleaned.matches(transcript) { return false }
        // a quit from here on resumes at the next launch
        var progress = MeetingCleanupProgress.load(from: output) ?? MeetingCleanupProgress()
        progress.error = nil
        try? progress.save(to: output)
        waiting.append(directory)
        jobs[id] = .queued
        startNext()
        return true
    }

    /// Meetings whose cleanup a quit or crash interrupted (a progress file without an error).
    func resumePending(in root: URL, fileManager: FileManager = .default) {
        let folders =
            (try? fileManager.contentsOfDirectory(
                at: root, includingPropertiesForKeys: [.isDirectoryKey], options: [.skipsHiddenFiles])) ?? []
        for folder in folders.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
            guard MeetingNote.isMeetingDirectory(folder, fileManager: fileManager) else { continue }
            let output = outputDirectory(folder)
            guard let progress = MeetingCleanupProgress.load(from: output), progress.error == nil else { continue }
            enqueue(directory: folder)
        }
    }

    /// The engine's `{"type":"dictation","quiet":..}`.
    func setDictationQuiet(_ quiet: Bool) {
        dictationQuiet = quiet
        applyGate()
    }

    /// The engine is up (`ready`) or gone; while it is gone nothing tells us about dictation,
    /// so cleanup holds. A new engine sends its dictation state at its first poll.
    func setEngineReady(_ ready: Bool) {
        engineReady = ready
        if !ready { dictationQuiet = false }
        applyGate()
    }

    /// The Gemma model's state changed: parked meetings go back in line once it is ready, and a
    /// running Gemma meeting's next chunk may go (or must wait).
    func gemmaStateChanged() {
        if !parked.isEmpty, environment.gemmaReady() {
            waiting = parked + waiting
            parked = []
        }
        applyGate()
        startNext()
    }

    /// The app is quitting: stop the runtime; the progress file resumes it at the next launch.
    func shutdown() {
        task?.cancel()
        task = nil
        runtime?.setPaused(false)
        runtime?.stop()
        runtime = nil
        waiting.removeAll()
        parked.removeAll()
        currentID = nil
        releaseWaiters()
    }

    private func applyGate() {
        runtime?.setPaused(!runnable)
        if let id = currentID, case .running(let fraction, _) = jobs[id] {
            jobs[id] = .running(fraction, paused: !runnable)
        }
        if runnable { releaseWaiters() }
    }

    private func releaseWaiters() {
        let waiters = gateWaiters
        gateWaiters.removeAll()
        for waiter in waiters { waiter.resume() }
    }

    /// Returns once no dictation is under way (or the task is cancelled).
    private func gate() async {
        while !runnable && !Task.isCancelled {
            await withCheckedContinuation { gateWaiters.append($0) }
        }
    }

    private func startNext() {
        // paused: a meeting handed on meanwhile waits, queued, until Resume
        guard currentID == nil, !isPaused else { return }
        while !waiting.isEmpty {
            let directory = waiting.removeFirst()
            let language = Self.language(of: directory)
            if language != MeetingLanguages.defaultCode && !environment.gemmaReady() {
                // stays queued; English meetings behind it go on
                parked.append(directory)
                continue
            }
            currentID = directory.lastPathComponent
            currentDirectory = directory
            currentLanguage = language
            task = Task { [weak self] in
                await self?.run(directory)
            }
            return
        }
    }

    private func done(_ id: String, job: MeetingCleanupJob?) {
        runtime?.stop()
        runtime = nil
        jobs[id] = job
        currentID = nil
        currentDirectory = nil
        task = nil
        startNext()
        if case .failed = job { onFailed?(id) }
    }

    private func fail(_ id: String, output: URL, progress: MeetingCleanupProgress, message: String) {
        var progress = progress
        progress.error = message
        try? progress.save(to: output)
        NSLog("phonon meeting cleanup: \(id) stopped after \(progress.results.count) chunks")
        done(id, job: .failed(message))
    }

    /// One chunk's answer, checked: a runtime error is tried once more on a fresh process, and
    /// a chunk that breaks it twice is "runtime error". Nil when cancelled, or when the process
    /// would not start again (the meeting has then failed).
    private func answer(
        _ chunk: CleanupChunk, runtime: MeetingCleanupRuntime, id: String, output: URL,
        progress: MeetingCleanupProgress
    ) async -> CleanupOutcome? {
        if currentUsesGemma { return await gemmaAnswer(chunk, runtime: runtime) }
        for attempt in 0..<2 {
            await gate()
            if Task.isCancelled { return nil }
            do {
                let text = try await runtime.complete(
                    system: MeetingCleanupPrompt.system, user: chunk.prompt, maxTokens: chunk.maxTokens)
                return MeetingCleanupValidator.check(chunk, output: text)
            } catch {
                if Task.isCancelled { return nil }
                runtime.stop()
                do {
                    try await runtime.start()
                    runtime.setPaused(!runnable)
                } catch {
                    if Task.isCancelled { return nil }
                    fail(id, output: output, progress: progress, message: error.localizedDescription)
                    return nil
                }
                if attempt == 1 { return .rejected("runtime error") }
            }
        }
        return .rejected("runtime error")
    }

    /// A Gemma chunk's answer, checked. An engine error is asked once more, then the chunk is
    /// "runtime error" (it keeps its raw lines). An engine that stops mid-request is no failure:
    /// the chunk waits for it and the model, and is asked again. Nil when cancelled.
    private func gemmaAnswer(_ chunk: CleanupChunk, runtime: MeetingCleanupRuntime) async -> CleanupOutcome? {
        let language = currentLanguage
        var failures = 0
        while true {
            await gate()
            if Task.isCancelled { return nil }
            do {
                let system = MeetingCleanupPrompt.gemmaSystem(language: language)
                gemmaAsking += 1
                defer { gemmaAsking -= 1 }
                let text = try await runtime.complete(
                    system: system, user: chunk.prompt, maxTokens: chunk.gemmaMaxTokens(system: system))
                return GemmaCleanupValidator.check(chunk, output: text, language: language)
            } catch EngineLlmError.engineStopped {
                if Task.isCancelled { return nil }
            } catch EngineLlmError.engine(let message) where message == MeetingProcessingText.released && releasePending {
                // the user's Pause unloaded the model under this chunk: asked again at Resume
                releasePending = false
                if Task.isCancelled { return nil }
            } catch {
                if Task.isCancelled { return nil }
                if case EngineLlmError.engine(let message) = error {
                    lastEngineError = message
                    if Self.isTerminalEngineError(message) {
                        terminalEngineError = message
                        return .rejected("runtime error")
                    }
                } else {
                    lastEngineError = error.localizedDescription
                }
                failures += 1
                if failures >= 2 { return .rejected("runtime error") }
            }
        }
    }

    private func run(_ directory: URL) async {
        // stopped before this task began: its progress file already holds the marker
        if Task.isCancelled { return }
        let id = directory.lastPathComponent
        let output = outputDirectory(directory)
        let started = Date()
        guard let transcript = MeetingTranscript.load(from: output) else {
            return done(id, job: .failed("This meeting's transcript could not be read."))
        }
        let source = CleanupSource(transcript)
        var progress = MeetingCleanupProgress.load(from: output) ?? MeetingCleanupProgress()
        if progress.source != source { progress = MeetingCleanupProgress(source: source) }
        progress.error = nil
        // The adapter runtime's gate; Gemma's memory is the engine's to gate.
        if !currentUsesGemma, let refusal = MeetingCleanupMemory.refusal(
            physical: environment.physicalMemory(), available: environment.availableMemory())
        {
            NSLog("phonon meeting cleanup: \(id) skipped (memory)")
            return fail(id, output: output, progress: progress, message: refusal)
        }
        lastEngineError = nil
        terminalEngineError = nil
        // English: the adapter's chunks exactly; other languages by their own units.
        let chunks = MeetingCleanupChunker.chunks(transcript.turns, language: currentLanguage)
        let total = Double(max(1, chunks.count))
        jobs[id] = .running(Double(progress.results.count) / total, paused: !runnable)
        do {
            try progress.save(to: output)
        } catch {
            return done(id, job: .failed("Could not save cleanup progress: \(error.localizedDescription)"))
        }

        let made: (runtime: MeetingCleanupRuntime, adapterSHA256: String)
        do {
            if currentUsesGemma, let gemma = environment.gemmaRuntime {
                made = (gemma(), "")
            } else {
                made = try await environment.makeRuntime()
            }
            if Task.isCancelled { return }
            runtime = made.runtime
            await gate()
            if Task.isCancelled { return }
            try await made.runtime.start()
            made.runtime.setPaused(!runnable)
        } catch {
            if Task.isCancelled { return }
            return fail(id, output: output, progress: progress, message: error.localizedDescription)
        }
        NSLog(
            "phonon meeting cleanup: \(id) started on \(made.runtime.label) (\(chunks.count) chunks, \(progress.results.count) done) "
                + String(format: "after %.1f s", Date().timeIntervalSince(started)))

        let finished = Set(progress.results.map(\.chunk))
        for chunk in chunks where !finished.contains(chunk.index) {
            let chunkStarted = Date()
            guard var outcome = await answer(chunk, runtime: made.runtime, id: id, output: output, progress: progress),
                !Task.isCancelled
            else { return }
            if let terminal = terminalEngineError {
                // the chunk is not done: a retry (the button, a later enqueue) asks it again
                NSLog("phonon meeting cleanup: \(id) stopped: the engine cannot run the model now")
                return fail(id, output: output, progress: progress, message: terminal)
            }
            var retried: String?
            // Second pass (GOAL N13): a rejected answer is asked again as two halves, each
            // checked by the same validator; a half that still fails keeps its raw lines.
            if case .rejected(let reason) = outcome, reason != "runtime error",
                let halves = MeetingCleanupChunker.halves(chunk, language: currentLanguage)
            {
                guard
                    let first = await answer(halves.0, runtime: made.runtime, id: id, output: output, progress: progress),
                    let second = await answer(halves.1, runtime: made.runtime, id: id, output: output, progress: progress),
                    !Task.isCancelled
                else { return }
                retried = reason
                outcome = CleanupOutcome.combine(first, second, halves: halves, original: reason, chunk: chunk)
            }
            let result = CleanupChunkResult(
                chunk: chunk.index, outcome: outcome,
                seconds: (Date().timeIntervalSince(chunkStarted) * 10).rounded() / 10, retried: retried)
            progress.results.append(result)
            do {
                try progress.save(to: output)
            } catch {
                return fail(id, output: output, progress: progress, message: error.localizedDescription)
            }
            jobs[id] = .running(Double(progress.results.count) / total, paused: !runnable)
        }

        // Every Gemma chunk refused by the engine (memory, a server error): no cleanup was made,
        // so none is saved (an all-raw file would match the transcript and block every retry);
        // the meeting fails with the engine's words and the button or a later enqueue tries again.
        if currentUsesGemma, !progress.results.isEmpty,
            progress.results.allSatisfy({ $0.lines == nil && $0.reason == "runtime error" })
        {
            progress.results = []
            NSLog("phonon meeting cleanup: \(id) every chunk refused by the engine")
            return fail(
                id, output: output, progress: progress,
                message: lastEngineError ?? EngineLlmError.engine("no answer").localizedDescription)
        }
        let cleaned = CleanedTranscript.assemble(
            transcript: transcript, chunks: chunks, results: progress.results, runtime: made.runtime.label,
            adapterSHA256: made.adapterSHA256, language: currentLanguage)
        do {
            try cleaned.save(to: output)
            try? FileManager.default.removeItem(at: output.appendingPathComponent(MeetingCleanupProgress.fileName))
        } catch {
            return fail(id, output: output, progress: progress, message: error.localizedDescription)
        }
        let reasons = Dictionary(grouping: progress.results.compactMap(\.reason), by: { $0 }).mapValues(\.count)
        NSLog(
            "phonon meeting cleanup: \(id) done: \(chunks.count) chunks, \(cleaned.rawChunks) kept raw "
                + "\(reasons.sorted { $0.key < $1.key }.map { "\($0.key)=\($0.value)" }), "
                + String(format: "%.1f s", Date().timeIntervalSince(started)))
        done(id, job: nil)
        onFinished?(id)
    }
}

extension MeetingCleaner {
    /// The app's cleaner: assets under Application Support/Phonon, the base model from the
    /// installed refiner or the pinned snapshot, llama-server as the runtime.
    /// `gemma`: the engine's runtime for meetings in other languages, `gemmaReady` its model's
    /// state.
    static func live(
        support: URL, gemma: MeetingCleanupRuntime? = nil, gemmaReady: @escaping () -> Bool = { false }
    ) -> MeetingCleaner {
        let downloader = PinnedDownloader(root: support)
        let adapter = MeetingCleanupManifest.adapter
        return MeetingCleaner(
            environment: Environment(
                available: {
                    adapter.asset.url != nil
                        || FileManager.default.fileExists(
                            atPath: downloader.directory(adapter).appendingPathComponent(adapter.sentinel).path)
                },
                makeRuntime: {
                    let candidates = MeetingCleanupManifest.baseCandidates(support: support)
                    let found = await Task.detached(priority: .utility) {
                        PinnedFiles.firstMatching(
                            candidates, sha256: MeetingCleanupManifest.baseSHA256,
                            bytes: MeetingCleanupManifest.baseBytes)
                    }.value
                    // no copy on disk: meeting cleanup fetches the base it was trained on itself
                    let base: URL
                    if let found {
                        base = found
                    } else {
                        do {
                            base = try await downloader.ensure(MeetingCleanupManifest.base)
                        } catch {
                            throw CleanupSetupError.baseModel
                        }
                    }
                    let adapterFile = try await downloader.ensure(adapter)
                    let server = try await downloader.ensure(MeetingCleanupManifest.runtime)
                    let setup = LlamaServerRuntime.Setup(
                        server: server, model: base, adapter: adapterFile,
                        adapterSHA256: adapter.asset.sha256, threads: LlamaServerRuntime.threads(),
                        pidFile: support.appendingPathComponent("runtime/meeting-cleanup.pid"))
                    return (LlamaServerRuntime(setup: setup), adapter.asset.sha256)
                },
                gemmaRuntime: gemma.map { runtime in { runtime } },
                gemmaReady: gemmaReady))
    }
}

enum CleanupSetupError: LocalizedError {
    case baseModel

    var errorDescription: String? {
        "The correction model the meeting adapter was made for is not installed and could not be downloaded."
    }
}
