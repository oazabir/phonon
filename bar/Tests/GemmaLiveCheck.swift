import XCTest

@testable import PhononBar

/// End-to-end check of the Gemma meeting path on the real model, opt in only:
///
///     PHONON_GEMMA_LIVE=1 PHONON_GEMMA_LIVE_MEETING=<Meetings/<id>> \
///     PHONON_GEMMA_LIVE_OUT=<scratch folder> PHONON_GEMMA_LIVE_DATA_ROOT=<scratch data root> \
///         swift test --filter GemmaLiveCheck
///
/// Starts the engine binary (PHONON_GEMMA_LIVE_ENGINE, default target/release/phonon) as a child
/// speaking its JSON-lines protocol, with PHONON_DATA_ROOT set to the scratch data root, whose
/// runtime/ and models/ must already hold the pinned llama.cpp and Gemma files: nothing is
/// downloaded (no `gemma_fetch`) and nothing is written under Application Support. Then, as the
/// app does: `MeetingTranscriber` over the meeting in PHONON_GEMMA_LIVE_LANGUAGE (default bn)
/// with `engine:"gemma"`, the Gemma cleanup chunks through `EngineLlmRuntime` checked by
/// `GemmaCleanupValidator` (with the cleaner's second pass on halves), and the action-item
/// windows checked by `ActionChecker`. The meeting folder is only read; transcript.json,
/// transcript.cleaned.json, actions.json and the raw model answers go under the out folder.
/// Each run writes into a new folder `gemma-live-<time>-<id>` (with a marker file) under the out
/// folder and never removes anything. It refuses (skips) before writing when the out folder is
/// the meeting, inside it or holds it, is inside the repository or Phonon's data folder, or the
/// data root overlaps Phonon's data folder or the meeting. Prints counts and timings only.
/// PHONON_GEMMA_LIVE_MEMORY_GATE=off passes PHONON_GEMMA_MEMORY_GATE=off to the engine (a
/// measurement that must not wait at critical memory pressure).
final class GemmaLiveCheck: XCTestCase {
    /// The engine child: commands in, events to `onEvent` on the main queue.
    private final class EngineChild {
        let process = Process()
        private let input = Pipe()
        private let output = Pipe()
        private var buffer = Data()
        var onEvent: (([String: Any]) -> Void)?

        init(binary: URL, dataRoot: URL, stderr: URL, memoryGateOff: Bool, root: URL) throws {
            process.executableURL = binary
            process.arguments = ["engine"]
            var environment = ProcessInfo.processInfo.environment
            environment["PHONON_DATA_ROOT"] = dataRoot.path
            environment["HF_HUB_OFFLINE"] = "1"
            if memoryGateOff { environment["PHONON_GEMMA_MEMORY_GATE"] = "off" }
            process.environment = environment
            process.currentDirectoryURL = root
            process.standardInput = input
            process.standardOutput = output
            FileManager.default.createFile(atPath: stderr.path, contents: nil)
            process.standardError = try FileHandle(forWritingTo: stderr)
            output.fileHandleForReading.readabilityHandler = { [weak self] handle in
                let chunk = handle.availableData
                DispatchQueue.main.async { self?.take(chunk) }
            }
            try process.run()
        }

        private func take(_ chunk: Data) {
            buffer.append(chunk)
            while let newline = buffer.firstIndex(of: 0x0A) {
                let line = buffer[buffer.startIndex..<newline]
                buffer.removeSubrange(buffer.startIndex...newline)
                guard let event = try? JSONSerialization.jsonObject(with: line) as? [String: Any] else { continue }
                onEvent?(event)
            }
        }

        func send(_ command: [String: Any]) {
            guard let data = try? JSONSerialization.data(withJSONObject: command) else { return }
            input.fileHandleForWriting.write(data + Data("\n".utf8))
        }

        func stop() {
            send(["cmd": "shutdown"])
            try? input.fileHandleForWriting.close()
            let deadline = Date().addingTimeInterval(30)
            while process.isRunning && Date() < deadline { usleep(100_000) }
            if process.isRunning { process.terminate() }
            output.fileHandleForReading.readabilityHandler = nil
        }
    }

    private static func bengaliShare(_ text: String) -> Double {
        let letters = text.unicodeScalars.filter { CharacterSet.letters.contains($0) }
        guard !letters.isEmpty else { return 0 }
        return Double(letters.filter { (0x0980...0x09FF).contains($0.value) }.count) / Double(letters.count)
    }

    /// llama-server processes of this data root (their command line names its runtime folder).
    private static func serverPIDs(dataRoot: URL) -> [String] {
        let pgrep = Process()
        pgrep.executableURL = URL(fileURLWithPath: "/usr/bin/pgrep")
        pgrep.arguments = ["-f", dataRoot.appendingPathComponent("runtime").path]
        let pipe = Pipe()
        pgrep.standardOutput = pipe
        try? pgrep.run()
        pgrep.waitUntilExit()
        let text = String(data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
        return text.split(separator: "\n").map(String.init)
    }

    private static func format(_ value: Double) -> String { String(format: "%.3f", value) }

    // MARK: Path safety

    /// The marker a run folder holds: this check made it.
    static let runMarker = ".gemma-live-check"

    /// The owner's data folders: the app's data folder (as the app finds it) and the real one.
    static func protectedFolders() -> [URL] {
        [
            PhononDataPaths.supportDirectory(),
            FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(
                "Library/Application Support/Phonon", isDirectory: true),
        ]
    }

    /// `url` as a standardized, symlink-resolved path with a trailing "/".
    static func dirPath(_ url: URL) -> String {
        let path = url.standardizedFileURL.resolvingSymlinksInPath().path
        return path.hasSuffix("/") ? path : path + "/"
    }

    /// `inner` is `outer` or inside it.
    static func within(_ inner: URL, _ outer: URL) -> Bool { dirPath(inner).hasPrefix(dirPath(outer)) }

    /// Why the check must not run with these folders, or nil: the out folder equal to the meeting,
    /// inside it or holding it (its parent), inside the repository or the owner's data; the data
    /// root inside the owner's data, holding the meeting or inside it.
    static func refusal(out: URL, meeting: URL, dataRoot: URL, repository: URL, protected: [URL]) -> String? {
        if within(out, meeting) { return "the out folder is the meeting or inside it" }
        if within(meeting, out) { return "the out folder holds the meeting" }
        if within(out, repository) { return "the out folder is inside the repository" }
        for folder in protected {
            if within(out, folder) { return "the out folder is inside Phonon's data folder" }
            if within(folder, out) { return "the out folder holds Phonon's data folder" }
            if within(dataRoot, folder) || within(folder, dataRoot) {
                return "the data root is Phonon's data folder, inside it or holds it"
            }
        }
        if within(meeting, dataRoot) || within(dataRoot, meeting) {
            return "the data root and the meeting overlap"
        }
        return nil
    }

    /// A new, uniquely named folder under `base` with the run marker in it.
    static func makeRunFolder(in base: URL) throws -> URL {
        let stamp = ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "")
        let run = base.appendingPathComponent(
            "gemma-live-\(stamp)-\(UUID().uuidString.prefix(8))", isDirectory: true)
        try FileManager.default.createDirectory(at: run, withIntermediateDirectories: true)
        try Data().write(to: run.appendingPathComponent(runMarker), options: .withoutOverwriting)
        return run
    }

    func testTheRefusalsKeepTheOwnersDataOutOfReach() throws {
        let temp = FileManager.default.temporaryDirectory.appendingPathComponent(
            "gemma-live-guards-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: temp) }
        let support = temp.appendingPathComponent("Application Support/Phonon", isDirectory: true)
        let meeting = support.appendingPathComponent("Meetings/meeting_1", isDirectory: true)
        let repo = temp.appendingPathComponent("repo", isDirectory: true)
        let scratch = temp.appendingPathComponent("scratch", isDirectory: true)
        for folder in [meeting, repo, scratch] {
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        }
        func refusal(out: URL, dataRoot: URL = scratch.appendingPathComponent("root")) -> String? {
            Self.refusal(out: out, meeting: meeting, dataRoot: dataRoot, repository: repo, protected: [support])
        }
        XCTAssertNil(refusal(out: scratch.appendingPathComponent("out")))
        XCTAssertEqual(refusal(out: meeting), "the out folder is the meeting or inside it")
        XCTAssertEqual(refusal(out: meeting.appendingPathComponent("x")), "the out folder is the meeting or inside it")
        // the meeting's parent: a run folder there would sit beside the owner's meetings
        XCTAssertEqual(refusal(out: meeting.deletingLastPathComponent()), "the out folder holds the meeting")
        XCTAssertEqual(refusal(out: URL(fileURLWithPath: meeting.path + "/../")), "the out folder holds the meeting")
        XCTAssertEqual(refusal(out: repo.appendingPathComponent("out")), "the out folder is inside the repository")
        XCTAssertEqual(refusal(out: support.appendingPathComponent("other")), "the out folder is inside Phonon's data folder")
        XCTAssertEqual(refusal(out: temp), "the out folder holds the meeting")
        XCTAssertEqual(
            refusal(out: scratch.appendingPathComponent("out"), dataRoot: support),
            "the data root is Phonon's data folder, inside it or holds it")
        XCTAssertEqual(
            refusal(out: scratch.appendingPathComponent("out"), dataRoot: support.appendingPathComponent("x")),
            "the data root is Phonon's data folder, inside it or holds it")
        // a name that only starts like the meeting's is not inside it (the trailing "/")
        let sibling = Self.refusal(
            out: URL(fileURLWithPath: meeting.path + "_copy"), meeting: meeting,
            dataRoot: scratch.appendingPathComponent("root"), repository: repo, protected: [])
        XCTAssertNil(sibling)
        // the real data folders are always protected
        XCTAssertEqual(Self.protectedFolders().count, 2)
        // a run folder is new, marked, under the out folder, and two runs never share one
        let out = scratch.appendingPathComponent("out")
        let first = try Self.makeRunFolder(in: out)
        let second = try Self.makeRunFolder(in: out)
        XCTAssertNotEqual(first, second)
        XCTAssertTrue(Self.within(first, out))
        XCTAssertTrue(FileManager.default.fileExists(atPath: first.appendingPathComponent(Self.runMarker).path))
    }

    @MainActor
    func testGemmaPipelineOnARecordedMeeting() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["PHONON_GEMMA_LIVE"] == "1", let meetingPath = env["PHONON_GEMMA_LIVE_MEETING"],
            let outPath = env["PHONON_GEMMA_LIVE_OUT"],
            let dataRootPath = env["PHONON_GEMMA_LIVE_DATA_ROOT"] ?? env["PHONON_DATA_ROOT"]
        else {
            throw XCTSkip(
                "set PHONON_GEMMA_LIVE=1, PHONON_GEMMA_LIVE_MEETING, PHONON_GEMMA_LIVE_OUT and "
                    + "PHONON_GEMMA_LIVE_DATA_ROOT to run")
        }
        let language = env["PHONON_GEMMA_LIVE_LANGUAGE"] ?? "bn"
        let meeting = URL(fileURLWithPath: meetingPath, isDirectory: true)
        let base = URL(fileURLWithPath: outPath, isDirectory: true)
        let dataRoot = URL(fileURLWithPath: dataRootPath, isDirectory: true).standardizedFileURL
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        // Every check before anything is written: a wrong variable must never reach the owner's data.
        if let refusal = Self.refusal(
            out: base, meeting: meeting, dataRoot: dataRoot, repository: root, protected: Self.protectedFolders())
        {
            throw XCTSkip("refusing to run: \(refusal)")
        }
        // A fresh folder of this run under the out folder; nothing is ever removed.
        let out = try Self.makeRunFolder(in: base)
        let folder = out.appendingPathComponent(meeting.lastPathComponent, isDirectory: true)
        let metadata = try JSONDecoder().decode(
            MeetingMetadata.self, from: Data(contentsOf: meeting.appendingPathComponent("metadata.json")))
        let binary = env["PHONON_GEMMA_LIVE_ENGINE"].map { URL(fileURLWithPath: $0) }
            ?? root.appendingPathComponent("target/release/phonon")
        let engine = try EngineChild(
            binary: binary, dataRoot: dataRoot, stderr: out.appendingPathComponent("engine-stderr.log"),
            memoryGateOff: env["PHONON_GEMMA_LIVE_MEMORY_GATE"] == "off", root: root)
        defer { engine.stop() }
        let started = Date()

        // MARK: transcript, as MeetingTranscriber sends it
        let transcriber = MeetingTranscriber()
        let runtime = EngineLlmRuntime(send: { engine.send($0) })
        transcriber.outputDirectory = { out.appendingPathComponent($0.lastPathComponent) }
        var finished = false
        var failed: String?
        var spans = 0
        var quietSpans = 0
        var emptySpans = 0
        var returned = 0
        var suspect = 0
        var retried = 0
        var audioSeconds = 0.0
        var lastSpan: [String: (start: Int64, end: Int64)] = [:]
        var giveBacks = 0
        var givenBackSeconds = 0.0
        var loadStarted: Date?
        var loadSeconds: Double?
        transcriber.onFinished = { _ in finished = true }
        transcriber.onJobsChanged = { jobs in
            if case .failed(let message) = jobs[meeting.lastPathComponent] { failed = message }
        }
        // metadata.json has no language (the meeting is older than the picker): the check adds
        // what MeetingTranscriber sends for a Gemma language, the mute ranges included.
        transcriber.send = { command in
            var request = command
            let track = (request["id"] as? String)?.split(separator: ":").dropFirst().first.map(String.init) ?? ""
            if request["engine"] == nil {
                let ranges = track == "mic" ? metadata.dictationSampleRanges() : []
                request["engine"] = "gemma"
                request["language"] = language
                request["mute"] = ranges.map { ["start_sample": $0.lowerBound, "end_sample": $0.upperBound] }
            }
            if let start = (request["start_sample"] as? NSNumber)?.int64Value,
                let end = (request["end_sample"] as? NSNumber)?.int64Value
            {
                if let previous = lastSpan[track], start < previous.end {
                    giveBacks += 1
                    givenBackSeconds += Double(previous.end - start) / Double(max(1, metadata.sampleRate))
                }
                lastSpan[track] = (start, end)
            }
            engine.send(request)
        }
        engine.onEvent = { event in
            switch event["type"] as? String {
            case "meeting_span":
                spans += 1
                let rows = event["sentences"] as? [[String: Any]] ?? []
                returned += rows.count
                suspect += rows.filter { ($0["suspect"] as? Bool) == true }.count
                if rows.isEmpty { emptySpans += 1 }
                if (event["quiet"] as? Bool) == true { quietSpans += 1 }
                retried += (event["retried"] as? Int) ?? 0
                audioSeconds += (event["audio_seconds"] as? Double) ?? 0
                transcriber.handle(event)
            case "llm_complete":
                runtime.handle(event)
            case "gemma":
                let state = event["state"] as? String
                if state == "loading", loadStarted == nil { loadStarted = Date() }
                if state == "ready", let at = loadStarted, loadSeconds == nil {
                    loadSeconds = Date().timeIntervalSince(at)
                }
            default:
                break
            }
        }
        transcriber.setEngineReady(true)  // Gemma spans need no Parakeet; the engine queues them
        transcriber.enqueue(directory: meeting)
        while !finished, failed == nil, engine.process.isRunning, Date().timeIntervalSince(started) < 3600 {
            try await Task.sleep(nanoseconds: 50_000_000)
        }
        XCTAssertNil(failed)
        XCTAssertTrue(finished, "the transcript did not finish")
        let transcribeSeconds = Date().timeIntervalSince(started)
        let transcript = try XCTUnwrap(MeetingTranscript.load(from: folder))
        let transcriptText = transcript.turns.map(\.text).joined(separator: "\n")
        print(
            "gemma live: transcript \(spans) spans (\(quietSpans) quiet, \(emptySpans) empty), "
                + "\(String(format: "%.0f", audioSeconds)) s of audio in \(String(format: "%.1f", transcribeSeconds)) s, "
                + "model load \(loadSeconds.map { String(format: "%.1f", $0) } ?? "-") s; "
                + "\(returned) sentences returned, \(returned - giveBacks) kept, \(suspect) suspect, \(retried) clips retried; "
                + "\(transcript.turns.count) turns, \(transcript.wordCount) words, \(transcriptText.count) characters, "
                + "Bengali share \(Self.format(Self.bengaliShare(transcriptText))); "
                + "give-backs \(giveBacks) (\(String(format: "%.1f", givenBackSeconds)) s re-sent)")

        // MARK: cleanup, as MeetingCleaner runs a Gemma meeting
        let cleanupStarted = Date()
        let chunks = MeetingCleanupChunker.chunks(transcript.turns, language: language)
        let system = MeetingCleanupPrompt.gemmaSystem(language: language)
        var answers: [[String: Any]] = []
        var firstPass: [String: Int] = [:]
        var finalPass: [String: Int] = [:]
        var results: [CleanupChunkResult] = []
        var measures: [String] = []
        func ask(_ chunk: CleanupChunk, pass: String) async -> CleanupOutcome {
            for _ in 0..<2 {
                do {
                    let text = try await runtime.complete(
                        system: system, user: chunk.prompt, maxTokens: chunk.gemmaMaxTokens(system: system))
                    let outcome = GemmaCleanupValidator.check(chunk, output: text, language: language)
                    var row: [String: Any] = ["chunk": chunk.index, "pass": pass, "answer": text]
                    if case .rejected(let reason) = outcome { row["rejected"] = reason }
                    if let m = GemmaCleanupValidator.measure(chunk, output: text, language: language) {
                        row["recall"] = m.recall
                        row["new_per_100"] = m.newPer100
                        row["ratio"] = m.ratio
                        if let line = m.longLine { row["lowest_long_line"] = line }
                        if case .rejected(let reason) = outcome {
                            measures.append(
                                "chunk \(chunk.index) \(pass) \(reason): recall \(Self.format(m.recall)) "
                                    + "(min \(GemmaCleanupLimits.minChunkRecall)), new/100 \(Self.format(m.newPer100)) "
                                    + "(max \(GemmaCleanupLimits.maxNewWordsPer100)), length \(Self.format(m.ratio)) "
                                    + "(max \(GemmaCleanupLimits.maxLengthRatio)), lines in \(chunk.lines.count) out "
                                    + "\(MeetingCleanupValidator.parse(text)?.count ?? -1)")
                        }
                    }
                    answers.append(row)
                    return outcome
                } catch {
                    measures.append("chunk \(chunk.index) \(pass) engine error: \(error.localizedDescription)")
                }
            }
            return .rejected("runtime error")
        }
        func name(_ outcome: CleanupOutcome) -> String {
            switch outcome {
            case .cleaned: return "cleaned"
            case .rejected(let reason): return "rejected: \(reason)"
            case .mixed(_, _, let reason): return "mixed (half rejected: \(reason))"
            }
        }
        for chunk in chunks {
            let chunkStarted = Date()
            var outcome = await ask(chunk, pass: "first")
            firstPass[name(outcome), default: 0] += 1
            var retriedReason: String?
            if case .rejected(let reason) = outcome, reason != "runtime error",
                let halves = MeetingCleanupChunker.halves(chunk, language: language)
            {
                let first = await ask(halves.0, pass: "half 1")
                let second = await ask(halves.1, pass: "half 2")
                retriedReason = reason
                outcome = CleanupOutcome.combine(first, second, halves: halves, original: reason, chunk: chunk)
            }
            finalPass[name(outcome), default: 0] += 1
            results.append(
                CleanupChunkResult(
                    chunk: chunk.index, outcome: outcome, seconds: Date().timeIntervalSince(chunkStarted),
                    retried: retriedReason))
        }
        let cleaned = CleanedTranscript.assemble(
            transcript: transcript, chunks: chunks, results: results, runtime: runtime.label, adapterSHA256: "",
            language: language)
        try cleaned.save(to: folder)
        let answersData = try answers.map { try JSONSerialization.data(withJSONObject: $0) }
            .reduce(Data()) { $0 + $1 + Data("\n".utf8) }
        try answersData.write(to: out.appendingPathComponent("cleanup-answers.jsonl"))
        let cleanedText = cleaned.turns.compactMap(\.text).joined(separator: "\n")
        print(
            "gemma live: cleanup \(chunks.count) chunks in \(String(format: "%.1f", Date().timeIntervalSince(cleanupStarted))) s; "
                + "first pass \(firstPass.sorted { $0.key < $1.key }), after halves \(finalPass.sorted { $0.key < $1.key }), "
                + "\(cleaned.rawChunks) chunks kept raw; cleaned \(cleanedText.count) characters, Bengali share "
                + Self.format(Self.bengaliShare(cleanedText)))
        for line in measures { print("gemma live: cleanup \(line)") }
        XCTAssertTrue(cleaned.matches(transcript))

        // MARK: action items, as MeetingActions runs them
        let actionsStarted = Date()
        let shown = MeetingActions.shownTurns(transcript, cleaned: cleaned)
        let turnTexts = Dictionary(shown.map { ($0.index, $0.text) }, uniquingKeysWith: { first, _ in first })
        let windows = ActionWindows.windows(shown, language: language)
        let actionSystem = MeetingActionsPrompt.system(language: language)
        var found: [ActionItem] = []
        var proposed = 0
        var dropped: [String: Int] = [:]
        var invalid = 0
        var repairs = 0
        var actionAnswers: [[String: Any]] = []
        for (number, window) in windows.enumerated() {
            let user = MeetingActionsPrompt.user(window, note: MeetingActionsPrompt.note(found))
            var prompt = user
            var items: [ActionItem]?
            for attempt in 0..<2 {
                guard
                    let text = try? await runtime.complete(
                        system: actionSystem, user: prompt,
                        maxTokens: MeetingActionsPrompt.maxTokens(system: actionSystem, user: prompt))
                else { break }
                actionAnswers.append(["window": number, "attempt": attempt, "answer": text])
                items = ActionAnswer.parse(text)
                if items != nil { break }
                repairs += 1
                prompt = user + "\n\n" + MeetingActionsPrompt.repair
            }
            guard let items else {
                invalid += 1
                continue
            }
            proposed += items.count
            let indices = Set(window.map(\.index))
            for item in items {
                let quote = ActionText.normalise(item.quote.trimmingCharacters(in: .whitespacesAndNewlines))
                let task = ActionText.normalise(item.task.trimmingCharacters(in: .whitespacesAndNewlines))
                let spaceless = ActionChecker.spaceless(item.quote)
                guard indices.contains(item.turn) else {
                    dropped["turn outside the window", default: 0] += 1
                    continue
                }
                guard let turn = turnTexts[item.turn].map({ ActionText.normalise($0) }) else {
                    dropped["turn not shown", default: 0] += 1
                    continue
                }
                if !ActionChecker.longEnough(quote, spaceless: spaceless) {
                    dropped["quote too short", default: 0] += 1
                } else if !ActionChecker.contains(turn, quote, spaceless: spaceless) {
                    dropped["quote not in its turn", default: 0] += 1
                } else if !ActionChecker.taskIsSupported(
                    task, quote: quote, turn: turn, spaceless: spaceless || ActionChecker.spaceless(item.task))
                {
                    dropped["task not supported by the quote or turn", default: 0] += 1
                }
            }
            found += ActionChecker.verify(items.filter { indices.contains($0.turn) }, turnTexts: turnTexts)
        }
        let finalItems = ActionChecker.verify(found, turnTexts: turnTexts)
        let file = MeetingActionsFile(
            model: runtime.label, language: language, createdAt: ISO8601DateFormatter().string(from: Date()),
            items: finalItems, source: MeetingActions.source(transcript: transcript, cleaned: cleaned))
        try file.save(to: folder)
        let actionData = try actionAnswers.map { try JSONSerialization.data(withJSONObject: $0) }
            .reduce(Data()) { $0 + $1 + Data("\n".utf8) }
        try actionData.write(to: out.appendingPathComponent("actions-answers.jsonl"))
        let failedChecks = dropped.values.reduce(0, +)
        let unassigned = finalItems.filter { $0.owner == "unassigned" }.count
        print(
            "gemma live: actions \(windows.count) windows in \(String(format: "%.1f", Date().timeIntervalSince(actionsStarted))) s, "
                + "\(invalid) not JSON after a repair, \(repairs) repairs; \(proposed) items proposed, \(failedChecks) dropped "
                + "\(dropped.sorted { $0.key < $1.key }), \(proposed - failedChecks) passed the quote checks, "
                + "\(finalItems.count) kept after merging (\(finalItems.filter { $0.kind == .action }.count) actions, "
                + "\(finalItems.filter { $0.kind == .followup }.count) follow-ups, \(unassigned) unassigned, "
                + "\(finalItems.filter { $0.due != nil }.count) with a due)")

        // MARK: release, and the server log
        let pids = Self.serverPIDs(dataRoot: dataRoot)
        engine.send(["cmd": "gemma_release"])
        let releaseAt = Date()
        while !Self.serverPIDs(dataRoot: dataRoot).isEmpty, Date().timeIntervalSince(releaseAt) < 30 {
            try await Task.sleep(nanoseconds: 200_000_000)
        }
        let gone = Self.serverPIDs(dataRoot: dataRoot).isEmpty
        let log = (try? String(contentsOf: dataRoot.appendingPathComponent("logs/gemma-server.log"), encoding: .utf8)) ?? ""
        let lines = log.split(separator: "\n")
        let bengaliLines = lines.filter { $0.unicodeScalars.contains { (0x0980...0x09FF).contains($0.value) } }.count
        let promptLines = lines.filter {
            $0.contains("You find the action items") || $0.contains("Transcribe the following")
                || $0.contains(String(system.prefix(40)))
        }.count
        print(
            "gemma live: release \(pids.count) server before, \(gone ? "gone" : "STILL RUNNING") after "
                + "\(String(format: "%.1f", Date().timeIntervalSince(releaseAt))) s; server log \(lines.count) lines, "
                + "\(bengaliLines) with Bengali letters, \(promptLines) with prompt text; total wall "
                + "\(String(format: "%.1f", Date().timeIntervalSince(started))) s")
        XCTAssertTrue(gone)
        XCTAssertEqual(bengaliLines, 0, "the server log holds transcript text")
        XCTAssertEqual(promptLines, 0, "the server log holds prompt text")
    }
}
