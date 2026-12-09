import AppKit
import Combine
import SwiftUI
import XCTest

@testable import PhononBar

// The floating progress indicator (spec section 16): the status it shows, made from the three
// queues' job tables, the engine's Gemma state, its `memory` object and its dictation holds; the
// memory line; and Pause, Resume, Stop and Dismiss through the transcriber, the cleaner, the
// action step and the engine.

/// The queues, the model link and the controller as the app wires them, with a recording engine.
@MainActor
private final class Harness {
    var sent: [[String: Any]] = []
    var transcriber: MeetingTranscriber!
    var link: GemmaModelLink!
    var llm: EngineLlmRuntime!
    var cleaner: MeetingCleaner!
    var actions: MeetingActions!
    var controller: MeetingProcessingController!
    var monitor: MemoryPressureMonitor!
    /// Answers each `llm_complete` on a later main-actor turn; nil: it stays in flight.
    var llmReply: (([String: Any]) -> [String: Any]?)? = nil
    var scheduled: [(delay: TimeInterval, work: @MainActor () -> Void)] = []
    var sample = MemorySample(level: .normal, reclaimableBytes: 16 << 30)
    var clock = Date(timeIntervalSince1970: 1_000_000)
    var stopped: [String] = []
    var finishedCleanups: [String] = []
    var failedCleanups: [String] = []
    let meetings: URL

    /// Every status the controller published, in order.
    var statuses: [MeetingProcessingStatus?] = []
    private var statusWatch: AnyCancellable?

    init(meetings: URL, gemmaReady: Bool = true, adapter: RecordingAdapter? = nil) {
        self.meetings = meetings
        let transcriber = MeetingTranscriber()
        let link = GemmaModelLink()
        self.transcriber = transcriber
        self.link = link
        transcriber.send = { [unowned self] in self.sent.append($0) }
        link.send = { [unowned self] in self.sent.append($0) }
        transcriber.gemmaReady = { [unowned self] in self.link.state == .ready }
        llm = EngineLlmRuntime(
            send: { [unowned self] command in
                self.sent.append(command)
                guard let answer = self.llmReply?(command) else { return }
                Task { @MainActor in self.llm.handle(answer) }
            },
            isReady: { [unowned self] in self.link.state == .ready })
        let runtime = llm!
        cleaner = MeetingCleaner(
            environment: .init(
                available: { adapter != nil }, physicalMemory: { 32 << 30 }, availableMemory: { 8 << 30 },
                makeRuntime: {
                    guard let adapter else { throw CleanupSetupError.baseModel }
                    return (adapter, "adaptersha")
                },
                gemmaRuntime: { runtime }, gemmaReady: { [unowned self] in self.link.state == .ready }))
        actions = MeetingActions(runtime: runtime, gemmaReady: { [unowned self] in self.link.state == .ready })
        monitor = MemoryPressureMonitor(read: { [unowned self] in self.sample }, interval: 0)
        controller = MeetingProcessingController(
            transcriber: transcriber, cleaner: cleaner, actions: actions, link: link, monitor: monitor,
            describe: MeetingProcessingController.describe(meetings: meetings),
            now: { [unowned self] in self.clock },
            after: { [unowned self] delay, work in self.scheduled.append((delay, work)) })
        controller.onStopped = { [unowned self] id in self.stopped.append(id) }
        statusWatch = controller.$status.sink { [unowned self] in self.statuses.append($0) }
        transcriber.onJobsChanged = { [unowned self] _ in self.controller.refresh() }
        cleaner.onJobsChanged = { [unowned self] _ in self.controller.refresh() }
        actions.onJobsChanged = { [unowned self] _ in self.controller.refresh() }
        MeetingPipeline.connect(
            transcriber: transcriber, cleaner: cleaner, actions: actions, link: link, meetings: meetings,
            changed: {})
        let pipelineFinished = cleaner.onFinished
        let pipelineFailed = cleaner.onFailed
        cleaner.onFinished = { [unowned self] id in
            self.finishedCleanups.append(id)
            pipelineFinished?(id)
        }
        cleaner.onFailed = { [unowned self] id in
            self.failedCleanups.append(id)
            pipelineFailed?(id)
        }
        if gemmaReady { gemma(["type": "gemma", "state": "ready", "msg": ""]) }
        transcriber.setEngineReady(true)
        cleaner.setEngineReady(true)
        cleaner.setDictationQuiet(true)
        actions.setEngineReady(true)
    }

    /// A `gemma` event, routed as PhononBar routes it.
    func gemma(_ event: [String: Any]) {
        link.handle(event)
        controller.refresh()
    }

    func commands(_ name: String) -> [[String: Any]] { sent.filter { $0["cmd"] as? String == name } }
    var spans: [[String: Any]] { commands("meeting_span") }
    var releases: Int { commands("gemma_release").count }
    var completions: [[String: Any]] { commands("llm_complete") }

    func answer(_ span: [String: Any], error: String? = nil, sentences: [[String: Any]] = []) {
        var event: [String: Any] = ["type": "meeting_span", "id": span["id"] as! String, "sentences": sentences]
        if let error { event["error"] = error } else { event["model"] = "m" }
        transcriber.handle(event)
    }
}

/// The English cleanup's adapter runtime, recording what it is asked.
@MainActor
private final class RecordingAdapter: MeetingCleanupRuntime {
    var started = 0
    var asked = 0
    var label: String { "adapter" }
    func start() async throws { started += 1 }
    func complete(system: String, user: String, maxTokens: Int) async throws -> String {
        asked += 1
        return user
    }
    func setPaused(_ paused: Bool) {}
    func stop() {}
}

@MainActor
final class MeetingProcessingTests: XCTestCase {
    private var root: URL!
    private var meetings: URL { root.appendingPathComponent("Meetings", isDirectory: true) }

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory
            .appendingPathComponent("phonon-processing-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: meetings, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: root)
    }

    private func waitUntil(_ what: String, _ condition: () -> Bool) async {
        for _ in 0..<400 where !condition() {
            try? await Task.sleep(nanoseconds: 5_000_000)
        }
        XCTAssertTrue(condition(), what)
    }

    /// Lets queued main-actor work run (answers, task steps) without waiting on a condition.
    private func settle() async {
        for _ in 0..<10 { await Task.yield() }
        try? await Task.sleep(nanoseconds: 20_000_000)
    }

    /// A recorded meeting at 1 kHz: a mic track of `mic` seconds in 5 s chunks.
    @discardableResult
    private func recording(_ id: String, language: String?, mic: Int = 150, app: String? = "Zoom") throws -> URL {
        let folder = meetings.appendingPathComponent(id, isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        var metadata = MeetingMetadata(id: id, startedAt: "2026-11-23T12:00:00Z", startedHostNs: 0)
        metadata.sampleRate = 1_000
        metadata.micChunks = (0..<(mic / 5)).map {
            MeetingChunk(
                index: $0, file: ChunkedWavWriter.fileName($0), startSample: Int64($0 * 5_000), sampleCount: 5_000,
                startHostNs: $0 == 0 ? 0 : nil)
        }
        metadata.micStartOffsetSamples = 0
        metadata.systemStartOffsetSamples = 0
        metadata.language = language
        metadata.appName = app
        try JSONEncoder().encode(metadata).write(to: folder.appendingPathComponent("metadata.json"))
        return folder
    }

    /// A transcribed meeting: `recording` plus a transcript of `turns` turns of 60 words.
    @discardableResult
    private func transcribed(_ id: String, language: String?, turns: Int = 6) throws -> URL {
        let folder = try recording(id, language: language, mic: 10)
        let word = language == nil || language == "en" ? "word" : "কথা"
        var built: [MeetingTranscript.Turn] = []
        for index in 0..<turns {
            let words: [String] = (0..<60).map { "\(word)\(index)x\($0)" }
            let speaker: TranscriptSpeaker = index % 2 == 0 ? .me : .call
            built.append(
                MeetingTranscript.Turn(
                    startSeconds: Double(index * 20), endSeconds: Double(index * 20 + 19), speaker: speaker,
                    text: words.joined(separator: " ") + "."))
        }
        try MeetingTranscript(model: "m", createdAt: "", turns: built).save(to: folder)
        return folder
    }

    private func inputs(
        transcription: [String: MeetingTranscriptionJob] = [:], cleanup: [String: MeetingCleanupJob] = [:],
        actions: [String: MeetingActionsJob] = [:], gemma: GemmaState = .ready, message: String = "",
        memory: GemmaMemory? = nil, quiet: Bool = true, paused: Bool = false, gemmaMeetings: Set<String> = []
    ) -> MeetingProcessingInputs {
        MeetingProcessingInputs(
            transcription: transcription, cleanup: cleanup, actions: actions, gemma: gemma, gemmaMessage: message,
            memory: memory, dictationQuiet: quiet, paused: paused,
            describe: { id in MeetingProcessingMeeting(title: "Call \(id)", usesGemma: gemmaMeetings.contains(id)) })
    }

    // MARK: The status

    func test_status_shows_the_transcribing_fraction_by_track_samples() async throws {
        let folder = try recording("m1", language: "bn", mic: 150)
        let h = Harness(meetings: meetings)
        h.transcriber.enqueue(directory: folder)
        XCTAssertEqual(h.spans.count, 1)
        XCTAssertEqual(h.controller.status?.stage, .transcribing)
        XCTAssertEqual(h.controller.status?.fraction, 0)
        h.answer(h.spans[0])
        XCTAssertEqual(h.spans.count, 2)
        let progress = try XCTUnwrap(MeetingTranscriptProgress.load(from: folder))
        let metadata = try JSONDecoder().decode(
            MeetingMetadata.self, from: Data(contentsOf: folder.appendingPathComponent("metadata.json")))
        let expected = MeetingTranscriber.fraction(progress, metadata: metadata)
        XCTAssertGreaterThan(expected, 0)
        XCTAssertLessThan(expected, 1)
        let status = try XCTUnwrap(h.controller.status)
        XCTAssertEqual(status.fraction, expected)
        XCTAssertEqual(status.fraction ?? 0, Double(progress.mic.cursor) / 150_000, accuracy: 1e-9)
        XCTAssertEqual(status.meetingID, "m1")
        XCTAssertEqual(status.title, "Zoom")
        XCTAssertEqual(status.state, .running)
        XCTAssertEqual(status.queued, 0)
        XCTAssertEqual(MeetingProcessingText.stage(status, memory: nil), "Transcribing")
    }

    func test_status_shows_cleaning_by_chunks_and_actions_by_windows() async throws {
        let cleaning = MeetingProcessingStatusBuilder.status(inputs(cleanup: ["c": .running(0.5, paused: false)]))
        XCTAssertEqual(cleaning?.stage, .cleaning)
        XCTAssertEqual(cleaning?.fraction, 0.5)
        XCTAssertEqual(cleaning.map { MeetingProcessingText.stage($0, memory: nil) }, "Cleaning up")
        let finding = MeetingProcessingStatusBuilder.status(inputs(actions: ["a": .running(0.25)]))
        XCTAssertEqual(finding?.stage, .findingActions)
        XCTAssertEqual(finding?.fraction, 0.25)
        XCTAssertEqual(finding.map { MeetingProcessingText.stage($0, memory: nil) }, "Finding action items")

        // and from the real cleaner: chunks done over the chunks of the meeting
        let folder = try transcribed("bn1", language: "bn", turns: 20)
        let h = Harness(meetings: meetings)
        var asked = 0
        h.llmReply = { command in
            asked += 1
            // the first chunk comes back; the rest stay in flight
            return asked == 1
                ? ["type": "llm_complete", "id": command["id"] as! String, "text": command["user"] as! String] : nil
        }
        XCTAssertTrue(h.cleaner.enqueue(directory: folder))
        await waitUntil("second chunk asked") { h.completions.count == 2 }
        let progress = try XCTUnwrap(MeetingCleanupProgress.load(from: folder))
        let transcript = try XCTUnwrap(MeetingTranscript.load(from: folder))
        let chunks = MeetingCleanupChunker.chunks(transcript.turns, language: "bn")
        XCTAssertGreaterThan(chunks.count, 1)
        XCTAssertEqual(progress.results.count, 1)
        XCTAssertEqual(h.controller.status?.stage, .cleaning)
        XCTAssertEqual(h.controller.status?.fraction, 1 / Double(chunks.count))
    }

    func test_status_is_nil_when_nothing_is_active() {
        XCTAssertNil(MeetingProcessingStatusBuilder.status(inputs()))
        XCTAssertNil(
            MeetingProcessingStatusBuilder.status(
                inputs(transcription: ["a": .failed("x")], cleanup: ["b": .failed("y")], actions: ["c": .failed("z")])))
        let h = Harness(meetings: meetings)
        h.controller.refresh()
        XCTAssertNil(h.controller.status)
    }

    func test_status_shows_queued_count() {
        let status = MeetingProcessingStatusBuilder.status(
            inputs(
                transcription: ["2026-b": .queued, "2026-c": .running(0.3)],
                cleanup: ["2026-a": .queued], actions: ["2026-d": .failed("no")]))
        XCTAssertEqual(status?.meetingID, "2026-c", "the running job first")
        XCTAssertEqual(status?.queued, 2)
        XCTAssertEqual(status?.title, "Call 2026-c")
        // nothing running: the oldest waiting
        let waiting = MeetingProcessingStatusBuilder.status(
            inputs(transcription: ["2026-b": .queued, "2026-c": .waitingForModel], cleanup: ["2026-a": .queued]))
        XCTAssertEqual(waiting?.meetingID, "2026-a")
        XCTAssertEqual(waiting?.stage, .cleaning)
        XCTAssertEqual(waiting?.queued, 2)
        XCTAssertNil(waiting?.fraction, "indeterminate while waiting")
        // one meeting in two tables counts once
        let one = MeetingProcessingStatusBuilder.status(
            inputs(transcription: ["x": .running(0.5)], cleanup: ["x": .queued]))
        XCTAssertEqual(one?.queued, 0)
        XCTAssertEqual(one?.stage, .transcribing)
    }

    /// M5: a meeting that only waits for a model nobody is fetching shows no panel (Notes has
    /// the waiting row with Download); one waiting on a download or a load does.
    func test_status_is_nil_for_a_meeting_parked_on_an_absent_model() {
        for dormant in [GemmaState.absent, .error("x"), .unknown, .tooSmall] {
            XCTAssertNil(
                MeetingProcessingStatusBuilder.status(
                    inputs(transcription: ["g": .waitingForModel], gemma: dormant, gemmaMeetings: ["g"])),
                "\(dormant)")
            XCTAssertNil(
                MeetingProcessingStatusBuilder.status(
                    inputs(actions: ["e": .queued], gemma: dormant)), "an action job parked on \(dormant)")
        }
        for live in [GemmaState.loading, .downloading(0.3)] {
            XCTAssertEqual(
                MeetingProcessingStatusBuilder.status(
                    inputs(transcription: ["g": .waitingForModel], gemma: live, gemmaMeetings: ["g"]))?.state,
                .waitingForModel, "\(live)")
        }
        // other work still shows, and the parked meeting is not counted as queued
        let mixed = MeetingProcessingStatusBuilder.status(
            inputs(
                transcription: ["g": .waitingForModel, "e": .running(0.2)], gemma: .absent, gemmaMeetings: ["g"]))
        XCTAssertEqual(mixed?.meetingID, "e")
        XCTAssertEqual(mixed?.queued, 0)
    }

    func test_waiting_states_map_to_the_right_text() {
        func text(_ i: MeetingProcessingInputs) -> String? {
            MeetingProcessingStatusBuilder.status(i).map { MeetingProcessingText.stage($0, memory: i.memory) }
        }
        let model = inputs(transcription: ["g": .waitingForModel], gemmaMeetings: ["g"])
        XCTAssertEqual(MeetingProcessingStatusBuilder.status(model)?.state, .waitingForModel)
        XCTAssertEqual(text(model), "Waiting for the language model")
        let downloading = inputs(
            cleanup: ["g": .running(0, paused: true)], gemma: .downloading(0.4), gemmaMeetings: ["g"])
        XCTAssertEqual(MeetingProcessingStatusBuilder.status(downloading)?.state, .waitingForModel)

        let loading = inputs(
            transcription: ["g": .running(0.1)], gemma: .loading, message: GemmaModelLink.waitingForMemory,
            gemmaMeetings: ["g"])
        XCTAssertEqual(MeetingProcessingStatusBuilder.status(loading)?.state, .waitingForMemory)
        XCTAssertEqual(text(loading), "Waiting for memory")
        XCTAssertNil(MeetingProcessingStatusBuilder.status(loading)?.fraction)
        let blocked = GemmaMemory(
            level: .warning, reclaimableBytes: 1_200_000_000, swapFreeBytes: 500_000_000, diskFreeBytes: 0,
            needBytes: 3_600_000_000, ok: false, reason: "low_ram_and_swap")
        let memory = inputs(transcription: ["g": .running(0.1)], memory: blocked, gemmaMeetings: ["g"])
        XCTAssertEqual(MeetingProcessingStatusBuilder.status(memory)?.state, .waitingForMemory)
        XCTAssertEqual(text(memory), "Waiting for memory: needs about 3.6 GB, has about 1.7 GB")
        // an English meeting on the dictation model never waits for Gemma's memory
        let english = inputs(transcription: ["e": .running(0.1)], memory: blocked)
        XCTAssertEqual(MeetingProcessingStatusBuilder.status(english)?.state, .running)
        // a running job's warning level is information for the memory line, not a block
        var tight = blocked
        tight.ok = true
        tight.reason = nil
        XCTAssertEqual(
            MeetingProcessingStatusBuilder.status(
                inputs(transcription: ["g": .running(0.1)], memory: tight, gemmaMeetings: ["g"]))?.state, .running)

        let dictating = inputs(transcription: ["e": .running(0.4)], quiet: false)
        XCTAssertEqual(MeetingProcessingStatusBuilder.status(dictating)?.state, .waitingWhileDictating)
        XCTAssertEqual(text(dictating), "Waiting while you dictate")
        let paused = inputs(transcription: ["e": .running(0.4)], quiet: false, paused: true)
        XCTAssertEqual(MeetingProcessingStatusBuilder.status(paused)?.state, .paused)
        XCTAssertEqual(MeetingProcessingStatusBuilder.status(paused)?.fraction, 0.4, "paused keeps its place")
        XCTAssertEqual(text(paused), "Paused")

        // the engine's `memory` object, parsed by the link; none when the engine sends none
        let link = GemmaModelLink()
        link.handle([
            "type": "gemma", "state": "loading", "msg": "Waiting for memory",
            "memory": [
                "level": "warning", "reclaimable_bytes": 1_200_000_000, "swap_free_bytes": 500_000_000,
                "disk_free_bytes": 0, "need_bytes": 3_600_000_000, "ok": false, "reason": "low_ram_and_swap",
            ] as [String: Any],
        ])
        XCTAssertEqual(link.memory, blocked)
        XCTAssertEqual(link.memory?.haveBytes, 1_700_000_000)
        link.handle(["type": "gemma", "state": "ready", "msg": ""])
        XCTAssertNil(link.memory, "idle: no memory object")
        link.handle(["type": "gemma", "state": "ready", "memory": NSNull()])
        XCTAssertNil(link.memory)
    }

    // MARK: The memory line

    func test_memory_line_texts_for_normal_warning_critical() {
        XCTAssertEqual(MemoryLine.fine, "Memory is fine. No slowdown expected.")
        XCTAssertEqual(MemoryLine.fineNotLoaded, "Memory is fine. No slowdown from this.")
        XCTAssertEqual(MemoryLine.tight, "Memory is getting tight. Other apps may feel slower. Pause to free memory.")
        XCTAssertEqual(MemoryLine.veryTight, "Memory is very tight. Expect slowdowns. Pause or stop to free memory.")
        XCTAssertEqual(
            MemoryLine.make(level: .normal, reclaimableBytes: 8 << 30, modelLoaded: true),
            MemoryLine(level: .normal, text: MemoryLine.fine, slowdown: false))
        XCTAssertEqual(
            MemoryLine.make(level: .warning, reclaimableBytes: 8 << 30, modelLoaded: true),
            MemoryLine(level: .warning, text: MemoryLine.tight, slowdown: true))
        XCTAssertEqual(
            MemoryLine.make(level: .critical, reclaimableBytes: 8 << 30, modelLoaded: true),
            MemoryLine(level: .critical, text: MemoryLine.veryTight, slowdown: true))
        XCTAssertEqual(
            MemoryLine.make(level: .critical, reclaimableBytes: 8 << 30, modelLoaded: false).text, MemoryLine.veryTight)
        XCTAssertEqual(
            MemoryLine.make(level: .warning, reclaimableBytes: nil, modelLoaded: false).text, MemoryLine.tight)
        // the monitor's kernel levels
        XCTAssertEqual(MemoryPressureMonitor.level(1), .normal)
        XCTAssertEqual(MemoryPressureMonitor.level(2), .warning)
        XCTAssertEqual(MemoryPressureMonitor.level(4), .critical)
        XCTAssertEqual(MemoryPressureMonitor.level(nil), .normal)
        XCTAssertEqual(GemmaMemory.parseLevel("critical"), .critical)
        XCTAssertNil(GemmaMemory.parseLevel(nil))
    }

    func test_paused_memory_line_does_not_advise_pausing_again() {
        XCTAssertEqual(
            MemoryLine.make(level: .warning, reclaimableBytes: 8 << 30, modelLoaded: false, paused: true),
            MemoryLine(level: .warning, text: MemoryLine.tightPaused, slowdown: false))
        XCTAssertEqual(
            MemoryLine.make(level: .critical, reclaimableBytes: 8 << 30, modelLoaded: false, paused: true),
            MemoryLine(level: .critical, text: MemoryLine.veryTightPaused, slowdown: false))
        XCTAssertFalse(MemoryLine.tightPaused.contains("Pause"))
        XCTAssertFalse(MemoryLine.veryTightPaused.contains("Pause or"))
        // not paused: unchanged
        XCTAssertEqual(
            MemoryLine.make(level: .warning, reclaimableBytes: 8 << 30, modelLoaded: true).text, MemoryLine.tight)
    }

    func test_low_reclaimable_memory_counts_as_critical_when_the_model_is_loaded() {
        // loaded: the model's own memory is taken already, so only the 1.0 GB hard floor counts
        // (Task 16 measured 1.87-3.58 GB reclaimable during runs on a 16 GB Mac)
        XCTAssertEqual(
            MemoryLine.make(level: .normal, reclaimableBytes: 2_000_000_000, modelLoaded: true),
            MemoryLine(level: .normal, text: "Memory is fine. No slowdown expected.", slowdown: false))
        XCTAssertEqual(
            MemoryLine.make(level: .normal, reclaimableBytes: 800_000_000, modelLoaded: true),
            MemoryLine(level: .critical, text: MemoryLine.veryTight, slowdown: true))
        XCTAssertEqual(
            MemoryLine.make(level: .normal, reclaimableBytes: 1_000_000_000, modelLoaded: true).level, .normal)
        // waiting to load: the 3.6 GB load need is the bar
        XCTAssertEqual(
            MemoryLine.make(level: .normal, reclaimableBytes: 3_000_000_000, modelLoaded: false, waitingToLoad: true),
            MemoryLine(level: .critical, text: MemoryLine.veryTight, slowdown: true))
        XCTAssertEqual(
            MemoryLine.make(
                level: .normal, reclaimableBytes: 3_600_000_000, modelLoaded: false, waitingToLoad: true
            ).level, .normal)
        // not loaded: the model takes nothing, so low reclaimable memory is not this job's doing
        XCTAssertEqual(
            MemoryLine.make(level: .normal, reclaimableBytes: 3_000_000_000, modelLoaded: false),
            MemoryLine(level: .normal, text: MemoryLine.fineNotLoaded, slowdown: false))
    }

    func test_slowdown_flag_is_false_when_the_model_is_not_loaded_and_pressure_is_normal() async throws {
        XCTAssertFalse(MemoryLine.make(level: .normal, reclaimableBytes: 1 << 30, modelLoaded: false).slowdown)
        XCTAssertFalse(MemoryLine.make(level: .normal, reclaimableBytes: nil, modelLoaded: false).slowdown)
        // an English meeting on the dictation model: the line never counts Gemma as loaded
        let folder = try recording("en1", language: "en", mic: 150)
        let h = Harness(meetings: meetings)
        h.sample = MemorySample(level: .normal, reclaimableBytes: 800_000_000)  // under the 1.0 GB floor
        h.monitor.sampleNow()
        h.transcriber.enqueue(directory: folder)
        XCTAssertEqual(h.controller.status?.state, .running)
        XCTAssertEqual(h.controller.memory, MemoryLine(level: .normal, text: MemoryLine.fineNotLoaded, slowdown: false))
        // a Gemma meeting running is a loaded model: the same low memory is "very tight"
        let bn = try recording("bn1", language: "bn", mic: 150)
        h.transcriber.stop(meetingID: "en1")
        h.transcriber.enqueue(directory: bn)
        await settle()  // the panel moves on to the next meeting once en1's end is settled
        XCTAssertEqual(h.controller.status?.meetingID, "bn1")
        XCTAssertEqual(h.controller.memory.text, MemoryLine.veryTight)
        // paused: not loaded any more
        h.controller.pause()
        XCTAssertEqual(h.controller.memory.text, MemoryLine.fineNotLoaded)
    }

    func test_the_engine_memory_is_used_unless_it_is_older_than_4_s() throws {
        let folder = try recording("bn1", language: "bn", mic: 150)
        let h = Harness(meetings: meetings)
        h.sample = MemorySample(level: .normal, reclaimableBytes: 16 << 30)
        h.monitor.sampleNow()
        h.transcriber.enqueue(directory: folder)
        h.link.now = { h.clock }
        h.gemma([
            "type": "gemma", "state": "ready",
            "memory": [
                "level": "warning", "reclaimable_bytes": 6_000_000_000, "swap_free_bytes": 0, "disk_free_bytes": 0,
                "need_bytes": 3_600_000_000, "ok": true, "reason": NSNull(),
            ] as [String: Any],
        ])
        XCTAssertEqual(h.controller.memory.level, .warning, "the engine's reading")
        h.clock = h.clock.addingTimeInterval(4.5)
        h.monitor.sampleNow()
        XCTAssertEqual(h.controller.memory.level, .normal, "stale: the bar's own sample")
    }

    // MARK: Pause, Resume, Stop, Dismiss

    func test_pause_stops_sending_spans_and_releases_the_model() throws {
        let folder = try recording("bn1", language: "bn", mic: 150)
        let h = Harness(meetings: meetings)
        h.transcriber.enqueue(directory: folder)
        XCTAssertEqual(h.spans.count, 1)
        let before = h.sent.count
        h.controller.pause()
        XCTAssertEqual(h.controller.status?.state, .paused)
        XCTAssertEqual(h.releases, 1)
        // the engine answers the span in flight "released"
        h.answer(h.spans[0], error: "meeting model released")
        // an answer that did come back (the release lost the race) is kept, and nothing new goes
        let after = Array(h.sent[before...])
        XCTAssertEqual(after.filter { $0["cmd"] as? String == "gemma_release" }.count, 1)
        XCTAssertEqual(after.filter { $0["cmd"] as? String == "meeting_span" }.count, 0)
        XCTAssertTrue(h.transcriber.isPaused)
        XCTAssertTrue(h.cleaner.isPaused)
        XCTAssertTrue(h.actions.isPaused)
        // a second pause does nothing
        h.controller.pause()
        XCTAssertEqual(h.releases, 1)
    }

    func test_a_released_error_while_paused_requeues_the_item_without_failing_the_meeting() async throws {
        let folder = try recording("bn1", language: "bn", mic: 150)
        let h = Harness(meetings: meetings)
        h.transcriber.enqueue(directory: folder)
        h.controller.pause()
        h.answer(h.spans[0], error: "meeting model released")
        guard case .running = h.transcriber.jobs["bn1"] else {
            return XCTFail("still running, not failed: \(String(describing: h.transcriber.jobs["bn1"]))")
        }
        XCTAssertNil(MeetingTranscriptProgress.load(from: folder)?.error)
        XCTAssertEqual(MeetingTranscriptProgress.load(from: folder)?.mic.cursor, 0, "nothing skipped")
        XCTAssertEqual(h.controller.status?.state, .paused)

        // not paused: the same error is an ordinary failure
        let other = try recording("bn2", language: "bn", mic: 150)
        let plain = Harness(meetings: meetings)
        plain.transcriber.enqueue(directory: other)
        plain.answer(plain.spans[0], error: "meeting model released")
        XCTAssertEqual(plain.transcriber.jobs["bn2"], .failed("meeting model released"))

        // the cleaner: a released chunk while paused is put back and asked again on resume, and
        // counts as no failure (two would make it "runtime error")
        let cleaning = try transcribed("bn3", language: "bn")
        let c = Harness(meetings: meetings)
        c.controller.refresh()
        c.controller.pause()  // nothing running yet: does nothing
        XCTAssertFalse(c.controller.isPaused)
        XCTAssertTrue(c.cleaner.enqueue(directory: cleaning))
        await waitUntil("first chunk asked") { c.completions.count == 1 }
        c.controller.pause()
        XCTAssertTrue(c.controller.isPaused)
        let first = c.completions[0]
        c.llm.handle(["type": "llm_complete", "id": first["id"] as! String, "error": "meeting model released"])
        await settle()
        XCTAssertEqual(c.completions.count, 1, "nothing asked while paused")
        guard case .running = c.cleaner.jobs["bn3"] else { return XCTFail("not failed") }
        c.llmReply = { command in
            ["type": "llm_complete", "id": command["id"] as! String, "text": command["user"] as! String]
        }
        c.controller.resume()
        await waitUntil("cleaned") { c.finishedCleanups == ["bn3"] }
        XCTAssertEqual(c.completions[1]["user"] as? String, first["user"] as? String, "the same chunk again")
        let cleaned = try XCTUnwrap(CleanedTranscript.load(from: cleaning))
        XCTAssertEqual(cleaned.rawChunks, 0, "no chunk counted as a runtime error")
    }

    func test_resume_sends_the_same_span_again() throws {
        let folder = try recording("bn1", language: "bn", mic: 150)
        let h = Harness(meetings: meetings)
        h.transcriber.enqueue(directory: folder)
        let first = h.spans[0]
        h.controller.pause()
        h.answer(first, error: "meeting model released")
        XCTAssertEqual(h.spans.count, 1)
        h.controller.resume()
        XCTAssertEqual(h.controller.status?.state, .running)
        XCTAssertEqual(h.spans.count, 2)
        let again = h.spans[1]
        XCTAssertEqual(again["id"] as? String, first["id"] as? String)
        XCTAssertEqual(again["start_sample"] as? Int64, first["start_sample"] as? Int64)
        XCTAssertEqual(again["end_sample"] as? Int64, first["end_sample"] as? Int64)
        XCTAssertFalse(h.transcriber.isPaused)
        // a second resume does nothing
        h.controller.resume()
        XCTAssertEqual(h.spans.count, 2)
    }

    func test_stop_marks_the_meeting_not_finished_and_it_does_not_restart_at_launch() throws {
        let folder = try recording("bn1", language: "bn", mic: 150)
        let h = Harness(meetings: meetings)
        h.transcriber.enqueue(directory: folder)
        h.answer(h.spans[0])
        let cursor = try XCTUnwrap(MeetingTranscriptProgress.load(from: folder)).mic.cursor
        XCTAssertGreaterThan(cursor, 0)
        XCTAssertEqual(h.spans.count, 2)
        h.controller.stop()
        XCTAssertEqual(h.stopped, ["bn1"])
        XCTAssertNil(h.controller.status, "stopped: hidden, not \"Done\"")
        XCTAssertTrue(h.scheduled.isEmpty)
        XCTAssertNil(h.transcriber.jobs["bn1"])
        XCTAssertTrue(h.transcriber.isIdle)
        XCTAssertEqual(h.releases, 1, "the model is released")
        let saved = try XCTUnwrap(MeetingTranscriptProgress.load(from: folder))
        XCTAssertEqual(saved.error, MeetingProcessingText.stopped)
        XCTAssertEqual(saved.error, "Stopped. Transcribe again to continue.")
        XCTAssertEqual(saved.mic.cursor, cursor, "the cursor is kept")
        // the late answer to the span in flight changes nothing
        h.answer(h.spans[1])
        XCTAssertEqual(h.spans.count, 2)
        XCTAssertEqual(MeetingTranscriptProgress.load(from: folder)?.mic.cursor, cursor)

        // the next launch does not restart it
        let launch = Harness(meetings: meetings)
        MeetingPipeline.resume(
            transcriber: launch.transcriber, cleaner: launch.cleaner, actions: launch.actions, meetings: meetings)
        XCTAssertTrue(launch.spans.isEmpty)
        XCTAssertNil(launch.controller.status)
        // Notes offers Transcribe with the stopped text, not a crash failure
        let state = NoteTranscriptState.resolve(
            transcript: nil, job: nil, savedError: saved.error, recording: false)
        XCTAssertEqual(state, .stopped)
        XCTAssertEqual(
            NoteTranscriptState.resolve(transcript: nil, job: nil, savedError: "boom", recording: false), .failed("boom"))
        // the Transcribe button resumes from the saved cursor
        launch.transcriber.enqueue(directory: folder)
        XCTAssertEqual(launch.spans.count, 1)
        XCTAssertEqual(launch.spans[0]["start_sample"] as? Int64, cursor)
        XCTAssertNil(MeetingTranscriptProgress.load(from: folder)?.error)

        // a meeting queued behind the running one is removed by Stop and not started
        let a = try recording("2026-a", language: "en", mic: 150)
        let b = try recording("2026-b", language: "en", mic: 150)
        let q = Harness(meetings: meetings)
        q.transcriber.enqueue(directory: a)
        q.transcriber.enqueue(directory: b)
        XCTAssertEqual(q.transcriber.jobs["2026-b"], .queued)
        q.transcriber.stop(meetingID: "2026-b")
        XCTAssertNil(q.transcriber.jobs["2026-b"])
        XCTAssertEqual(MeetingTranscriptProgress.load(from: b)?.error, MeetingProcessingText.stopped)
        XCTAssertEqual(q.controller.status?.queued, 0)
        while let span = q.spans.last, q.transcriber.jobs["2026-a"] != nil {
            q.answer(span)
        }
        XCTAssertTrue(q.transcriber.isIdle, "b never started")
        XCTAssertFalse(q.spans.contains { ($0["id"] as? String)?.hasPrefix("2026-b") == true })
    }

    func test_stop_releases_the_model_before_the_next_meeting_is_sent() throws {
        let a = try recording("2026-a", language: "bn", mic: 150)
        let b = try recording("2026-b", language: "bn", mic: 150)
        let h = Harness(meetings: meetings)
        h.transcriber.enqueue(directory: a)
        h.transcriber.enqueue(directory: b)
        XCTAssertEqual(h.controller.status?.queued, 1)
        let before = h.sent.count
        h.controller.stop()
        let after = h.sent[before...].compactMap { $0["cmd"] as? String }
        XCTAssertEqual(after, ["gemma_release", "meeting_span"], "the release cannot cut the next meeting short")
        XCTAssertEqual(h.controller.status?.meetingID, "2026-b")
        XCTAssertEqual(h.controller.status?.state, .running)
    }

    func test_stop_cancels_cleaning_and_actions_too() async throws {
        // cleaning, with a chunk in flight
        let cleaning = try transcribed("bn1", language: "bn")
        let h = Harness(meetings: meetings)
        XCTAssertTrue(h.cleaner.enqueue(directory: cleaning))
        await waitUntil("asked") { h.completions.count == 1 }
        XCTAssertEqual(h.controller.status?.stage, .cleaning)
        h.controller.stop()
        XCTAssertNil(h.controller.status)
        XCTAssertTrue(h.cleaner.isIdle)
        XCTAssertNil(h.cleaner.jobs["bn1"])
        XCTAssertEqual(MeetingCleanupProgress.load(from: cleaning)?.error, MeetingProcessingText.cleanupStopped)
        let id = h.completions[0]["id"] as! String
        h.llm.handle(["type": "llm_complete", "id": id, "text": h.completions[0]["user"] as! String])
        await settle()
        XCTAssertEqual(h.completions.count, 1, "nothing more is asked")
        XCTAssertTrue(h.failedCleanups.isEmpty, "a stop is not a failure: no hand-off to the action step")
        XCTAssertTrue(h.actions.isIdle)
        XCTAssertNil(CleanedTranscript.load(from: cleaning))
        XCTAssertEqual(MeetingCleanupProgress.load(from: cleaning)?.error, MeetingProcessingText.cleanupStopped)
        XCTAssertEqual(h.stopped, ["bn1"])

        // finding action items, with a window in flight
        let finding = try transcribed("bn2", language: "bn")
        h.actions.enqueue(directory: finding)
        await waitUntil("window asked") { h.completions.count == 2 }
        XCTAssertEqual(h.controller.status?.stage, .findingActions)
        h.controller.stop()
        XCTAssertNil(h.controller.status)
        XCTAssertTrue(h.actions.isIdle)
        XCTAssertEqual(MeetingActionsProgress.load(from: finding)?.error, MeetingProcessingText.actionsStopped)
        await settle()
        XCTAssertEqual(h.completions.count, 2)
        XCTAssertNil(MeetingActionsFile.load(from: finding))

        // neither restarts at the next launch
        let launch = Harness(meetings: meetings)
        launch.cleaner.resumePending(in: meetings)
        launch.actions.resumePending(in: meetings)
        await settle()
        XCTAssertTrue(launch.completions.isEmpty)
        XCTAssertTrue(launch.cleaner.isIdle && launch.actions.isIdle)
    }

    func test_pause_on_the_english_path_stops_spans_without_releasing_the_gemma_model_when_it_is_not_loaded() throws {
        let folder = try recording("en1", language: "en", mic: 150)
        let h = Harness(meetings: meetings)
        h.transcriber.enqueue(directory: folder)
        XCTAssertEqual(h.spans.count, 1)
        XCTAssertNil(h.spans[0]["engine"], "the dictation model")
        h.controller.pause()
        XCTAssertEqual(h.controller.status?.state, .paused)
        XCTAssertEqual(h.releases, 0, "nothing of Gemma's to unload")
        // the span in flight finishes normally and is kept; no next span goes
        h.answer(h.spans[0])
        XCTAssertEqual(h.spans.count, 1)
        XCTAssertGreaterThan(MeetingTranscriptProgress.load(from: folder)?.mic.cursor ?? 0, 0)
        h.controller.resume()
        XCTAssertEqual(h.spans.count, 2)
        XCTAssertEqual(h.releases, 0)
    }

    func test_dismiss_hides_a_finished_or_failed_status() async throws {
        let folder = try recording("en1", language: "en", mic: 10)
        // no model installed: an English meeting ends with its transcript (no action step)
        let h = Harness(meetings: meetings, gemmaReady: false)
        h.transcriber.enqueue(directory: folder)
        h.controller.dismiss()
        XCTAssertNotNil(h.controller.status, "dismiss does nothing while it runs")
        h.answer(h.spans[0])
        await settle()
        XCTAssertEqual(h.controller.status?.state, .finished)
        XCTAssertEqual(h.controller.status.map { MeetingProcessingText.stage($0, memory: nil) }, "Done")
        h.controller.dismiss()
        XCTAssertNil(h.controller.status)

        let broken = try recording("en2", language: "en", mic: 10)
        h.transcriber.enqueue(directory: broken)
        h.answer(h.spans.last!, error: "the speech model stopped")
        await settle()
        XCTAssertEqual(h.controller.status?.state, .failed("the speech model stopped"))
        XCTAssertEqual(h.controller.status?.meetingID, "en2")
        // a failure stays until dismissed
        for work in h.scheduled { work.work() }
        XCTAssertEqual(h.controller.status?.state, .failed("the speech model stopped"))
        h.controller.pause()
        h.controller.stop()
        XCTAssertEqual(h.releases, 0)
        XCTAssertEqual(h.controller.status?.state, .failed("the speech model stopped"))
        h.controller.dismiss()
        XCTAssertNil(h.controller.status)
    }

    func test_the_panel_hides_a_few_seconds_after_finished() async throws {
        let folder = try recording("en1", language: "en", mic: 10)
        let h = Harness(meetings: meetings, gemmaReady: false)
        h.transcriber.enqueue(directory: folder)
        h.answer(h.spans[0])
        await settle()
        XCTAssertEqual(h.controller.status?.state, .finished)
        XCTAssertEqual(h.controller.status?.fraction, 1)
        XCTAssertEqual(h.scheduled.map(\.delay), [4])
        h.scheduled[0].work()
        XCTAssertNil(h.controller.status)

        // a new job inside the 4 s: the old timer does not hide it
        let next = try recording("en2", language: "en", mic: 10)
        let other = try recording("en3", language: "en", mic: 10)
        h.transcriber.enqueue(directory: next)
        h.answer(h.spans.last!)
        await settle()
        XCTAssertEqual(h.controller.status?.state, .finished)
        let stale = h.scheduled.last!
        h.transcriber.enqueue(directory: other)
        XCTAssertEqual(h.controller.status?.meetingID, "en3")
        stale.work()
        XCTAssertEqual(h.controller.status?.state, .running)
    }

    // MARK: Review fixes: the hand-off during a pause, a quick Pause and Resume, held failures

    func test_a_pause_holds_the_hand_off_to_cleanup_and_resume_starts_it() async throws {
        let folder = try recording("en1", language: "en", mic: 10)
        let adapter = RecordingAdapter()
        let h = Harness(meetings: meetings, adapter: adapter)
        h.transcriber.enqueue(directory: folder)
        XCTAssertEqual(h.spans.count, 1, "the last (only) span is in flight")
        h.controller.pause()
        XCTAssertEqual(h.releases, 0, "the dictation model: nothing to release")
        h.answer(
            h.spans[0],
            sentences: [
                ["start": 1.0, "end": 3.0, "text": "We ship the release on Friday."],
                ["start": 4.0, "end": 6.0, "text": "Omar writes the notes."],
            ])
        XCTAssertNotNil(MeetingTranscript.load(from: folder), "the transcript is written")
        await settle()
        XCTAssertEqual(adapter.started, 0, "no cleanup starts while paused")
        XCTAssertEqual(adapter.asked, 0)
        XCTAssertTrue(h.completions.isEmpty, "no action-item request either")
        XCTAssertEqual(h.cleaner.jobs["en1"], .queued, "handed on, waiting")
        XCTAssertEqual(h.controller.status?.state, .paused)
        XCTAssertEqual(h.controller.status?.stage, .cleaning)
        XCTAssertTrue(h.controller.isPaused)
        XCTAssertFalse(h.statuses.contains { $0?.state == .finished }, "no \"Done\" flashed")
        XCTAssertTrue(h.scheduled.isEmpty, "no hide timer armed")
        h.controller.resume()
        await waitUntil("the cleanup runs") { adapter.asked > 0 }
        XCTAssertEqual(adapter.started, 1)
    }

    func test_a_pause_holds_the_hand_off_after_the_last_gemma_cleanup_chunk() async throws {
        let folder = try transcribed("bn1", language: "bn", turns: 2)
        let transcript = try XCTUnwrap(MeetingTranscript.load(from: folder))
        XCTAssertEqual(MeetingCleanupChunker.chunks(transcript.turns, language: "bn").count, 1)
        let h = Harness(meetings: meetings)
        XCTAssertTrue(h.cleaner.enqueue(directory: folder))
        await waitUntil("the last chunk asked") { h.completions.count == 1 }
        h.controller.pause()
        XCTAssertEqual(h.releases, 1)
        // the answer beat the release
        let chunk = h.completions[0]
        h.llm.handle(["type": "llm_complete", "id": chunk["id"] as! String, "text": chunk["user"] as! String])
        await waitUntil("cleaned") { h.finishedCleanups == ["bn1"] }
        await settle()
        XCTAssertEqual(h.completions.count, 1, "no action-item window is asked while paused")
        XCTAssertEqual(h.actions.jobs["bn1"], .queued)
        XCTAssertEqual(h.controller.status?.state, .paused)
        XCTAssertEqual(h.controller.status?.stage, .findingActions)
        XCTAssertFalse(h.statuses.contains { $0?.state == .finished })
        h.controller.resume()
        await waitUntil("the action step starts") { h.completions.count == 2 }
        XCTAssertEqual(h.releases, 1)
    }

    func test_a_quick_pause_and_resume_before_the_released_answer_puts_the_item_back_once() async throws {
        // the transcriber
        let folder = try recording("bn1", language: "bn", mic: 150)
        let h = Harness(meetings: meetings)
        h.transcriber.enqueue(directory: folder)
        let first = h.spans[0]
        h.controller.pause()
        h.controller.resume()
        XCTAssertEqual(h.spans.count, 1, "the span is still in flight: nothing re-sent yet")
        h.answer(first, error: "meeting model released")
        guard case .running = h.transcriber.jobs["bn1"] else { return XCTFail("not failed") }
        XCTAssertNil(MeetingTranscriptProgress.load(from: folder)?.error)
        XCTAssertEqual(h.spans.count, 2, "re-sent exactly once")
        XCTAssertEqual(h.spans[1]["id"] as? String, first["id"] as? String)
        XCTAssertEqual(h.spans[1]["start_sample"] as? Int64, first["start_sample"] as? Int64)
        // a second "released" with no release pending is an ordinary failure
        h.answer(h.spans[1], error: "meeting model released")
        XCTAssertEqual(h.transcriber.jobs["bn1"], .failed("meeting model released"))

        // the cleaner
        let cleaning = try transcribed("bn2", language: "bn")
        let c = Harness(meetings: meetings)
        XCTAssertTrue(c.cleaner.enqueue(directory: cleaning))
        await waitUntil("chunk asked") { c.completions.count == 1 }
        let chunk = c.completions[0]
        c.controller.pause()
        c.controller.resume()
        c.llmReply = { command in
            ["type": "llm_complete", "id": command["id"] as! String, "text": command["user"] as! String]
        }
        c.llm.handle(["type": "llm_complete", "id": chunk["id"] as! String, "error": "meeting model released"])
        await waitUntil("cleaned") { c.finishedCleanups == ["bn2"] }
        XCTAssertEqual(c.completions[1]["user"] as? String, chunk["user"] as? String, "the same chunk, once")
        XCTAssertEqual(c.completions.filter { $0["user"] as? String == chunk["user"] as? String }.count, 2)
        XCTAssertEqual(try XCTUnwrap(CleanedTranscript.load(from: cleaning)).rawChunks, 0, "no runtime error")

        // the action step
        let finding = try transcribed("bn3", language: "bn")
        let a = Harness(meetings: meetings)
        a.actions.enqueue(directory: finding)
        await waitUntil("window asked") { a.completions.count == 1 }
        let window = a.completions[0]
        a.controller.pause()
        a.controller.resume()
        a.llm.handle(["type": "llm_complete", "id": window["id"] as! String, "error": "meeting model released"])
        await waitUntil("asked again") { a.completions.count == 2 }
        XCTAssertEqual(a.completions[1]["user"] as? String, window["user"] as? String)
        guard case .running = a.actions.jobs["bn3"] else { return XCTFail("not failed") }
        // with no release pending the same text is an ordinary failure
        a.llm.handle(
            ["type": "llm_complete", "id": a.completions[1]["id"] as! String, "error": "meeting model released"])
        await waitUntil("failed") { a.actions.jobs["bn3"] == .failed("meeting model released") }
        XCTAssertEqual(a.completions.count, 2)
    }

    func test_a_failure_stays_until_dismissed_while_other_meetings_go_on() async throws {
        let a = try recording("2026-a", language: "en", mic: 10)
        let b = try recording("2026-b", language: "en", mic: 150)
        let h = Harness(meetings: meetings, gemmaReady: false)
        h.transcriber.enqueue(directory: a)
        h.transcriber.enqueue(directory: b)
        XCTAssertEqual(h.controller.status?.queued, 1)
        h.answer(h.spans[0], error: "the speech model stopped")
        await settle()
        let failed = try XCTUnwrap(h.controller.status)
        XCTAssertEqual(failed.meetingID, "2026-a")
        XCTAssertEqual(failed.state, .failed("the speech model stopped"))
        XCTAssertEqual(failed.queued, 1, "+1 queued")
        XCTAssertEqual(MeetingProgressView.buttons(for: failed), [.dismiss])
        // b goes on underneath; the card does not move on
        XCTAssertTrue(h.spans.last.map { ($0["id"] as? String)?.hasPrefix("2026-b") == true } ?? false)
        h.answer(h.spans.last!)
        await settle()
        XCTAssertEqual(h.controller.status?.meetingID, "2026-a")
        for work in h.scheduled { work.work() }
        XCTAssertEqual(h.controller.status?.state, .failed("the speech model stopped"))
        h.controller.dismiss()
        XCTAssertEqual(h.controller.status?.meetingID, "2026-b")
        XCTAssertEqual(h.controller.status?.state, .running)
    }

    func test_stopped_cleanup_and_action_steps_have_their_own_muted_notes_lines() throws {
        XCTAssertEqual(MeetingProcessingText.stopped, "Stopped. Transcribe again to continue.")
        XCTAssertEqual(MeetingProcessingText.cleanupStopped, "Stopped. Clean up to continue.")
        XCTAssertEqual(MeetingProcessingText.actionsStopped, "Stopped. Find action items to continue.")
        let transcript = MeetingTranscript(
            model: "m", createdAt: "",
            turns: [.init(startSeconds: 0, endSeconds: 1, speaker: .me, text: "We ship on Friday.")])
        XCTAssertEqual(
            NoteCleanupState.resolve(
                transcript: transcript, cleaned: nil, job: nil, savedError: MeetingProcessingText.cleanupStopped),
            .stopped)
        XCTAssertEqual(
            NoteCleanupState.resolve(transcript: transcript, cleaned: nil, job: nil, savedError: "boom"), .failed("boom"))
        XCTAssertEqual(
            NoteActionsState.resolve(
                transcript: transcript, file: nil, job: nil, gemma: .ready,
                savedError: MeetingProcessingText.actionsStopped),
            .stopped)
        XCTAssertEqual(
            NoteActionsState.resolve(transcript: transcript, file: nil, job: nil, gemma: .ready, savedError: "boom"),
            .offer(needsModel: false))
        // Notes reads the action step's marker from its progress file
        let folder = try transcribed("m1", language: "en")
        var progress = MeetingActionsProgress()
        progress.error = MeetingProcessingText.actionsStopped
        try progress.save(to: folder)
        let note = MeetingNote.loadAll(from: meetings).first { $0.id == "m1" }
        XCTAssertEqual(note?.actionsError, MeetingProcessingText.actionsStopped)
    }

    func test_the_card_grows_with_a_long_failure_and_the_waiting_bar_steps_slowly() {
        XCTAssertLessThanOrEqual(1 / MeetingProgressView.indeterminateStep, 4, "at most 4 updates a second")
        func failed(_ message: String) -> MeetingProcessingStatus {
            MeetingProcessingStatus(
                meetingID: "m", title: "Zoom", stage: .cleaning, state: .failed(message), fraction: nil, queued: 0)
        }
        let long = String(
            repeating: "Not enough free memory and swap to load the language model; close some apps. ", count: 3)
        let inner = MeetingProgressPanel.width - 2 * MeetingProgressPanel.padding.width
        let text = MeetingProgressPanel.textHeight(
            long, font: MeetingProgressPanel.stageFont, width: inner, lines: nil)
        let line = MeetingProgressPanel.textHeight("Ag", font: MeetingProgressPanel.stageFont, width: inner, lines: 1)
        XCTAssertGreaterThanOrEqual(text, line * 4, "four lines or more")
        let size = MeetingProgressPanel.size(for: failed(long), memoryText: MemoryLine.veryTight)
        XCTAssertGreaterThan(size.height, 134, "4 lines of error plus 2 of memory")
        XCTAssertGreaterThanOrEqual(
            size.height,
            text + MeetingProgressPanel.titleHeight + 2 * MeetingProgressPanel.padding.height
                + 2 * MeetingProgressPanel.spacing)
        XCTAssertLessThanOrEqual(size.height, MeetingProgressPanel.maxHeight)
        let huge = MeetingProgressPanel.size(for: failed(String(repeating: long, count: 10)))
        XCTAssertEqual(huge.height, MeetingProgressPanel.maxHeight)
        XCTAssertEqual(MeetingProgressPanel.size(for: failed("x")).height, 100)
        // a running card with the longest memory line stays 320 x 100
        let running = MeetingProcessingStatus(
            meetingID: "m", title: "Zoom", stage: .transcribing, state: .running, fraction: 0.5, queued: 0)
        XCTAssertEqual(MeetingProgressPanel.size(for: running, memoryText: MemoryLine.veryTight).height, 100)
        // the tall card is still placed inside a notched screen and a second display
        for visible in [CGRect(x: 0, y: 70, width: 1512, height: 875), CGRect(x: -1920, y: 0, width: 1840, height: 1055)]
        {
            let frame = MeetingProgressPanel.frame(visible: visible, size: size)
            XCTAssertTrue(visible.contains(frame))
            XCTAssertEqual(frame.maxY, visible.maxY - 12)
        }
    }

    // MARK: The panel

    func test_panel_frame_is_top_right_below_the_menu_bar_and_inside_the_visible_frame() {
        let size = MeetingProgressPanel.size(for: nil)
        XCTAssertEqual(size, CGSize(width: 320, height: 100))
        let screens: [CGRect] = [
            // 1440 x 900 with a 25 pt menu bar
            CGRect(x: 0, y: 0, width: 1440, height: 875),
            // a notched 14" MacBook Pro: 1512 x 982, 37 pt menu bar, Dock at the bottom
            CGRect(x: 0, y: 70, width: 1512, height: 875),
            // a second display left of the main one, Dock on its right
            CGRect(x: -1920, y: 0, width: 1840, height: 1055),
            // a display above the main one
            CGRect(x: 200, y: 900, width: 2560, height: 1415),
        ]
        for visible in screens {
            let frame = MeetingProgressPanel.frame(visible: visible, size: size)
            XCTAssertEqual(frame.size, size)
            XCTAssertEqual(frame.maxX, visible.maxX - 12, "\(visible)")
            XCTAssertEqual(frame.maxY, visible.maxY - 12, "below the menu bar: \(visible)")
            XCTAssertTrue(visible.contains(frame), "\(visible)")
        }
        // a failure's text makes it taller, still inside
        let failed = MeetingProcessingStatus(
            meetingID: "m", title: "Zoom", stage: .transcribing,
            state: .failed("The meeting model stopped unexpectedly; tap Retry"), fraction: nil, queued: 0)
        let tall = MeetingProgressPanel.size(for: failed)
        XCTAssertEqual(tall.width, 320)
        XCTAssertGreaterThan(tall.height, 100)
        let visible = screens[1]
        XCTAssertTrue(visible.contains(MeetingProgressPanel.frame(visible: visible, size: tall)))
    }

    func test_the_panel_never_takes_focus() {
        let panel = MeetingProgressPanel()
        XCTAssertFalse(panel.canBecomeKey)
        XCTAssertFalse(panel.canBecomeMain)
        XCTAssertTrue(panel.styleMask.contains(.nonactivatingPanel))
        XCTAssertEqual(panel.level.rawValue, NSWindow.Level.normal.rawValue + 1)
        XCTAssertTrue(panel.collectionBehavior.contains(.canJoinAllSpaces))
        XCTAssertTrue(panel.collectionBehavior.contains(.stationary))
        XCTAssertFalse(panel.isMovable)
        XCTAssertFalse(panel.hidesOnDeactivate)
    }

    /// Each state as the panel draws it, offscreen (PHONON_RENDER_DIR writes the PNGs).
    func test_the_panel_renders_offscreen_for_each_state() throws {
        let running = MeetingProcessingStatus(
            meetingID: "m", title: "Zoom", stage: .transcribing, state: .running, fraction: 0.42, queued: 1)
        var cases: [(String, MeetingProcessingStatus, MemoryLine)] = [
            ("running", running, MemoryLine.make(level: .normal, reclaimableBytes: 8 << 30, modelLoaded: true)),
            ("warning", running, MemoryLine.make(level: .warning, reclaimableBytes: 8 << 30, modelLoaded: true)),
            ("critical", running, MemoryLine.make(level: .critical, reclaimableBytes: 8 << 30, modelLoaded: true)),
        ]
        var paused = running
        paused.state = .paused
        paused.queued = 0
        cases.append(("paused", paused, MemoryLine.make(level: .normal, reclaimableBytes: nil, modelLoaded: false)))
        var memory = running
        memory.state = .waitingForMemory
        memory.fraction = nil
        memory.stage = .cleaning
        cases.append(("memory", memory, MemoryLine.make(level: .warning, reclaimableBytes: nil, modelLoaded: false)))
        var done = running
        done.state = .finished
        done.fraction = 1
        done.queued = 0
        cases.append(("finished", done, MemoryLine.make(level: .normal, reclaimableBytes: nil, modelLoaded: false)))
        var failed = running
        failed.state = .failed("Not enough free memory and swap to load the language model (needs about 3.6 GB, has about 2.1 GB). Close some apps and tap Retry.")
        failed.fraction = nil
        failed.queued = 0
        cases.append(("failed", failed, MemoryLine.make(level: .normal, reclaimableBytes: nil, modelLoaded: false)))
        let blocked = GemmaMemory(
            level: .warning, reclaimableBytes: 1_200_000_000, swapFreeBytes: 500_000_000, diskFreeBytes: 0,
            needBytes: 3_600_000_000, ok: false, reason: "low_ram")
        for (name, status, line) in cases {
            let size = MeetingProgressPanel.size(for: status)
            let view = MeetingProgressView(
                status: status, memory: line, engineMemory: name == "memory" ? blocked : nil,
                onPause: {}, onResume: {}, onStop: {}, onDismiss: {})
            let host = NSHostingView(rootView: view.environment(\.colorScheme, .dark))
            host.appearance = NSAppearance(named: .darkAqua)
            host.frame = CGRect(origin: .zero, size: size)
            let window = NSWindow(contentRect: host.frame, styleMask: [.borderless], backing: .buffered, defer: false)
            window.isReleasedWhenClosed = false
            window.contentView = host
            host.layoutSubtreeIfNeeded()
            RunLoop.main.run(until: Date().addingTimeInterval(0.05))
            let rep = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
            host.cacheDisplay(in: host.bounds, to: rep)
            XCTAssertGreaterThanOrEqual(rep.pixelsWide, Int(size.width), name)
            if let output = ProcessInfo.processInfo.environment["PHONON_RENDER_DIR"] {
                let data = try XCTUnwrap(rep.representation(using: .png, properties: [:]))
                try data.write(to: URL(fileURLWithPath: output).appendingPathComponent("progress-\(name).png"))
            }
        }
        // the buttons each state offers
        XCTAssertEqual(MeetingProgressView.buttons(for: running), [.pause, .stop])
        XCTAssertEqual(MeetingProgressView.buttons(for: paused), [.resume, .stop])
        XCTAssertEqual(MeetingProgressView.buttons(for: memory), [.pause, .stop])
        XCTAssertEqual(MeetingProgressView.buttons(for: done), [.dismiss])
        XCTAssertEqual(MeetingProgressView.buttons(for: failed), [.dismiss])
    }
}
