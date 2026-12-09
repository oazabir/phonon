import XCTest

@testable import PhononBar

/// Synthetic mixes for call-echo detection (SPEC "Meeting notes", speaker echo): a known "owner" signal plus a
/// delayed, attenuated, filtered copy of a "call" signal on the mic, and the clean call on the
/// system track.
final class CallEchoTests: XCTestCase {
    static let rate = 48_000
    static let seconds = 12.0

    /// Deterministic noise.
    struct Noise {
        var state: UInt64
        mutating func next() -> Float {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            z ^= z >> 31
            return Float(Double(z >> 11) / Double(1 << 53)) * 2 - 1
        }
    }

    /// Speech-like: noise through two resonances, under a 3-5 Hz syllable envelope, present
    /// only in `segments` (seconds).
    static func talker(
        seed: UInt64, formants: [Double], syllableHz: Double, segments: [ClosedRange<Double>],
        count: Int = Int(seconds * Double(rate))
    ) -> [Float] {
        var noise = Noise(state: seed)
        var out = [Float](repeating: 0, count: count)
        let fs = Double(rate)
        var states = formants.map { _ in (0.0, 0.0) }
        for i in 0..<count {
            let t = Double(i) / fs
            let input = Double(noise.next())
            var y = 0.0
            for (j, f) in formants.enumerated() {
                let r = 0.995
                let a1 = -2 * r * cos(2 * Double.pi * f / fs)
                let a2 = r * r
                let v = input - a1 * states[j].0 - a2 * states[j].1
                states[j] = (v, states[j].0)
                y += v * 0.002
            }
            let syllable = 0.5 - 0.5 * cos(2 * Double.pi * syllableHz * t)
            let on = segments.contains { $0.contains(t) } ? 1.0 : 0.0
            out[i] = Float(y * syllable * on)
        }
        return out
    }

    /// What the mic hears of the call through speakers: delayed, low-passed, a reflection, quieter.
    static func leak(_ call: [Float], delaySeconds: Double, gainDB: Double) -> [Float] {
        let delay = Int(delaySeconds * Double(rate))
        let reflection = Int(0.008 * Double(rate))
        let g = Float(pow(10, gainDB / 20))
        var out = [Float](repeating: 0, count: call.count)
        var lowpass: Float = 0
        for i in 0..<call.count {
            let direct = i >= delay ? call[i - delay] : 0
            let bounce = i >= delay + reflection ? call[i - delay - reflection] : 0
            lowpass = 0.5 * lowpass + 0.5 * (direct + 0.3 * bounce)
            out[i] = g * lowpass
        }
        return out
    }

    static func add(_ a: [Float], _ b: [Float]) -> [Float] { zip(a, b).map { $0 + $1 } }

    static func energy(_ x: [Float], _ range: ClosedRange<Double>) -> Double {
        let lo = Int(range.lowerBound * Double(rate))
        let hi = min(x.count, Int(range.upperBound * Double(rate)))
        return x[lo..<hi].reduce(0) { $0 + Double($1) * Double($1) }
    }

    static func db(_ ratio: Double) -> Double { 10 * log10(max(ratio, 1e-30)) }

    // call only 0-3 s, owner only 3-6 s, both 6-9 s, call only 9-12 s
    static let callSegments: [ClosedRange<Double>] = [0...3, 6...12]
    static let ownerSegments: [ClosedRange<Double>] = [3...9]
    static let owner: [Float] = talker(
        seed: 1, formants: [520, 1_480], syllableHz: 4, segments: ownerSegments)
    static let call: [Float] = talker(
        seed: 2, formants: [730, 2_240], syllableHz: 3.3, segments: callSegments)

    /// Writes a two-track meeting and returns its folder and metadata.
    static func meeting(mic: [Float], system: [Float], micOffset: Int64 = 0, systemOffset: Int64 = 0)
        throws -> (URL, MeetingMetadata)
    {
        let folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("phonon-echo-\(UUID().uuidString)", isDirectory: true)
        var micChunks: [MeetingChunk] = []
        var systemChunks: [MeetingChunk] = []
        let micWriter = try ChunkedWavWriter(directory: folder.appendingPathComponent("mic"), sampleRate: rate) {
            micChunks.append($0)
        }
        let systemWriter = try ChunkedWavWriter(directory: folder.appendingPathComponent("system"), sampleRate: rate) {
            systemChunks.append($0)
        }
        try micWriter.append(mic)
        try micWriter.finish()
        try systemWriter.append(system)
        try systemWriter.finish()
        var metadata = MeetingMetadata(id: "m", startedAt: "2026-11-09T12:00:00Z", startedHostNs: 0)
        metadata.sampleRate = rate
        metadata.micChunks = micChunks
        metadata.systemChunks = systemChunks
        metadata.micStartOffsetSamples = micOffset
        metadata.systemStartOffsetSamples = systemOffset
        return (folder, metadata)
    }

    /// Whether any mic span of the meeting is found to hold the call.
    static func heard(mic: [Float], system: [Float], micOffset: Int64 = 0, systemOffset: Int64 = 0) throws -> Bool {
        let (folder, metadata) = try meeting(
            mic: mic, system: system, micOffset: micOffset, systemOffset: systemOffset)
        defer { try? FileManager.default.removeItem(at: folder) }
        var cursor: Int64 = 0
        while let span = MeetingSpanPlanner.next(
            track: .mic, chunks: metadata.micChunks, cursor: cursor, rate: metadata.sampleRate)
        {
            if MeetingEcho.heard(span: span, metadata: metadata, directory: folder) { return true }
            cursor = span.endSample
        }
        return false
    }

    func testACallPlayedThroughTheSpeakersIsHeard() throws {
        for (delay, gain) in [(0.037, -12.0), (0.120, -6.0), (0.012, -20.0)] {
            let mic = Self.add(Self.owner, Self.leak(Self.call, delaySeconds: delay, gainDB: gain))
            XCTAssertTrue(try Self.heard(mic: mic, system: Self.call), "delay \(delay) gain \(gain)")
        }
    }

    func testTimelineOffsetsAreHonoured() throws {
        // The system track starts 0.25 s after the mic: its sample 0 sits at mic sample 12,000.
        let mic = Self.add(Self.owner, Self.leak(Self.call, delaySeconds: 0.03, gainDB: -10))
        let late = Array(Self.call[12_000...])
        XCTAssertTrue(try Self.heard(mic: mic, system: late, micOffset: 0, systemOffset: 12_000))
    }

    func testNoEchoWithoutAMatchingReference() throws {
        let n = 7 * Self.rate
        let owner = Array(Self.owner[0..<n])
        let call = Array(Self.call[0..<n])
        // Headphones: the call never reaches the mic.
        XCTAssertFalse(try Self.heard(mic: owner, system: call))
        // A reference that is some other sound than what leaked.
        let other = Self.talker(
            seed: 9, formants: [610, 1_900], syllableHz: 3.7, segments: Self.callSegments, count: n)
        let mic = Self.add(owner, Self.leak(call, delaySeconds: 0.04, gainDB: -10))
        XCTAssertFalse(try Self.heard(mic: mic, system: other))
        // Misaligned by 2 s, beyond the delays looked at.
        let shifted = [Float](repeating: 0, count: 96_000) + call.dropLast(96_000)
        XCTAssertFalse(try Self.heard(mic: mic, system: shifted))
        // A silent system track.
        XCTAssertFalse(try Self.heard(mic: mic, system: [Float](repeating: 0, count: call.count)))
    }

    func testNoEchoForSystemSpansOrAReanchoredClock() throws {
        let mic = Self.add(Self.owner, Self.leak(Self.call, delaySeconds: 0.04, gainDB: -10))
        var (folder, metadata) = try Self.meeting(mic: mic, system: Self.call)
        defer { try? FileManager.default.removeItem(at: folder) }
        let micSpan = try XCTUnwrap(
            MeetingSpanPlanner.next(track: .mic, chunks: metadata.micChunks, cursor: 0, rate: 48_000))
        XCTAssertTrue(MeetingEcho.heard(span: micSpan, metadata: metadata, directory: folder))
        let systemSpan = try XCTUnwrap(
            MeetingSpanPlanner.next(track: .system, chunks: metadata.systemChunks, cursor: 0, rate: 48_000))
        XCTAssertFalse(MeetingEcho.heard(span: systemSpan, metadata: metadata, directory: folder))
        metadata.systemDiscontinuities = [MeetingDiscontinuity(sample: 100, hostNs: 1, jumpNs: 50_000_000)]
        XCTAssertFalse(MeetingEcho.heard(span: micSpan, metadata: metadata, directory: folder))
        metadata.systemDiscontinuities = nil
        metadata.micStartOffsetSamples = nil
        XCTAssertFalse(MeetingEcho.heard(span: micSpan, metadata: metadata, directory: folder))
    }

    /// A meeting folder with echo on the mic, and where its transcript files go.
    private func echoMeeting(language: String? = nil) throws -> (folder: URL, out: URL) {
        let mic = Self.add(Self.owner, Self.leak(Self.call, delaySeconds: 0.04, gainDB: -10))
        var (folder, metadata) = try Self.meeting(mic: mic, system: Self.call)
        metadata.language = language
        let out = FileManager.default.temporaryDirectory
            .appendingPathComponent("phonon-echo-out-\(UUID().uuidString)", isDirectory: true)
        try JSONEncoder().encode(metadata).write(to: folder.appendingPathComponent("metadata.json"))
        addTeardownBlock {
            try? FileManager.default.removeItem(at: folder)
            try? FileManager.default.removeItem(at: out)
        }
        return (folder, out)
    }

    /// A transcriber whose echo analyses are held, to be run by hand.
    @MainActor
    private final class Held {
        var sent: [[String: Any]] = []
        var analyses: [(() -> Bool, (Bool) -> Void)] = []
        let transcriber = MeetingTranscriber()

        init(out: URL) {
            transcriber.outputDirectory = { out.appendingPathComponent($0.lastPathComponent) }
            transcriber.send = { [unowned self] in sent.append($0) }
            transcriber.runAnalysis = { [unowned self] in analyses.append(($0, $1)) }
        }

        func finishAnalysis(_ index: Int) { analyses[index].1(analyses[index].0()) }
    }

    @MainActor
    func testAMicSpanWaitsForItsAnalysisAndGoesOutAsRecorded() throws {
        let (folder, out) = try echoMeeting()
        let held = Held(out: out)
        held.transcriber.enqueue(directory: folder)
        held.transcriber.setEngineReady(true)
        XCTAssertTrue(held.sent.isEmpty, "the mic span waits for its analysis")
        XCTAssertEqual(held.analyses.count, 1)
        // The engine restarts while the analysis runs: the span is planned again.
        held.transcriber.setEngineReady(false)
        held.transcriber.setEngineReady(true)
        XCTAssertEqual(held.analyses.count, 2)
        held.finishAnalysis(0)
        XCTAssertTrue(held.sent.isEmpty, "a result for the older plan is dropped")
        held.finishAnalysis(1)
        XCTAssertEqual(held.sent.count, 1)
        XCTAssertEqual(held.sent[0]["start_sample"] as? Int64, 0)
        XCTAssertNil(held.sent[0]["mute"], "the audio is not muted")
        XCTAssertNil(held.sent[0]["engine"], "English stays on Parakeet")
    }

    @MainActor
    func testAnEchoMarksTheMeeting() throws {
        let (folder, out) = try echoMeeting()
        let held = Held(out: out)
        held.transcriber.enqueue(directory: folder)
        held.transcriber.setEngineReady(true)
        held.finishAnalysis(0)
        let id = try XCTUnwrap(held.sent.first?["id"] as? String)
        held.transcriber.handle(["type": "meeting_span", "id": id, "sentences": []])
        let saved = try XCTUnwrap(
            MeetingTranscriptProgress.load(from: out.appendingPathComponent(folder.lastPathComponent)))
        XCTAssertEqual(saved.echoHeard, true)
    }

    @MainActor
    func testAMeetingAlreadyMarkedIsNotAnalysedAgain() throws {
        let (folder, out) = try echoMeeting()
        let output = out.appendingPathComponent(folder.lastPathComponent)
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        var progress = MeetingTranscriptProgress()
        progress.echoHeard = true
        try progress.save(to: output)
        let held = Held(out: out)
        held.transcriber.enqueue(directory: folder)
        held.transcriber.setEngineReady(true)
        XCTAssertTrue(held.analyses.isEmpty)
        XCTAssertEqual(held.sent.count, 1)
    }

    @MainActor
    func testAPauseDuringTheAnalysisSendsNothingUntilResume() throws {
        let (folder, out) = try echoMeeting()
        let held = Held(out: out)
        held.transcriber.enqueue(directory: folder)
        held.transcriber.setEngineReady(true)
        held.transcriber.isPaused = true
        held.finishAnalysis(0)
        XCTAssertTrue(held.sent.isEmpty)
        held.transcriber.isPaused = false
        XCTAssertEqual(held.analyses.count, 2)
        held.finishAnalysis(1)
        XCTAssertEqual(held.sent.count, 1)
    }

    @MainActor
    func testAStopDuringTheAnalysisSendsNothing() throws {
        let (folder, out) = try echoMeeting()
        let held = Held(out: out)
        held.transcriber.enqueue(directory: folder)
        held.transcriber.setEngineReady(true)
        held.transcriber.stop(meetingID: folder.lastPathComponent)
        held.finishAnalysis(0)
        XCTAssertTrue(held.sent.isEmpty)
    }

    @MainActor
    func testAGemmaMeetingKeepsItsOwnMuteRanges() throws {
        let (folder, out) = try echoMeeting(language: "es")
        let held = Held(out: out)
        held.transcriber.enqueue(directory: folder)
        held.transcriber.setEngineReady(true)
        held.finishAnalysis(0)
        XCTAssertEqual(held.sent.first?["engine"] as? String, "gemma")
        XCTAssertEqual(
            (held.sent.first?["mute"] as? [[String: Any]])?.count, 0, "no dictations, and echo is not muted")
    }

    /// Whether the thread a `@Sendable` stand-in ran on was the main one.
    private final class ThreadNote: @unchecked Sendable {
        private let lock = NSLock()
        private var value: Bool?
        var wasMain: Bool? { lock.withLock { value } }
        func note() { lock.withLock { value = Thread.isMainThread } }
    }

    @MainActor
    func testTheAnalysisRunsOffTheMainThreadAndTheSendOnIt() throws {
        let (folder, out) = try echoMeeting()
        var sent: [[String: Any]] = []
        let analysedOnMain = ThreadNote()
        let transcriber = MeetingTranscriber()
        transcriber.outputDirectory = { out.appendingPathComponent($0.lastPathComponent) }
        transcriber.echoHeard = { span, metadata, directory in
            analysedOnMain.note()
            return MeetingEcho.heard(span: span, metadata: metadata, directory: directory)
        }
        transcriber.send = {
            XCTAssertTrue(Thread.isMainThread)
            sent.append($0)
        }
        transcriber.enqueue(directory: folder)
        transcriber.setEngineReady(true)
        let deadline = Date().addingTimeInterval(30)
        while sent.isEmpty, Date() < deadline {
            RunLoop.main.run(until: Date().addingTimeInterval(0.01))
        }
        XCTAssertEqual(analysedOnMain.wasMain, false)
        XCTAssertEqual(sent.count, 1)
        XCTAssertNil(sent.first?["mute"])
    }

    func test48kIsAveragedTo16k() {
        XCTAssertEqual(CallEchoDetector.to16k([1, 2, 3, 4, 5, 6, 7], rate: 48_000), [2, 5])
    }
}
