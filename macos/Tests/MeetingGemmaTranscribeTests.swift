import XCTest

@testable import PhononBar

/// The bar's side of Gemma meeting transcripts: the per-meeting language, the span command the
/// engine gets for a language Parakeet cannot do, and what comes back.
@MainActor
final class MeetingGemmaTranscribeTests: XCTestCase {
    private var directory: URL!

    override func setUpWithError() throws {
        directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("phonon-gemma-transcribe-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: directory)
    }

    private func chunks(_ seconds: Int, firstHostNs: UInt64? = nil) -> [MeetingChunk] {
        (0..<(seconds / 5)).map { index in
            MeetingChunk(
                index: index, file: ChunkedWavWriter.fileName(index),
                startSample: Int64(index * 5_000), sampleCount: 5_000,
                startHostNs: index == 0 ? firstHostNs : nil)
        }
    }

    /// A meeting folder at 1 kHz: mic of `mic` seconds whose sample 0 is at host 1 s, a call
    /// track of `system` seconds, and a dictation from host 11 s to 12.5 s (mic seconds 10 to
    /// 11.5).
    private func writeMeeting(
        _ id: String, language: String?, mic: Int = 20, system: Int = 0, dictated: Bool = true
    ) throws -> URL {
        let folder = directory.appendingPathComponent("Meetings/\(id)", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        var metadata = MeetingMetadata(id: id, startedAt: "2026-11-17T12:00:00Z", startedHostNs: 0)
        metadata.sampleRate = 1_000
        metadata.micChunks = chunks(mic, firstHostNs: 1_000_000_000)
        metadata.systemChunks = chunks(system)
        metadata.micStartOffsetSamples = 0
        metadata.systemStartOffsetSamples = 0
        metadata.language = language
        if dictated {
            metadata.dictations = [MeetingDictation(startHostNs: 11_000_000_000, endHostNs: 12_500_000_000)]
        }
        try JSONEncoder().encode(metadata).write(to: folder.appendingPathComponent("metadata.json"))
        return folder
    }

    private func answer(
        _ command: [String: Any], sentences: [[String: Any]] = [], model: String = "gemma-test"
    ) -> [String: Any] {
        ["type": "meeting_span", "id": command["id"] as! String, "sentences": sentences, "model": model]
    }

    private func makeTranscriber(_ sent: @escaping (([String: Any]) -> Void)) -> MeetingTranscriber {
        let transcriber = MeetingTranscriber()
        transcriber.send = sent
        transcriber.setEngineReady(true)
        return transcriber
    }

    // MARK: The language on the meeting

    func testMetadataWithoutLanguageReadsAsEn() throws {
        let old = """
            {"schema_version":2,"id":"m","started_at":"2026-11-01T00:00:00Z","started_host_ns":0,
            "system_source":"screencapturekit","sample_rate":48000,"chunk_seconds":30,
            "mic_chunks":[],"system_chunks":[]}
            """
        let decoded = try JSONDecoder().decode(MeetingMetadata.self, from: Data(old.utf8))
        XCTAssertNil(decoded.language)
        XCTAssertEqual(decoded.effectiveLanguage, "en")

        var metadata = MeetingMetadata(id: "m", startedAt: "x", startedHostNs: 0)
        XCTAssertFalse(String(decoding: try JSONEncoder().encode(metadata), as: UTF8.self).contains("\"language\""))
        metadata.language = "bn"
        let encoded = try JSONEncoder().encode(metadata)
        XCTAssertTrue(String(decoding: encoded, as: UTF8.self).contains("\"language\":\"bn\""))
        let back = try JSONDecoder().decode(MeetingMetadata.self, from: encoded)
        XCTAssertEqual(back.language, "bn")
        XCTAssertEqual(back.effectiveLanguage, "bn")
    }

    func testDictationSampleRangesAreWidenedLikeTheWordFilterAndExactIntegers() throws {
        let folder = try writeMeeting("meeting_ranges", language: "bn")
        let metadata = try JSONDecoder().decode(
            MeetingMetadata.self, from: Data(contentsOf: folder.appendingPathComponent("metadata.json")))
        XCTAssertEqual(metadata.dictationWindows(), [10.0...11.5])
        // 10.0 - 0.1 s and 11.5 + 0.1 s at 1 kHz
        XCTAssertEqual(metadata.dictationSampleRanges(), [Int64(9_900)..<Int64(11_600)])

        var none = metadata
        none.dictations = nil
        XCTAssertEqual(none.dictationSampleRanges(), [])

        // a dictation at the very start cannot reach before sample 0
        var early = metadata
        early.dictations = [MeetingDictation(startHostNs: 1_020_000_000, endHostNs: 1_500_000_000)]
        XCTAssertEqual(early.dictationSampleRanges(), [Int64(0)..<Int64(600)])
    }

    // MARK: The command

    func testGemmaMeetingSendsEngineLanguageAndMuteForTheMicTrack() throws {
        let folder = try writeMeeting("meeting_bn", language: "bn", mic: 20, system: 10)
        var sent: [[String: Any]] = []
        let transcriber = makeTranscriber { sent.append($0) }
        transcriber.enqueue(directory: folder)

        XCTAssertEqual(sent.count, 1)
        let mic = sent[0]
        XCTAssertEqual(mic["cmd"] as? String, "meeting_span")
        XCTAssertEqual(mic["id"] as? String, "meeting_bn:mic:0")
        XCTAssertEqual(mic["engine"] as? String, "gemma")
        XCTAssertEqual(mic["language"] as? String, "bn")
        let mute = try XCTUnwrap(mic["mute"] as? [[String: Any]])
        XCTAssertEqual(mute.count, 1)
        XCTAssertEqual(mute[0]["start_sample"] as? Int64, 9_900)
        XCTAssertEqual(mute[0]["end_sample"] as? Int64, 11_600)
        XCTAssertEqual(Set(mute[0].keys), ["start_sample", "end_sample"])
        XCTAssertEqual(mic["start_sample"] as? Int64, 0)
        XCTAssertEqual(mic["end_sample"] as? Int64, 20_000)

        // the call track has no dictations: an empty list, still sent
        transcriber.handle(answer(mic))
        XCTAssertEqual(sent.count, 2)
        XCTAssertEqual(sent[1]["id"] as? String, "meeting_bn:system:0")
        XCTAssertEqual(sent[1]["engine"] as? String, "gemma")
        XCTAssertEqual(sent[1]["language"] as? String, "bn")
        XCTAssertEqual((sent[1]["mute"] as? [[String: Any]])?.count, 0)
    }

    func testAGemmaSpanMovesOnToItsEndWithEverySentenceKept() throws {
        // a 100 s call track: the first span is 60 s and does not reach the end of the run
        let folder = try writeMeeting("meeting_gb", language: "bn", mic: 0, system: 100, dictated: false)
        var sent: [[String: Any]] = []
        let transcriber = makeTranscriber { sent.append($0) }
        transcriber.enqueue(directory: folder)
        XCTAssertEqual(sent.count, 1)
        XCTAssertEqual(sent[0]["end_sample"] as? Int64, 60_000)
        // its last sentence "ends at the cut": Parakeet's would be given back, Gemma's is not
        transcriber.handle(answer(sent[0], sentences: [
            ["start": 1.0, "end": 20.0, "text": "এক।"], ["start": 52.0, "end": 59.8, "text": "দুই"],
        ]))
        XCTAssertEqual(sent.count, 2)
        XCTAssertEqual(sent[1]["start_sample"] as? Int64, 60_000, "the next span starts at the end")
        transcriber.handle(answer(sent[1], sentences: [["start": 1.0, "end": 2.0, "text": "তিন।"]]))
        let transcript = try XCTUnwrap(MeetingTranscript.load(from: folder))
        XCTAssertEqual(transcript.turns.map(\.text), ["এক। দুই তিন।"])
    }

    func testAnEnglishSpanStillGivesBackItsCutSentence() throws {
        let folder = try writeMeeting("meeting_en_gb", language: nil, mic: 0, system: 100, dictated: false)
        var sent: [[String: Any]] = []
        let transcriber = makeTranscriber { sent.append($0) }
        transcriber.enqueue(directory: folder)
        transcriber.handle(answer(sent[0], sentences: [
            ["start": 1.0, "end": 20.0, "text": "One."], ["start": 52.0, "end": 59.8, "text": "Two"],
        ], model: "parakeet"))
        XCTAssertEqual(sent[1]["start_sample"] as? Int64, 51_850, "0.15 s before the sentence it gives back")
    }

    func testAutoAndOtherLanguagesTakeTheGemmaPath() throws {
        for code in ["auto", "hi"] {
            let folder = try writeMeeting("meeting_\(code)", language: code, dictated: false)
            var sent: [[String: Any]] = []
            let transcriber = makeTranscriber { sent.append($0) }
            transcriber.enqueue(directory: folder)
            XCTAssertEqual(sent.first?["engine"] as? String, "gemma")
            XCTAssertEqual(sent.first?["language"] as? String, code)
            XCTAssertEqual((sent.first?["mute"] as? [[String: Any]])?.count, 0)
        }
    }

    func testEnglishMeetingSendsTheOldCommandUnchanged() throws {
        for language in [nil, "en"] {
            let id = "meeting_en_\(language ?? "none")"
            let folder = try writeMeeting(id, language: language)
            var sent: [[String: Any]] = []
            let transcriber = makeTranscriber { sent.append($0) }
            transcriber.enqueue(directory: folder)

            let wav = folder.appendingPathComponent("mic", isDirectory: true)
            let expected: [String: Any] = [
                "cmd": "meeting_span", "id": "\(id):mic:0",
                "chunks": (0..<4).map {
                    [
                        "path": wav.appendingPathComponent(ChunkedWavWriter.fileName($0)).path,
                        "start_sample": Int64($0 * 5_000),
                    ] as [String: Any]
                },
                "start_sample": Int64(0), "end_sample": Int64(20_000),
            ]
            XCTAssertEqual(sent.count, 1)
            XCTAssertTrue(
                NSDictionary(dictionary: sent[0]).isEqual(to: expected),
                "an English meeting's command keeps today's exact keys: \(sent[0])")
        }
    }

    // MARK: The answer

    func testGemmaSentencesSkipTheDictationWordFilter() throws {
        let spoken: [[String: Any]] = [
            ["start": 2.0, "end": 3.0, "text": "Before."],
            ["start": 10.2, "end": 11.0, "text": "During."],
        ]
        var texts: [String: [String]] = [:]
        for language in ["bn", "en"] {
            let folder = try writeMeeting("meeting_filter_\(language)", language: language)
            var sent: [[String: Any]] = []
            var finished = false
            let transcriber = makeTranscriber { sent.append($0) }
            transcriber.onFinished = { _ in finished = true }
            transcriber.enqueue(directory: folder)
            transcriber.handle(answer(sent[0], sentences: spoken))
            XCTAssertTrue(finished)
            let transcript = try XCTUnwrap(MeetingTranscript.load(from: folder))
            texts[language] = transcript.turns.map(\.text)
            if language == "bn" { XCTAssertEqual(transcript.model, "gemma-test") }
        }
        XCTAssertEqual(texts["bn"], ["Before. During."], "the engine already muted the dictation")
        XCTAssertEqual(texts["en"], ["Before."], "an English meeting still has its words filtered")
    }

    func testSuspectSentenceMarksTheTurnAndTheFlagIsOmittedOtherwise() throws {
        let folder = try writeMeeting("meeting_suspect", language: "bn", mic: 20, system: 10, dictated: false)
        var sent: [[String: Any]] = []
        let transcriber = makeTranscriber { sent.append($0) }
        transcriber.enqueue(directory: folder)

        transcriber.handle(
            answer(
                sent[0],
                sentences: [
                    ["start": 1.0, "end": 2.0, "text": "Clear.", "suspect": false],
                    ["start": 3.0, "end": 4.0, "text": "Murky.", "suspect": true],
                ]))
        // the progress file keeps the flag
        let progress = try XCTUnwrap(MeetingTranscriptProgress.load(from: folder))
        XCTAssertEqual(progress.mic.sentences.map(\.suspect), [nil, true], "false is not written")

        transcriber.handle(answer(sent[1], sentences: [["start": 5.0, "end": 6.0, "text": "Fine."]]))
        let transcript = try XCTUnwrap(MeetingTranscript.load(from: folder))
        XCTAssertEqual(transcript.turns.map(\.speaker), [.me, .call])
        XCTAssertEqual(transcript.turns[0].suspect, true, "one suspect sentence marks its turn")
        XCTAssertNil(transcript.turns[1].suspect)

        let json = String(
            decoding: try Data(contentsOf: folder.appendingPathComponent(MeetingTranscript.fileName)),
            as: UTF8.self)
        XCTAssertEqual(json.components(separatedBy: "\"suspect\"").count - 1, 1, "only the marked turn carries it")

        // a turn with nothing suspect never writes the key, and old files still read
        let plain = MeetingTranscript.Turn(startSeconds: 0, endSeconds: 1, speaker: .me, text: "x")
        XCTAssertFalse(String(decoding: try JSONEncoder().encode(plain), as: UTF8.self).contains("suspect"))
        let merged = TurnMerger.turns(
            mic: [TimedSentence(start: 0, end: 1, text: "ok", suspect: false)], call: [])
        XCTAssertNil(merged[0].suspect)
    }

    // MARK: Waiting for the model

    /// The merge of live transcripts (upstream) and Gemma parking: a Bangla recording that is
    /// still being recorded is never parked, even before Gemma is ready; its spans go to the
    /// engine as `gemma` spans (the engine queues them until the model is up).
    func testALiveGemmaMeetingIsNotParkedBeforeGemmaIsReady() throws {
        let folder = try writeMeeting("meeting_live_bn", language: "bn", mic: 25, system: 25, dictated: false)
        let data = try Data(contentsOf: folder.appendingPathComponent("metadata.json"))
        let metadata = try JSONDecoder().decode(MeetingMetadata.self, from: data)
        var sent: [[String: Any]] = []
        let transcriber = makeTranscriber { sent.append($0) }
        transcriber.gemmaReady = { false }

        transcriber.updateLive(directory: folder, metadata: metadata)

        XCTAssertNotEqual(transcriber.jobs["meeting_live_bn"], .waitingForModel)
        XCTAssertFalse(sent.isEmpty, "a live span was dispatched")
        XCTAssertEqual(sent.first?["engine"] as? String, "gemma")
        XCTAssertEqual(sent.first?["language"] as? String, "bn")
    }

    func testAGemmaMeetingWaitsUntilGemmaIsReady() throws {
        let folder = try writeMeeting("meeting_wait", language: "bn", dictated: false)
        var sent: [[String: Any]] = []
        var ready = false
        let transcriber = makeTranscriber { sent.append($0) }
        transcriber.gemmaReady = { ready }

        transcriber.enqueue(directory: folder)
        XCTAssertEqual(transcriber.jobs["meeting_wait"], .waitingForModel)
        XCTAssertTrue(sent.isEmpty)
        XCTAssertFalse(transcriber.isIdle)

        transcriber.gemmaStateChanged()
        XCTAssertEqual(transcriber.jobs["meeting_wait"], .waitingForModel, "still not ready")
        XCTAssertTrue(sent.isEmpty)

        ready = true
        transcriber.gemmaStateChanged()
        XCTAssertEqual(sent.count, 1)
        XCTAssertEqual(sent[0]["engine"] as? String, "gemma")
        if case .running = transcriber.jobs["meeting_wait"] {} else { XCTFail("running") }
    }

    func testEnglishMeetingsNeverWaitForTheModel() throws {
        let english = try writeMeeting("meeting_a", language: "en", dictated: false)
        let gemma = try writeMeeting("meeting_b", language: "bn", dictated: false)
        var sent: [[String: Any]] = []
        let transcriber = makeTranscriber { sent.append($0) }
        transcriber.gemmaReady = { false }

        // the Gemma meeting is first in line and waits; the English one behind it goes on
        transcriber.enqueue(directory: gemma)
        transcriber.enqueue(directory: english)
        XCTAssertEqual(transcriber.jobs["meeting_b"], .waitingForModel)
        XCTAssertEqual(sent.count, 1)
        XCTAssertEqual(sent[0]["id"] as? String, "meeting_a:mic:0")
        XCTAssertNil(sent[0]["engine"])
        if case .running = transcriber.jobs["meeting_a"] {} else { XCTFail("running") }
    }

    func testAWaitingMeetingIsNotQueuedTwiceAndTheStateReadsAsWaiting() throws {
        let folder = try writeMeeting("meeting_dup", language: "bn", dictated: false)
        var sent: [[String: Any]] = []
        var ready = false
        let transcriber = makeTranscriber { sent.append($0) }
        transcriber.gemmaReady = { ready }
        transcriber.enqueue(directory: folder)
        transcriber.enqueue(directory: folder)
        ready = true
        transcriber.gemmaStateChanged()
        XCTAssertEqual(sent.count, 1)

        XCTAssertEqual(
            NoteTranscriptState.resolve(
                transcript: nil, job: .waitingForModel, savedError: nil, recording: false),
            .waitingForModel)
    }

    // MARK: Transcribing again (replace)

    private func oldTranscript(in folder: URL, model: String = "old-model") throws -> Data {
        try MeetingTranscript(
            model: model, createdAt: "2026-11-17T12:30:00Z",
            turns: [MeetingTranscript.Turn(startSeconds: 0, endSeconds: 1, speaker: .me, text: "old words")]
        ).save(to: folder)
        return try Data(contentsOf: folder.appendingPathComponent(MeetingTranscript.fileName))
    }

    func testReplaceRunKeepsTheOldTranscriptUntilCompleteThenSwapsIt() throws {
        let folder = try writeMeeting("meeting_replace", language: "bn", mic: 10, system: 0, dictated: false)
        let old = try oldTranscript(in: folder)
        let transcriptFile = folder.appendingPathComponent(MeetingTranscript.fileName)
        let staging = folder.appendingPathComponent(MeetingTranscriber.stagingName)
        var sent: [[String: Any]] = []
        var finished: [String] = []
        let transcriber = makeTranscriber { sent.append($0) }
        transcriber.onFinished = { finished.append($0) }

        transcriber.enqueue(directory: folder)
        XCTAssertTrue(sent.isEmpty, "a plain enqueue still skips a meeting that has a transcript")

        transcriber.enqueue(directory: folder, replace: true)
        XCTAssertEqual(sent.count, 1)
        // in progress: the old file is byte for byte as it was, the work is in the staging folder
        XCTAssertEqual(try Data(contentsOf: transcriptFile), old)
        XCTAssertTrue(FileManager.default.fileExists(atPath: staging.appendingPathComponent(MeetingTranscriptProgress.fileName).path))
        XCTAssertNil(MeetingTranscriptProgress.load(from: folder), "no progress file in the meeting folder")
        XCTAssertTrue(finished.isEmpty)

        transcriber.handle(answer(sent[0], sentences: [["start": 2.0, "end": 3.0, "text": "New words."]], model: "new-model"))
        XCTAssertEqual(finished, ["meeting_replace"], "handed to cleanup as a normal finish is")
        let now = try XCTUnwrap(MeetingTranscript.load(from: folder))
        XCTAssertEqual(now.model, "new-model")
        XCTAssertEqual(now.turns.map(\.text), ["New words."])
        XCTAssertNotEqual(try Data(contentsOf: transcriptFile), old)
        XCTAssertFalse(FileManager.default.fileExists(atPath: staging.path), "staging is deleted")
        XCTAssertNil(transcriber.jobs["meeting_replace"])
    }

    func testAFailedReplaceLeavesTheOldTranscriptAndNoStaging() throws {
        let folder = try writeMeeting("meeting_replace_fail", language: "bn", mic: 10, dictated: false)
        let old = try oldTranscript(in: folder)
        var sent: [[String: Any]] = []
        var finished = 0
        let transcriber = makeTranscriber { sent.append($0) }
        transcriber.onFinished = { _ in finished += 1 }
        transcriber.enqueue(directory: folder, replace: true)
        transcriber.handle(["type": "meeting_span", "id": sent[0]["id"] as! String, "error": "model went away"])

        XCTAssertEqual(transcriber.jobs["meeting_replace_fail"], .failed("model went away"))
        XCTAssertEqual(finished, 0)
        XCTAssertEqual(try Data(contentsOf: folder.appendingPathComponent(MeetingTranscript.fileName)), old)
        XCTAssertFalse(FileManager.default.fileExists(atPath: folder.appendingPathComponent(MeetingTranscriber.stagingName).path))
        XCTAssertNil(MeetingTranscriptProgress.load(from: folder), "the meeting's own progress marker is not created either")
    }

    /// I8: a replacement whose progress cannot be saved when it starts ends its replacement
    /// (no staging left, the old language back), as any other failed replacement does.
    func testAReplacementThatCannotSaveItsProgressEndsTheReplacement() throws {
        let folder = try writeMeeting("meeting_replace_nosave", language: "bn", mic: 10, dictated: false)
        let old = try oldTranscript(in: folder)
        var sent: [[String: Any]] = []
        var ready = false
        let transcriber = makeTranscriber { sent.append($0) }
        transcriber.gemmaReady = { ready }
        transcriber.enqueue(
            directory: folder, replace: true, restoring: MeetingLanguageRestore(language: "hi"))
        XCTAssertEqual(transcriber.jobs["meeting_replace_nosave"], .waitingForModel)
        // a file where the staging folder goes: its progress cannot be saved
        let staging = folder.appendingPathComponent(MeetingTranscriber.stagingName)
        try Data("x".utf8).write(to: staging)
        ready = true
        transcriber.gemmaStateChanged()
        guard case .failed(let message)? = transcriber.jobs["meeting_replace_nosave"] else {
            return XCTFail("\(String(describing: transcriber.jobs["meeting_replace_nosave"]))")
        }
        XCTAssertTrue(message.hasPrefix("Could not save transcription progress"), message)
        XCTAssertTrue(sent.isEmpty)
        XCTAssertFalse(FileManager.default.fileExists(atPath: staging.path), "no staging left")
        XCTAssertEqual(try Data(contentsOf: folder.appendingPathComponent(MeetingTranscript.fileName)), old)
        let metadata = try JSONDecoder().decode(
            MeetingMetadata.self, from: Data(contentsOf: folder.appendingPathComponent("metadata.json")))
        XCTAssertEqual(metadata.language, "hi", "the language from before the replacement")
        // ended: a plain Transcribe now skips the meeting (it has its transcript)
        transcriber.enqueue(directory: folder)
        XCTAssertTrue(sent.isEmpty)
    }

    func testTheSwapRemovesTheCleanedCopyAndWhatCameFromTheOldTranscript() throws {
        let folder = try writeMeeting("meeting_replace_clean", language: "bn", mic: 10, dictated: false)
        _ = try oldTranscript(in: folder)
        let derived = MeetingTranscriber.derivedFiles
        XCTAssertTrue(derived.contains(CleanedTranscript.fileName))
        XCTAssertTrue(derived.contains("actions.json"))
        for name in derived { try Data("{}".utf8).write(to: folder.appendingPathComponent(name)) }
        var sent: [[String: Any]] = []
        let transcriber = makeTranscriber { sent.append($0) }
        transcriber.enqueue(directory: folder, replace: true)
        // still there while the new transcript is not complete
        for name in derived {
            XCTAssertTrue(FileManager.default.fileExists(atPath: folder.appendingPathComponent(name).path), name)
        }
        transcriber.handle(answer(sent[0], sentences: [["start": 1.0, "end": 2.0, "text": "Again."]]))
        for name in derived {
            XCTAssertFalse(FileManager.default.fileExists(atPath: folder.appendingPathComponent(name).path), name)
        }
        XCTAssertNotNil(MeetingTranscript.load(from: folder))
    }

    func testAWaitingForModelMeetingCanBeLinedUpAgainInEnglish() throws {
        let folder = try writeMeeting("meeting_switch", language: "bn", dictated: false)
        var sent: [[String: Any]] = []
        let transcriber = makeTranscriber { sent.append($0) }
        transcriber.gemmaReady = { false }
        transcriber.enqueue(directory: folder)
        XCTAssertEqual(transcriber.jobs["meeting_switch"], .waitingForModel)

        var metadata = try JSONDecoder().decode(
            MeetingMetadata.self, from: Data(contentsOf: folder.appendingPathComponent("metadata.json")))
        metadata.language = "en"
        try JSONEncoder().encode(metadata).write(to: folder.appendingPathComponent("metadata.json"))
        transcriber.enqueue(directory: folder)

        XCTAssertEqual(sent.count, 1)
        XCTAssertNil(sent[0]["engine"], "now an English job")
        if case .running = transcriber.jobs["meeting_switch"] {} else { XCTFail("running") }
        // it is no longer parked: the model arriving does not start a second run
        transcriber.gemmaReady = { true }
        transcriber.gemmaStateChanged()
        XCTAssertEqual(sent.count, 1)
    }

    // MARK: The model link and download sheet (Task 12)

    private func gemmaEvent(
        _ state: String, pct: Double = 0, msg: String = "", bytes: Int64 = GemmaModelLink.downloadBytes
    ) -> [String: Any] {
        ["type": "gemma", "state": state, "pct": pct, "bytes": bytes, "msg": msg]
    }

    func test_state_follows_gemma_events() {
        let link = GemmaModelLink()
        XCTAssertEqual(link.state, .unknown)
        var seen: [GemmaState] = []
        link.onStateChange = { seen.append($0) }

        link.handle(gemmaEvent("absent"))
        XCTAssertEqual(link.state, .absent)
        link.handle(gemmaEvent("downloading", pct: 0.425))
        XCTAssertEqual(link.state, .downloading(0.425))
        link.handle(gemmaEvent("loading", msg: "Waiting for memory"))
        XCTAssertEqual(link.state, .loading)
        XCTAssertEqual(link.message, "Waiting for memory")
        link.handle(gemmaEvent("ready", pct: 1))
        XCTAssertEqual(link.state, .ready)
        link.handle(gemmaEvent("error", msg: "no space left"))
        XCTAssertEqual(link.state, .error("no space left"))
        link.handle(gemmaEvent("too_small", msg: "Needs a Mac with 16 GB of memory"))
        XCTAssertEqual(link.state, .tooSmall)
        XCTAssertEqual(
            seen,
            [.absent, .downloading(0.425), .loading, .ready, .error("no space left"), .tooSmall])

        // the same state again is not a change; a progress step is
        link.handle(gemmaEvent("too_small"))
        XCTAssertEqual(seen.count, 6)
        link.handle(gemmaEvent("downloading", pct: 2.0))
        XCTAssertEqual(link.state, .downloading(1.0), "pct is kept in 0...1")

        // events that are not Gemma's, or that say nothing known, change nothing
        link.handle(["type": "meeting_span", "state": "absent"])
        link.handle(gemmaEvent("???"))
        link.handle(["type": "gemma"])
        XCTAssertEqual(link.state, .downloading(1.0))
        // an error without text still reads as an error
        link.handle(["type": "gemma", "state": "error"])
        if case .error(let text) = link.state { XCTAssertFalse(text.isEmpty) } else { XCTFail("error") }
    }

    func test_download_is_sent_only_by_the_button_never_by_status() {
        let link = GemmaModelLink()
        var sent: [[String: Any]] = []
        link.send = { sent.append($0) }

        link.refresh()
        XCTAssertEqual(sent.compactMap { $0["cmd"] as? String }, ["gemma_status"])
        for state in ["absent", "downloading", "loading", "ready", "error", "too_small"] {
            link.handle(gemmaEvent(state, pct: 0.1, msg: "x"))
        }
        link.release()
        XCTAssertEqual(sent.compactMap { $0["cmd"] as? String }, ["gemma_status", "gemma_release"])
        XCTAssertFalse(sent.contains { ($0["cmd"] as? String) == "gemma_fetch" }, "no fetch without a click")

        link.handle(gemmaEvent("absent"))
        link.download()
        XCTAssertEqual(sent.filter { ($0["cmd"] as? String) == "gemma_fetch" }.count, 1)
        // nothing to fetch while it downloads, once it is ready, or on a Mac too small for it
        link.handle(gemmaEvent("downloading", pct: 0.2))
        link.download()
        link.handle(gemmaEvent("ready"))
        link.download()
        link.handle(gemmaEvent("too_small"))
        link.download()
        XCTAssertEqual(sent.filter { ($0["cmd"] as? String) == "gemma_fetch" }.count, 1)
    }

    func test_too_small_hides_the_sheet_and_greys_the_languages() throws {
        let link = GemmaModelLink()
        link.handle(gemmaEvent("too_small", msg: "Needs a Mac with 16 GB of memory"))
        XCTAssertEqual(link.state, .tooSmall)
        XCTAssertFalse(GemmaDownloadSheetModel(reason: .language("Bengali"), state: link.state).opens)

        let store = NativeAppStore(supportDirectory: directory)
        store.gemmaState = link.state
        store.requestGemmaSheet(.language("Bengali"))
        XCTAssertNil(store.gemmaSheet, "no sheet on a Mac that cannot run the model")
        store.pickMeetingLanguage("bn")
        XCTAssertNil(store.gemmaSheet)

        let eightGB: UInt64 = 8 * 1024 * 1024 * 1024
        let rows = MeetingLanguagePickerModel(selection: "en", physicalMemory: eightGB).rows
        for row in rows where row.code != "en" {
            XCTAssertFalse(row.isEnabled, row.code)
            XCTAssertEqual(row.reason, "Needs a Mac with 16 GB of memory")
        }
    }

    func test_a_transcription_waits_in_waitingForModel_until_state_is_ready_then_resumes() throws {
        let folder = try writeMeeting("meeting_link", language: "bn", dictated: false)
        var sent: [[String: Any]] = []
        let link = GemmaModelLink()
        let transcriber = makeTranscriber { sent.append($0) }
        transcriber.gemmaReady = { link.state == .ready }
        link.onStateChange = { state in if state == .ready { transcriber.gemmaStateChanged() } }

        transcriber.enqueue(directory: folder)
        XCTAssertEqual(transcriber.jobs["meeting_link"], .waitingForModel)
        for state in ["absent", "downloading", "loading", "error", "too_small"] {
            link.handle(gemmaEvent(state, pct: 0.5, msg: "x"))
            XCTAssertEqual(transcriber.jobs["meeting_link"], .waitingForModel, state)
        }
        XCTAssertTrue(sent.isEmpty)

        link.handle(gemmaEvent("ready"))
        XCTAssertEqual(sent.count, 1)
        XCTAssertEqual(sent[0]["engine"] as? String, "gemma")
        if case .running = transcriber.jobs["meeting_link"] {} else { XCTFail("running") }

        // the model reporting ready again (a status poll) does not send the first span twice
        link.handle(gemmaEvent("loading"))
        link.handle(gemmaEvent("ready"))
        XCTAssertEqual(sent.count, 1)
    }
}
