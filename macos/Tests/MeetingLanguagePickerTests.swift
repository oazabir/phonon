import XCTest

@testable import PhononBar

private let gib: UInt64 = 1024 * 1024 * 1024

/// The language picker: what its rows show (pure model), and the start points that use the
/// remembered language (manual start, Record, the rule path, Notes "Transcribe in...").
@MainActor
final class MeetingLanguagePickerTests: XCTestCase {
    private var directory: URL!
    private var store: NativeAppStore!

    override func setUpWithError() throws {
        directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("phonon-picker-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        store = NativeAppStore(supportDirectory: directory)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: directory)
    }

    // MARK: The picker model

    func testTheChipShowsTheLanguageNameAndAutoReadsDetectForMe() {
        XCTAssertEqual(MeetingLanguagePickerModel(selection: "en", physicalMemory: 16 * gib).chipTitle, "English")
        XCTAssertEqual(MeetingLanguagePickerModel(selection: "bn", physicalMemory: 16 * gib).chipTitle, "Bengali")
        XCTAssertEqual(
            MeetingLanguagePickerModel(selection: "auto", physicalMemory: 16 * gib).chipTitle, "Detect for me")
        // a code the table does not have shows as English
        XCTAssertEqual(MeetingLanguagePickerModel(selection: "xx", physicalMemory: 16 * gib).chipTitle, "English")
    }

    func testRowsFollowTheListOrderWithEnglishFirstAndAutoLast() {
        let rows = MeetingLanguagePickerModel(selection: "en", physicalMemory: 16 * gib).rows
        XCTAssertEqual(rows.map(\.code), MeetingLanguages.all.map(\.code))
        XCTAssertEqual(rows.first?.code, "en")
        XCTAssertEqual(rows.last?.code, "auto")
        XCTAssertEqual(rows.last?.title, "Detect for me")
        XCTAssertEqual(rows.filter(\.isSelected).map(\.code), ["en"])
    }

    func testUnverifiedLanguagesAreTaggedBetaAndVerifiedOnesAreNot() throws {
        let rows = MeetingLanguagePickerModel(selection: "en", physicalMemory: 16 * gib).rows
        func row(_ code: String) throws -> MeetingLanguagePickerModel.Row {
            try XCTUnwrap(rows.first { $0.code == code })
        }
        XCTAssertNil(try row("en").tag)
        XCTAssertNil(try row("bn").tag, "Bengali is verified")
        XCTAssertEqual(try row("hi").tag, "beta")
        XCTAssertEqual(try row("auto").tag, "beta")
        for language in MeetingLanguages.all {
            XCTAssertEqual(try row(language.code).tag == "beta", !language.verified, language.code)
        }
    }

    func testAnEightGigabyteMacSeesGemmaLanguagesGreyedWithTheReason() throws {
        let model = MeetingLanguagePickerModel(selection: "en", physicalMemory: 8 * gib)
        for row in model.rows {
            let language = try XCTUnwrap(MeetingLanguages.language(row.code))
            if language.usesGemma {
                XCTAssertFalse(row.isEnabled, row.code)
                XCTAssertEqual(row.reason, "Needs a Mac with 16 GB of memory", row.code)
            } else {
                XCTAssertTrue(row.isEnabled, row.code)
                XCTAssertNil(row.reason, row.code)
            }
        }
        XCTAssertEqual(model.footnote, "Needs a Mac with 16 GB of memory")
        XCTAssertNil(model.select("bn"), "a greyed row cannot be picked")
        XCTAssertEqual(model.select("en"), "en")
    }

    func testASixteenGigabyteMacCanPickAnyRow() {
        let model = MeetingLanguagePickerModel(selection: "en", physicalMemory: 16 * gib)
        XCTAssertTrue(model.rows.allSatisfy(\.isEnabled))
        XCTAssertTrue(model.rows.allSatisfy { $0.reason == nil })
        XCTAssertNil(model.footnote)
        XCTAssertEqual(model.select("bn"), "bn")
        XCTAssertNil(model.select("zz"), "not in the list")
    }

    func testSearchNarrowsTheRowsAndFindsAliases() {
        var model = MeetingLanguagePickerModel(selection: "en", physicalMemory: 16 * gib)
        let all = model.rows.count
        model.query = "bang"
        XCTAssertEqual(model.rows.map(\.code), ["bn"], "Bangla is an alias of Bengali")
        model.query = "span"
        XCTAssertEqual(model.rows.map(\.code), ["es"])
        model.query = "zzzz"
        XCTAssertTrue(model.rows.isEmpty)
        model.query = "  "
        XCTAssertEqual(model.rows.count, all)
        model.query = "detect"
        XCTAssertEqual(model.rows.map(\.code), ["auto"], "the Auto row is found by the name it shows")
    }

    // MARK: Start points

    private func controller(memory: UInt64 = 16 * gib) -> MeetingController {
        let controller = MeetingController(store: store)
        controller.popup.headless = true
        controller.physicalMemory = memory
        return controller
    }

    func testPickingALanguageAtManualStartIsSavedAndUsed() {
        let controller = controller()
        var started: [(meeting: String, bundleID: String?, language: String)] = []
        controller.startHook = { [store] meeting, bundleID in
            started.append((meeting, bundleID, store!.settings.meetingLanguage))
        }
        XCTAssertEqual(store.settings.meetingLanguage, "en")

        controller.startManually(language: "bn")
        XCTAssertEqual(started.count, 1)
        XCTAssertEqual(started[0].meeting, MeetingController.manualName)
        XCTAssertNil(started[0].bundleID)
        XCTAssertEqual(started[0].language, "bn", "saved before the recording starts")
        XCTAssertEqual(store.settings.meetingLanguage, "bn", "and remembered")

        // the recording's metadata carries it
        let metadata = controller.makeMetadata(
            id: "m", bundleID: nil, appName: "Note taker", micDevice: nil)
        XCTAssertEqual(metadata.language, "bn")

        // no language given: the remembered one is used
        controller.startManually()
        XCTAssertEqual(started.last?.language, "bn")
        XCTAssertEqual(store.settings.meetingLanguage, "bn")
    }

    func testRecordOnThePopupSavesAndUsesTheChosenLanguage() {
        let controller = controller()
        var languages: [String] = []
        controller.startHook = { [store] _, _ in languages.append(store!.settings.meetingLanguage) }
        controller.ask(meeting: "Zoom", bundleID: "us.zoom.xos", remember: false)
        controller.record(language: "es")
        XCTAssertEqual(languages, ["es"])
        XCTAssertEqual(store.settings.meetingLanguage, "es")
    }

    func testTheChipOnACardRemembersTheLanguageWithoutChangingTheCard() {
        let controller = controller()
        controller.ask(meeting: "Zoom", bundleID: "us.zoom.xos", remember: true)
        let before = controller.flow
        XCTAssertTrue(controller.setLanguage("ar"))
        XCTAssertEqual(store.settings.meetingLanguage, "ar")
        XCTAssertEqual(controller.flow, before, "choosing a language never moves the popup")
        // Always stores the rule only; the language stays the remembered one
        var languages: [String] = []
        controller.startHook = { [store] _, _ in languages.append(store!.settings.meetingLanguage) }
        controller.choose(.always)
        XCTAssertEqual(store.settings.meetingRules.rule(for: MeetingRules.key(app: "Zoom", bundleID: "us.zoom.xos")), .always)
        XCTAssertEqual(languages, ["ar"])
        XCTAssertEqual(store.settings.meetingLanguage, "ar")
    }

    func testAnAutostartedCallUsesTheRememberedLanguage() {
        let controller = controller()
        store.setMeetingLanguage("hi")
        store.setMeetingRule(.always, for: MeetingRules.key(app: "Zoom", bundleID: "us.zoom.xos"))
        var started: [(String, String?, String)] = []
        controller.startHook = { [store] meeting, bundleID in
            started.append((meeting, bundleID, store!.settings.meetingLanguage))
        }
        let evidence = MeetingDetector.Evidence(
            microphoneHolders: ["us.zoom.xos"], frontmostBundleID: "us.zoom.xos", frontmostURL: nil,
            denylist: [])
        controller.handle(.meeting(app: "Zoom", bundleID: "us.zoom.xos"), evidence: evidence)
        XCTAssertEqual(started.count, 1, "the rule records without asking")
        XCTAssertEqual(started[0].2, "hi")
        XCTAssertEqual(controller.flow.popup, .hidden)
        XCTAssertEqual(
            controller.makeMetadata(id: "m", bundleID: "us.zoom.xos", appName: "zoom.us", micDevice: nil).language,
            "hi")
    }

    func testAutostartWithoutGemmaRecordsAndQueuesWithNoDownload() throws {
        let controller = controller()
        store.setMeetingLanguage("bn")
        store.setMeetingRule(.always, for: MeetingRules.key(app: "Zoom", bundleID: "us.zoom.xos"))
        var started = 0
        controller.startHook = { _, _ in started += 1 }
        let evidence = MeetingDetector.Evidence(
            microphoneHolders: ["us.zoom.xos"], frontmostBundleID: "us.zoom.xos", frontmostURL: nil,
            denylist: [])
        controller.handle(.meeting(app: "Zoom", bundleID: "us.zoom.xos"), evidence: evidence)
        XCTAssertEqual(started, 1, "the call records normally, with no prompt and no sheet")
        XCTAssertEqual(controller.flow.popup, .hidden)

        // its meeting, once recorded, is queued without the model
        let folder = directory.appendingPathComponent("Meetings/meeting_auto", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        var metadata = controller.makeMetadata(
            id: "meeting_auto", bundleID: "us.zoom.xos", appName: "zoom.us", micDevice: nil)
        metadata.micChunks = [
            MeetingChunk(index: 0, file: ChunkedWavWriter.fileName(0), startSample: 0, sampleCount: 5_000, startHostNs: nil)
        ]
        try JSONEncoder().encode(metadata).write(to: folder.appendingPathComponent("metadata.json"))
        var sent: [[String: Any]] = []
        let transcriber = MeetingTranscriber()
        transcriber.send = { sent.append($0) }
        transcriber.setEngineReady(true)
        transcriber.gemmaReady = { false }
        transcriber.enqueue(directory: folder)
        XCTAssertEqual(transcriber.jobs["meeting_auto"], .waitingForModel)
        XCTAssertTrue(sent.isEmpty, "no span, no fetch and no download command is sent")
    }

    func testAnEightGigabyteMacCannotPickAGemmaLanguage() {
        let controller = controller(memory: 8 * gib)
        var languages: [String] = []
        controller.startHook = { [store] _, _ in languages.append(store!.settings.meetingLanguage) }
        controller.startManually(language: "bn")
        XCTAssertEqual(languages, ["en"], "the request is ignored; the stored language is kept")
        XCTAssertEqual(store.settings.meetingLanguage, "en")
        XCTAssertFalse(controller.setLanguage("bn"))
        XCTAssertFalse(controller.setLanguage("auto"))
        XCTAssertEqual(store.settings.meetingLanguage, "en")
        // English is always allowed, and a language the table does not know never is
        XCTAssertTrue(controller.setLanguage("en"))
        let sixteen = self.controller()
        XCTAssertFalse(sixteen.setLanguage("zz"))
        XCTAssertEqual(store.settings.meetingLanguage, "en")
    }

    // MARK: Notes "Transcribe in..."

    private func writeNote(_ id: String, language: String? = nil, transcript: Bool = false) throws -> MeetingNote {
        let folder = store.meetingsDirectory.appendingPathComponent(id, isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        var metadata = MeetingMetadata(id: id, startedAt: "2026-11-17T12:00:00Z", startedHostNs: 0)
        metadata.language = language
        var object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: JSONEncoder().encode(metadata)) as? [String: Any])
        object["future_key"] = ["keep": 1]
        try JSONSerialization.data(withJSONObject: object).write(
            to: folder.appendingPathComponent("metadata.json"))
        if transcript {
            let old = MeetingTranscript(model: "old-model", createdAt: "2026-11-17T12:30:00Z", turns: [])
            try JSONEncoder().encode(old).write(to: folder.appendingPathComponent(MeetingTranscript.fileName))
        }
        return MeetingNote(metadata: metadata, directory: folder)
    }

    func testTranscribeInWritesTheLanguageKeepsOtherKeysAndQueues() throws {
        let note = try writeNote("meeting_old")
        var queued: [URL] = []
        store.onTranscribeMeeting = { queued.append($0) }
        store.transcribeMeeting(note, language: "bn", physicalMemory: 16 * gib)
        XCTAssertEqual(queued, [note.directory])
        let data = try Data(contentsOf: note.directory.appendingPathComponent("metadata.json"))
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertEqual(object["language"] as? String, "bn")
        XCTAssertEqual((object["future_key"] as? [String: Int])?["keep"], 1, "unknown keys survive")
        XCTAssertEqual(object["id"] as? String, "meeting_old")
        let decoded = try JSONDecoder().decode(MeetingMetadata.self, from: data)
        XCTAssertEqual(decoded.effectiveLanguage, "bn")
        XCTAssertEqual(store.settings.meetingLanguage, "en", "a per-meeting choice is not the remembered one")
    }

    func testTranscribeInIgnoresALanguageThisMacCannotDo() throws {
        let note = try writeNote("meeting_small")
        var queued = 0
        store.onTranscribeMeeting = { _ in queued += 1 }
        store.transcribeMeeting(note, language: "bn", physicalMemory: 8 * gib)
        store.transcribeMeeting(note, language: "zz", physicalMemory: 16 * gib)
        XCTAssertEqual(queued, 0)
        let data = try Data(contentsOf: note.directory.appendingPathComponent("metadata.json"))
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertNil(object["language"])
    }

    /// A meeting folder with chunks (so a transcriber will take it), in `language`.
    private func writeMeetingWithAudio(_ id: String, language: String?, transcript: Bool = false) throws -> MeetingNote {
        let folder = store.meetingsDirectory.appendingPathComponent(id, isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        var metadata = MeetingMetadata(id: id, startedAt: "2026-11-17T12:00:00Z", startedHostNs: 0)
        metadata.sampleRate = 1_000
        metadata.micChunks = (0..<2).map {
            MeetingChunk(index: $0, file: ChunkedWavWriter.fileName($0), startSample: Int64($0 * 5_000), sampleCount: 5_000, startHostNs: nil)
        }
        metadata.language = language
        try JSONEncoder().encode(metadata).write(to: folder.appendingPathComponent("metadata.json"))
        if transcript {
            try MeetingTranscript(model: "old-model", createdAt: "2026-11-17T12:30:00Z", turns: [])
                .save(to: folder)
        }
        return MeetingNote(metadata: metadata, directory: folder)
    }

    private func wiredTranscriber(_ sent: @escaping ([String: Any]) -> Void) -> MeetingTranscriber {
        let transcriber = MeetingTranscriber()
        transcriber.send = sent
        transcriber.setEngineReady(true)
        store.onTranscribeMeeting = { transcriber.enqueue(directory: $0) }
        store.onRetranscribeMeeting = { transcriber.enqueue(directory: $0, replace: true, restoring: $1) }
        return transcriber
    }

    func testTranscribeInOnAFinishedMeetingReplacesOnlyWhenTheNewOneIsComplete() throws {
        var note = try writeMeetingWithAudio("meeting_done", language: "en", transcript: true)
        note.transcript = MeetingTranscript.load(from: note.directory)
        let transcriptFile = note.directory.appendingPathComponent(MeetingTranscript.fileName)
        let before = try Data(contentsOf: transcriptFile)
        var sent: [[String: Any]] = []
        let transcriber = wiredTranscriber { sent.append($0) }

        store.transcribeMeeting(note, language: "bn", physicalMemory: 16 * gib)
        XCTAssertEqual(sent.count, 1, "queued as a replacement")
        XCTAssertEqual(sent[0]["language"] as? String, "bn")
        XCTAssertEqual(try Data(contentsOf: transcriptFile), before, "the old transcript is untouched while it runs")

        transcriber.handle([
            "type": "meeting_span", "id": sent[0]["id"] as! String, "model": "gemma-test",
            "sentences": [["start": 1.0, "end": 2.0, "text": "Hello."]],
        ])
        XCTAssertNotEqual(try Data(contentsOf: transcriptFile), before, "replaced once complete")
        XCTAssertEqual(MeetingTranscript.load(from: note.directory)?.model, "gemma-test")
    }

    /// I8: a "Transcribe in..." replacement that ends without its swap (stopped, failed) puts
    /// metadata.json's language back, so the old transcript's Clean up and action items keep
    /// their language.
    func testAStoppedOrFailedRetranscriptionLeavesTheLanguageAsBefore() throws {
        func language(_ note: MeetingNote) throws -> String? {
            let data = try Data(contentsOf: note.directory.appendingPathComponent("metadata.json"))
            return (try JSONSerialization.jsonObject(with: data) as? [String: Any])?["language"] as? String
        }
        // stopped
        var note = try writeMeetingWithAudio("meeting_stop", language: "en", transcript: true)
        note.transcript = MeetingTranscript.load(from: note.directory)
        var sent: [[String: Any]] = []
        var transcriber = wiredTranscriber { sent.append($0) }
        store.transcribeMeeting(note, language: "bn", physicalMemory: 16 * gib)
        XCTAssertEqual(try language(note), "bn", "the run reads its language from metadata.json")
        transcriber.stop(meetingID: "meeting_stop")
        XCTAssertEqual(try language(note), "en")

        // failed
        note = try writeMeetingWithAudio("meeting_fail", language: "hi", transcript: true)
        note.transcript = MeetingTranscript.load(from: note.directory)
        sent = []
        transcriber = wiredTranscriber { sent.append($0) }
        store.transcribeMeeting(note, language: "bn", physicalMemory: 16 * gib)
        XCTAssertEqual(try language(note), "bn")
        transcriber.handle(["type": "meeting_span", "id": sent[0]["id"] as! String, "error": "model went away"])
        XCTAssertEqual(transcriber.jobs["meeting_fail"], .failed("model went away"))
        XCTAssertEqual(try language(note), "hi")

        // a key that was absent stays absent
        note = try writeMeetingWithAudio("meeting_nokey", language: nil, transcript: true)
        note.transcript = MeetingTranscript.load(from: note.directory)
        sent = []
        transcriber = wiredTranscriber { sent.append($0) }
        store.transcribeMeeting(note, language: "bn", physicalMemory: 16 * gib)
        transcriber.stop(meetingID: "meeting_nokey")
        XCTAssertNil(try language(note))

        // swapped: the new language stays
        note = try writeMeetingWithAudio("meeting_swap", language: "en", transcript: true)
        note.transcript = MeetingTranscript.load(from: note.directory)
        sent = []
        transcriber = wiredTranscriber { sent.append($0) }
        store.transcribeMeeting(note, language: "bn", physicalMemory: 16 * gib)
        transcriber.handle([
            "type": "meeting_span", "id": sent[0]["id"] as! String, "model": "gemma-test",
            "sentences": [["start": 1.0, "end": 2.0, "text": "Hello."]],
        ])
        XCTAssertEqual(try language(note), "bn")
    }

    func testAMeetingWaitingForTheModelCanBeSwitchedToEnglishFromNotes() throws {
        let note = try writeMeetingWithAudio("meeting_wait", language: "bn")
        var sent: [[String: Any]] = []
        let transcriber = wiredTranscriber { sent.append($0) }
        transcriber.gemmaReady = { false }
        transcriber.enqueue(directory: note.directory)
        XCTAssertEqual(transcriber.jobs["meeting_wait"], .waitingForModel)
        store.meetingTranscription = transcriber.jobs

        store.transcribeMeeting(note, language: "en", physicalMemory: 8 * gib)
        XCTAssertEqual(sent.count, 1)
        XCTAssertNil(sent[0]["engine"])
        let metadata = try JSONDecoder().decode(
            MeetingMetadata.self, from: Data(contentsOf: note.directory.appendingPathComponent("metadata.json")))
        XCTAssertEqual(metadata.effectiveLanguage, "en")
    }

    func testChangingLanguageOnAFailedMeetingStartsOverButTheSameLanguageResumes() throws {
        for (language, resumes) in [("hi", false), ("bn", true)] {
            let id = "meeting_failed_\(language)"
            let note = try writeMeetingWithAudio(id, language: "bn")
            var progress = MeetingTranscriptProgress()
            progress.mic.cursor = 5_000
            progress.mic.sentences = [TimedSentence(start: 0, end: 1, text: "earlier words")]
            progress.error = "the model stopped"
            try progress.save(to: note.directory)
            // a leftover staged run goes when the language changes
            let staged = note.directory.appendingPathComponent(MeetingTranscriber.stagingName)
            try FileManager.default.createDirectory(at: staged, withIntermediateDirectories: true)

            var sent: [[String: Any]] = []
            _ = wiredTranscriber { sent.append($0) }
            store.transcribeMeeting(note, language: language, physicalMemory: 16 * gib)

            XCTAssertEqual(sent.count, 1, language)
            XCTAssertEqual(
                sent[0]["start_sample"] as? Int64, resumes ? 5_000 : 0,
                resumes ? "same language: resumes at the cursor" : "new language: from the start")
            if resumes {
                XCTAssertEqual(MeetingTranscriptProgress.load(from: note.directory)?.mic.sentences.count, 1)
            } else {
                XCTAssertTrue(MeetingTranscriptProgress.load(from: note.directory)?.mic.sentences.isEmpty ?? true)
                XCTAssertFalse(FileManager.default.fileExists(atPath: staged.path))
            }
        }
    }

    func testAStoredLanguageThisMacCannotUseNeverReachesARecording() throws {
        store.setMeetingLanguage("bn")  // from a copied settings.json
        let small = controller(memory: 8 * gib)
        XCTAssertEqual(
            small.makeMetadata(id: "m", bundleID: nil, appName: "Note taker", micDevice: nil).language, "en")
        XCTAssertEqual(
            MeetingLanguagePickerModel(selection: store.settings.meetingLanguage, physicalMemory: 8 * gib).chipTitle,
            "English")
        let shown = MeetingLanguagePickerModel(selection: "bn", physicalMemory: 8 * gib).rows
        XCTAssertEqual(shown.filter(\.isSelected).map(\.code), ["en"], "a greyed row is never shown selected")
        // and on a Mac that can, it is used
        let big = controller()
        XCTAssertEqual(
            big.makeMetadata(id: "m", bundleID: nil, appName: "Note taker", micDevice: nil).language, "bn")
    }

    func testTheTranscriberStillSkipsAMeetingThatHasATranscript() throws {
        let note = try writeNote("meeting_skip", language: "bn", transcript: true)
        var sent: [[String: Any]] = []
        let transcriber = MeetingTranscriber()
        transcriber.send = { sent.append($0) }
        transcriber.setEngineReady(true)
        transcriber.enqueue(directory: note.directory)
        XCTAssertTrue(sent.isEmpty)
        XCTAssertNil(transcriber.jobs["meeting_skip"])
    }
}
