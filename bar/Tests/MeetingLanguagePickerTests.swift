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
        // a code the table no longer has still shows something
        XCTAssertEqual(MeetingLanguagePickerModel(selection: "xx", physicalMemory: 16 * gib).chipTitle, "xx")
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

    func testRetranscribingKeepsTheOldTranscriptUntilTheNewOneIsComplete() throws {
        // Limitation, on purpose: "Transcribe in..." is offered only for a meeting without a
        // transcript. Asked anyway for one that has it, the store does nothing: the transcript
        // and the metadata stay as they were, nothing is queued, so the old transcript can never
        // be replaced by a half-finished one. (Re-transcribing is deferred.)
        let note = try writeNote("meeting_done", language: "en", transcript: true)
        let transcriptFile = note.directory.appendingPathComponent(MeetingTranscript.fileName)
        let before = try Data(contentsOf: transcriptFile)
        let metadataBefore = try Data(contentsOf: note.directory.appendingPathComponent("metadata.json"))
        var withTranscript = note
        withTranscript.transcript = try JSONDecoder().decode(
            MeetingTranscript.self, from: Data(contentsOf: transcriptFile))
        var queued = 0
        store.onTranscribeMeeting = { _ in queued += 1 }
        store.transcribeMeeting(withTranscript, language: "bn", physicalMemory: 16 * gib)
        XCTAssertEqual(queued, 0)
        XCTAssertEqual(try Data(contentsOf: transcriptFile), before)
        XCTAssertEqual(try Data(contentsOf: note.directory.appendingPathComponent("metadata.json")), metadataBefore)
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
