import XCTest

@testable import PhononBar

/// The download sheet's words, the Notes and Settings lines for the language model, and when a
/// language pick asks to download it.
@MainActor
final class GemmaDownloadSheetTests: XCTestCase {
    private var directory: URL!
    private var store: NativeAppStore!

    override func setUpWithError() throws {
        directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("phonon-gemma-sheet-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        store = NativeAppStore(supportDirectory: directory)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: directory)
    }

    // MARK: The sheet's strings

    func testTheSheetCopyForALanguage() {
        let model = GemmaDownloadSheetModel(reason: .language("Bengali"), state: .absent, fromLanguagePick: true)
        XCTAssertEqual(
            model.body, "Transcribing Bengali needs a 3.4 GB language model on this Mac. Download now?")
        XCTAssertEqual(model.primaryTitle, "Download")
        XCTAssertEqual(model.secondaryTitle, "Use English")
        XCTAssertEqual(model.closeTitle, "Close")
        XCTAssertEqual(model.cancelAction, .close, "Esc never changes the language")
        XCTAssertEqual(model.buttons.map(\.title), ["Close", "Use English", "Download"])
        XCTAssertNil(model.progressText)
        XCTAssertNil(model.progress)
        XCTAssertNil(model.errorText)
        XCTAssertTrue(model.opens)
    }

    func testTheSizeComesFromTheDownloadBytesNotFromTheString() {
        XCTAssertEqual(GemmaModelLink.downloadBytes, 3_398_849_280)
        XCTAssertEqual(GemmaDownloadSheetModel.sizeText(GemmaModelLink.downloadBytes), "3.4 GB")
        XCTAssertEqual(GemmaDownloadSheetModel.sizeText(1_000_000_000), "1 GB")
        XCTAssertEqual(
            GemmaDownloadSheetModel(reason: .language("Hindi"), state: .absent, bytes: 1_000_000_000).body,
            "Transcribing Hindi needs a 1 GB language model on this Mac. Download now?")
    }

    func testTheActionItemsCopyIsTheSecondReason() {
        let model = GemmaDownloadSheetModel(reason: .actionItems, state: .absent)
        XCTAssertEqual(
            model.body, "Finding action items needs a 3.4 GB language model on this Mac. Download now?")
        XCTAssertEqual(model.primaryTitle, "Download")
        XCTAssertEqual(model.secondaryTitle, "Not now", "English is no way out of an action-items offer")
        XCTAssertEqual(model.cancelAction, .notNow)
        XCTAssertEqual(model.buttons.map(\.title), ["Not now", "Download"])
    }

    func testTheSheetShowsProgressWhileDownloading() {
        let model = GemmaDownloadSheetModel(reason: .language("Bengali"), state: .downloading(0.425))
        XCTAssertNil(model.primaryTitle, "the download is already running")
        XCTAssertEqual(model.progress, 0.425)
        XCTAssertEqual(model.progressText, "Downloading… 43%")
        XCTAssertNil(model.secondaryTitle)
        XCTAssertTrue(model.opens)
        // the only button while it downloads is the neutral one: the sheet hides, the download goes on
        for reason in [GemmaDownloadSheetModel.Reason.language("Bengali"), .actionItems] {
            for pick in [false, true] {
                let downloading = GemmaDownloadSheetModel(
                    reason: reason, state: .downloading(0.4), fromLanguagePick: pick)
                XCTAssertEqual(downloading.buttons, [.init(title: "Hide", action: .close)], "\(reason) \(pick)")
                XCTAssertEqual(downloading.cancelAction, .close)
            }
        }
        XCTAssertEqual(
            GemmaDownloadSheetModel(reason: .actionItems, state: .downloading(0)).progressText,
            "Downloading… 0%")
    }

    func testTheSheetShowsTheErrorWithRetry() {
        let model = GemmaDownloadSheetModel(
            reason: .language("Bengali"), state: .error("no space left"), fromLanguagePick: true)
        XCTAssertEqual(model.errorText, "no space left")
        XCTAssertEqual(model.primaryTitle, "Retry")
        XCTAssertEqual(model.secondaryTitle, "Use English")
        XCTAssertNil(model.progressText)
    }

    func testTheSheetOpensOnlyWhereThereIsSomethingToDownload() {
        for (state, opens) in [
            (GemmaState.unknown, true), (.absent, true), (.downloading(0.1), true), (.loading, false),
            (.error("x"), true), (.ready, false), (.tooSmall, false),
        ] {
            XCTAssertEqual(GemmaDownloadSheetModel(reason: .actionItems, state: state).opens, opens, "\(state)")
        }
    }

    // MARK: Notes and Settings lines

    func testTheNotesWaitLine() {
        func line(_ state: GemmaState, _ message: String = "") -> String {
            GemmaWaitLine.text(state: state, message: message)
        }
        XCTAssertEqual(line(.absent), "Waiting for the language model")
        XCTAssertEqual(line(.unknown), "Waiting for the language model")
        XCTAssertEqual(line(.loading), "Waiting for the language model")
        XCTAssertEqual(line(.downloading(0.426)), "Downloading the language model… 43%")
        XCTAssertEqual(line(.loading, "Waiting for memory"), "Waiting for memory")
        XCTAssertEqual(line(.tooSmall), "Needs a Mac with 16 GB of memory")
        XCTAssertEqual(line(.error("no space left")), "The language model could not be installed: no space left")
        XCTAssertEqual(GemmaWaitLine.downloadButtonTitle, "Download language model…")
        XCTAssertTrue(GemmaWaitLine.showsDownloadButton(.absent))
        XCTAssertTrue(GemmaWaitLine.showsDownloadButton(.error("x")))
        for state in [GemmaState.unknown, .downloading(0.3), .loading, .ready, .tooSmall] {
            XCTAssertFalse(GemmaWaitLine.showsDownloadButton(state), "\(state)")
        }
    }

    func testAWaitingMeetingResolvesToItsOwnNotesState() {
        XCTAssertEqual(
            NoteTranscriptState.resolve(transcript: nil, job: .waitingForModel, savedError: nil, recording: false),
            .waitingForModel)
        XCTAssertEqual(
            NoteTranscriptState.resolve(transcript: nil, job: .queued, savedError: nil, recording: false),
            .transcribing(progress: nil))
    }

    func testTheSettingsRow() {
        func row(_ state: GemmaState) -> (String, String?) {
            let model = GemmaSettingsRowModel(state: state)
            return (model.status, model.buttonTitle)
        }
        XCTAssertEqual(row(.absent).0, "Not installed")
        XCTAssertEqual(row(.absent).1, "Download…")
        XCTAssertEqual(row(.error("x")).0, "Not installed")
        XCTAssertEqual(row(.error("x")).1, "Download…")
        XCTAssertEqual(row(.downloading(0.426)).0, "Installing 43%")
        XCTAssertNil(row(.downloading(0.426)).1)
        XCTAssertEqual(row(.ready).0, "Installed")
        XCTAssertEqual(row(.loading).0, "Installed")
        XCTAssertNil(row(.ready).1)
        XCTAssertEqual(row(.tooSmall).0, "Needs a Mac with 16 GB of memory")
        XCTAssertNil(row(.tooSmall).1)
        XCTAssertNil(row(.unknown).1)
    }

    // MARK: When a pick asks for the download

    func testAPickInNotesOrSettingsWhileAbsentOpensTheSheet() {
        store.gemmaState = .absent
        store.pickMeetingLanguage("bn")
        XCTAssertEqual(store.settings.meetingLanguage, "bn")
        XCTAssertEqual(store.gemmaSheet?.reason, .language("Bengali"))

        store.gemmaSheet = nil
        store.pickMeetingLanguage("auto")
        XCTAssertEqual(store.gemmaSheet?.reason, .language("other languages"))
    }

    func testAPickThatNeedsNoDownloadOpensNothing() {
        store.gemmaState = .absent
        store.pickMeetingLanguage("en")
        XCTAssertNil(store.gemmaSheet, "English never needs it")
        for state in [GemmaState.ready, .loading, .downloading(0.4), .tooSmall, .unknown, .error("x")] {
            store.gemmaState = state
            store.pickMeetingLanguage("hi")
            XCTAssertNil(store.gemmaSheet, "\(state)")
        }
    }

    func testACapsuleOrPopupPickNeverOpensASheet() {
        store.gemmaState = .absent
        // the capsule and the call cards store the language this way and nothing else
        store.setMeetingLanguage("bn")
        XCTAssertEqual(store.settings.meetingLanguage, "bn")
        XCTAssertNil(store.gemmaSheet)
    }

    func testTheNotesButtonOpensTheSheetOnlyWhereItCanDownload() {
        store.gemmaState = .absent
        store.requestGemmaSheet(.language("Bengali"))
        XCTAssertNotNil(store.gemmaSheet)
        store.gemmaSheet = nil
        store.gemmaState = .ready
        store.requestGemmaSheet(.language("Bengali"))
        XCTAssertNil(store.gemmaSheet)
    }

    func testTheSheetsButtonsDownloadOrFallBackToEnglish() {
        var downloads = 0
        store.onDownloadGemma = { downloads += 1 }
        store.gemmaState = .absent
        store.pickMeetingLanguage("bn")
        let request = store.gemmaSheet
        XCTAssertNotNil(request)

        store.downloadGemmaFromSheet()
        XCTAssertEqual(downloads, 1)
        XCTAssertNotNil(store.gemmaSheet, "the sheet stays to show progress")

        store.useEnglishFromSheet()
        XCTAssertEqual(store.settings.meetingLanguage, "en")
        XCTAssertNil(store.gemmaSheet)
        XCTAssertEqual(downloads, 1)

        // the model arriving or the Mac turning out too small closes an open sheet
        store.gemmaState = .absent
        store.pickMeetingLanguage("bn")
        store.gemmaState = .ready
        store.closeGemmaSheetIfDone()
        XCTAssertNil(store.gemmaSheet)
    }

    // MARK: Final wave (I6): a neutral way out, Use English only after a pick

    func testASheetFromTheSettingsRowOrANotesRowOffersNoEnglish() {
        let model = GemmaDownloadSheetModel(reason: .forLanguage(MeetingLanguages.auto), state: .absent)
        XCTAssertNil(model.secondaryTitle)
        XCTAssertEqual(model.buttons.map(\.title), ["Close", "Download"])
    }

    func testEscFromASettingsOpenedSheetLeavesTheMeetingLanguage() {
        store.setMeetingLanguage("bn")
        store.gemmaState = .absent
        store.requestGemmaSheet(.forLanguage(MeetingLanguages.auto))  // the Settings row
        XCTAssertEqual(store.gemmaSheet?.fromLanguagePick, false)
        store.escapeGemmaSheet()
        XCTAssertNil(store.gemmaSheet)
        XCTAssertEqual(store.settings.meetingLanguage, "bn")

        // a pick's sheet: Esc closes it too, without going back to English
        store.pickMeetingLanguage("hi")
        XCTAssertEqual(store.gemmaSheet?.fromLanguagePick, true)
        store.escapeGemmaSheet()
        XCTAssertNil(store.gemmaSheet)
        XCTAssertEqual(store.settings.meetingLanguage, "hi")
    }

    func testHidingTheSheetWhileDownloadingKeepsTheDownloadAndTheLanguage() {
        var downloads = 0
        store.onDownloadGemma = { downloads += 1 }
        store.gemmaState = .absent
        store.pickMeetingLanguage("bn")
        store.performGemmaSheetAction(.download)
        store.gemmaState = .downloading(0.2)
        store.escapeGemmaSheet()
        XCTAssertNil(store.gemmaSheet)
        XCTAssertEqual(store.settings.meetingLanguage, "bn")
        XCTAssertEqual(downloads, 1)
    }

    func testLoadingHasNoDownloadButtonAndUnknownDisablesIt() {
        let loading = GemmaDownloadSheetModel(reason: .language("Bengali"), state: .loading, fromLanguagePick: true)
        XCTAssertNil(loading.primaryTitle)
        XCTAssertFalse(loading.buttons.contains { $0.action == .download })
        XCTAssertFalse(loading.opens, "installed: the sheet closes as for ready")
        let unknown = GemmaDownloadSheetModel(reason: .language("Bengali"), state: .unknown)
        XCTAssertEqual(unknown.buttons.last, .init(title: "Download", action: .download, enabled: false))
        XCTAssertTrue(GemmaDownloadSheetModel(reason: .language("Bengali"), state: .absent).primaryEnabled)
        // an open sheet closes when the state turns to loading
        store.gemmaState = .absent
        store.pickMeetingLanguage("bn")
        store.gemmaState = .loading
        store.closeGemmaSheetIfDone()
        XCTAssertNil(store.gemmaSheet)
    }

    func testAPickRefreshesTheModelStatusAndNeverFetches() {
        var refreshes = 0
        var downloads = 0
        store.onRefreshGemma = { refreshes += 1 }
        store.onDownloadGemma = { downloads += 1 }
        store.gemmaState = .absent
        store.pickMeetingLanguage("bn")
        store.pickMeetingLanguage("en")
        XCTAssertEqual(refreshes, 2)
        XCTAssertEqual(downloads, 0)
    }

    /// `gemma_fetch` is written in one place in the app's sources: `GemmaModelLink.download()`.
    func testGemmaFetchIsSentFromExactlyOnePlace() throws {
        let sources = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().appendingPathComponent("Sources")
        let files = try FileManager.default.contentsOfDirectory(at: sources, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "swift" }
        var sends = 0
        for file in files {
            let text = try String(contentsOf: file, encoding: .utf8)
            sends += text.components(separatedBy: "\"cmd\": \"gemma_fetch\"").count - 1
        }
        XCTAssertEqual(sends, 1)
    }
}
