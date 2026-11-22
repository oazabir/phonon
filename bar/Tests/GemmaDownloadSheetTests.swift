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
        let model = GemmaDownloadSheetModel(reason: .language("Bengali"), state: .absent)
        XCTAssertEqual(
            model.body, "Transcribing Bengali needs a 3.4 GB language model on this Mac. Download now?")
        XCTAssertEqual(model.primaryTitle, "Download")
        XCTAssertEqual(model.secondaryTitle, "Use English")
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
    }

    func testTheSheetShowsProgressWhileDownloading() {
        let model = GemmaDownloadSheetModel(reason: .language("Bengali"), state: .downloading(0.425))
        XCTAssertNil(model.primaryTitle, "the download is already running")
        XCTAssertEqual(model.progress, 0.425)
        XCTAssertEqual(model.progressText, "Downloading… 43%")
        XCTAssertEqual(model.secondaryTitle, "Use English")
        XCTAssertTrue(model.opens)
        XCTAssertEqual(
            GemmaDownloadSheetModel(reason: .actionItems, state: .downloading(0)).progressText,
            "Downloading… 0%")
    }

    func testTheSheetShowsTheErrorWithRetry() {
        let model = GemmaDownloadSheetModel(reason: .language("Bengali"), state: .error("no space left"))
        XCTAssertEqual(model.errorText, "no space left")
        XCTAssertEqual(model.primaryTitle, "Retry")
        XCTAssertEqual(model.secondaryTitle, "Use English")
        XCTAssertNil(model.progressText)
    }

    func testTheSheetOpensOnlyWhereThereIsSomethingToDownload() {
        for (state, opens) in [
            (GemmaState.unknown, true), (.absent, true), (.downloading(0.1), true), (.loading, true),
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
}
