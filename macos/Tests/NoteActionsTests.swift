import XCTest

@testable import PhononBar

/// Action items in Notes: the grouping, the copy text, the states, the "Find action items"
/// button (which opens the download sheet and never downloads itself), and the Clean up button
/// by language.
@MainActor
final class NoteActionsTests: XCTestCase {
    private var directory: URL!
    private var store: NativeAppStore!

    override func setUpWithError() throws {
        directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("phonon-note-actions-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        store = NativeAppStore(supportDirectory: directory)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: directory)
    }

    // MARK: Fixtures

    private func turns(_ starts: [Double]) -> [MeetingTranscript.Turn] {
        starts.enumerated().map { index, start in
            MeetingTranscript.Turn(
                startSeconds: start, endSeconds: start + 10, speaker: index % 2 == 0 ? .me : .call,
                text: "turn \(index)")
        }
    }

    private func item(
        _ kind: ActionItem.Kind = .action, owner: String, task: String, due: String? = nil, turn: Int
    ) -> ActionItem {
        ActionItem(kind: kind, owner: owner, task: task, due: due, turn: turn, quote: "q")
    }

    private func file(_ items: [ActionItem]) -> MeetingActionsFile {
        MeetingActionsFile(model: "gemma", language: "en", createdAt: "", items: items)
    }

    private func transcript(_ starts: [Double] = [0, 65, 760]) -> MeetingTranscript {
        MeetingTranscript(model: "m", createdAt: "", turns: turns(starts))
    }

    private func note(id: String = "m1", language: String? = nil) -> MeetingNote {
        var metadata = MeetingMetadata(id: id, startedAt: "2026-11-17T12:00:00Z", startedHostNs: 0)
        metadata.language = language
        return MeetingNote(
            metadata: metadata, directory: store.meetingsDirectory.appendingPathComponent(id, isDirectory: true))
    }

    // MARK: Grouping and the copy text

    func test_groups_follow_the_owner_order() {
        let items = [
            item(owner: "unassigned", task: "a", turn: 0),
            item(owner: "Call", task: "b", turn: 0),
            item(owner: "Priya", task: "c", turn: 0),
            item(owner: "You", task: "d", turn: 0),
            item(owner: "Bilal", task: "e", turn: 0),
            item(owner: "Priya", task: "f", turn: 0),
        ]
        let groups = NoteActionRows.rows(file(items), turns: turns([0]))
        XCTAssertEqual(groups.map(\.owner), ["You", "Priya", "Bilal", "Call", "unassigned"])
        XCTAssertEqual(groups.map(\.title), ["You", "Priya", "Bilal", "Call", "Unassigned"])
        XCTAssertEqual(groups[1].items.map(\.text), ["c", "f"], "file order inside an owner")
    }

    func test_seek_seconds_come_from_the_item_turn() {
        let items = [
            item(.action, owner: "You", task: "Send the deck", due: "Friday", turn: 2),
            item(.followup, owner: "You", task: "Check pricing", turn: 1),
            item(.action, owner: "You", task: "Lost", turn: 9),
        ]
        let rows = NoteActionRows.rows(file(items), turns: turns([0, 65, 760]))[0].items
        XCTAssertEqual(rows[0].seekSeconds, 760)
        XCTAssertEqual(rows[0].timeLabel, "from 12:40")
        XCTAssertEqual(rows[0].kindLabel, "Action")
        XCTAssertEqual(rows[0].due, "Friday")
        XCTAssertEqual(rows[1].seekSeconds, 65)
        XCTAssertEqual(rows[1].timeLabel, "from 1:05")
        XCTAssertEqual(rows[1].kindLabel, "Follow-up")
        XCTAssertNil(rows[1].due)
        XCTAssertNil(rows[2].seekSeconds, "a turn that is not there")
        XCTAssertEqual(rows[2].timeLabel, "")
        // the link's VoiceOver label
        XCTAssertEqual(rows[0].seekAccessibilityLabel, "Play from 12:40")
        XCTAssertEqual(rows[1].seekAccessibilityLabel, "Play from 1:05")
        XCTAssertNil(rows[2].seekAccessibilityLabel)
    }

    func test_a_negative_turn_has_no_seek() {
        let rows = NoteActionRows.rows(file([item(owner: "You", task: "x", turn: -1)]), turns: turns([0]))
        XCTAssertNil(rows[0].items[0].seekSeconds)
    }

    func test_empty_file_gives_no_groups_and_the_empty_state_text() {
        XCTAssertEqual(NoteActionRows.rows(file([]), turns: turns([0])), [])
        XCTAssertEqual(NoteActionRows.emptyText, "No action items found")
        XCTAssertEqual(NoteActionRows.plainText([]), "")
    }

    func test_plain_text_for_copy_lists_owner_then_items() {
        let items = [
            item(.action, owner: "unassigned", task: "Book room", turn: 0),
            item(.followup, owner: "Priya", task: "Check pricing", turn: 1),
            item(.action, owner: "Call", task: "Share notes", turn: 1),
            item(.action, owner: "You", task: "Send the deck", due: "Friday", turn: 2),
        ]
        let groups = NoteActionRows.rows(file(items), turns: turns([0, 65, 760]))
        XCTAssertEqual(
            NoteActionRows.plainText(groups),
            """
            You
            - Action: Send the deck (due: Friday) [12:40]

            Priya
            - Follow-up: Check pricing [1:05]

            Call
            - Action: Share notes [1:05]

            Unassigned
            - Action: Book room [0:00]
            """)
    }

    func test_an_item_without_a_turn_has_no_time_in_the_copy() {
        let groups = NoteActionRows.rows(file([item(owner: "You", task: "x", turn: 5)]), turns: turns([0]))
        XCTAssertEqual(NoteActionRows.plainText(groups), "You\n- Action: x")
    }

    func test_the_transcript_row_to_scroll_to() {
        let rows = [
            NoteTranscriptRows.Row(startSeconds: 0, speaker: .me, text: "a"),
            NoteTranscriptRows.Row(startSeconds: 65, speaker: .call, text: "b"),
            NoteTranscriptRows.Row(startSeconds: 760, speaker: .me, text: "c"),
        ]
        XCTAssertEqual(NoteActionRows.rowIndex(for: 65, in: rows), 1)
        XCTAssertEqual(NoteActionRows.rowIndex(for: 760, in: rows), 2)
        XCTAssertEqual(NoteActionRows.rowIndex(for: 70, in: rows), 1, "the turn that was under way")
        XCTAssertNil(NoteActionRows.rowIndex(for: 5, in: []))
    }

    func test_owners_are_normalised() {
        let items = [
            item(owner: "you", task: "a", turn: 0),
            item(owner: "Priya", task: "b", turn: 0),
            item(owner: "CALL", task: "c", turn: 0),
            item(owner: "priya", task: "d", turn: 0),
            item(owner: "Unassigned", task: "e", turn: 0),
            item(owner: "  ", task: "f", turn: 0),
            item(owner: "", task: "g", turn: 0),
            item(owner: " PRIYA ", task: "h", turn: 0),
            item(owner: "YOU", task: "i", turn: 0),
            item(owner: "unassigned", task: "j", turn: 0),
        ]
        let groups = NoteActionRows.rows(file(items), turns: turns([0]))
        XCTAssertEqual(groups.map(\.owner), ["You", "Priya", "Call", "unassigned"])
        XCTAssertEqual(groups.map(\.title), ["You", "Priya", "Call", "Unassigned"])
        XCTAssertEqual(groups[0].items.map(\.text), ["a", "i"], "you / YOU are one group")
        XCTAssertEqual(groups[1].items.map(\.text), ["b", "d", "h"], "one Priya, as first written")
        XCTAssertEqual(groups[3].items.map(\.text), ["e", "f", "g", "j"], "empty owners are unassigned")
    }

    func test_a_name_is_shown_as_first_written() {
        let groups = NoteActionRows.rows(
            file([item(owner: "priya", task: "a", turn: 0), item(owner: "Priya", task: "b", turn: 0)]),
            turns: turns([0]))
        XCTAssertEqual(groups.map(\.owner), ["priya"])
    }

    // MARK: Scroll ids

    func test_transcript_and_action_ids_never_collide() {
        let turnIDs = (0..<200).map { NoteScrollID.turn($0) }
        let actionIDs = (0..<20).flatMap { group in (0..<200).map { NoteScrollID.action(group: group, index: $0) } }
        XCTAssertEqual(Set(turnIDs).count, 200)
        XCTAssertEqual(Set(actionIDs).count, 20 * 200)
        XCTAssertTrue(Set(turnIDs).isDisjoint(with: actionIDs))
    }

    func test_the_link_scrolls_to_the_id_the_transcript_row_carries() {
        let rows = (0..<5).map { NoteTranscriptRows.Row(startSeconds: Double($0) * 10, speaker: .me, text: "t\($0)") }
        let carried = NoteScrollID.turns(rows)
        XCTAssertEqual(carried.map(\.id), (0..<5).map { NoteScrollID.turn($0) })
        let index = NoteActionRows.rowIndex(for: 30, in: rows)
        XCTAssertEqual(index.map { NoteScrollID.turn($0) }, carried[3].id)
        XCTAssertEqual(carried[3].row, rows[3])
    }

    // MARK: The state

    private func state(
        transcript: MeetingTranscript? = nil, file: MeetingActionsFile? = nil, job: MeetingActionsJob? = nil,
        gemma: GemmaState = .ready
    ) -> NoteActionsState {
        NoteActionsState.resolve(transcript: transcript, file: file, job: job, gemma: gemma)
    }

    func test_state_is_hidden_without_a_transcript() {
        XCTAssertEqual(state(), .hidden)
        XCTAssertEqual(state(gemma: .absent), .hidden)
        XCTAssertEqual(state(job: .running(0.5)), .hidden)
        XCTAssertEqual(state(transcript: MeetingTranscript(model: "m", createdAt: "", turns: [])), .hidden)
    }

    func test_state_is_finding_while_a_job_is_queued_or_running() {
        XCTAssertEqual(state(transcript: transcript(), job: .queued), .finding)
        XCTAssertEqual(state(transcript: transcript(), job: .running(0.4)), .finding)
        XCTAssertEqual(state(transcript: transcript(), job: .running(0.4), gemma: .loading), .finding)
    }

    /// A job parked for the model reads as the Notes waiting line, not "Finding action items…".
    func test_a_queued_job_with_the_model_not_ready_shows_the_wait_line() {
        XCTAssertEqual(
            state(transcript: transcript(), job: .queued, gemma: .downloading(0.3)),
            .waitingForModel("Downloading the language model… 30%"))
        for gemma in [GemmaState.absent, .loading, .unknown] {
            XCTAssertEqual(
                state(transcript: transcript(), job: .queued, gemma: gemma),
                .waitingForModel(GemmaWaitLine.text(state: gemma, message: "")), "\(gemma)")
        }
        XCTAssertEqual(
            NoteActionsState.resolve(
                transcript: transcript(), file: nil, job: .queued, gemma: .loading,
                gemmaMessage: GemmaModelLink.waitingForMemory),
            .waitingForModel("Waiting for memory"))
        XCTAssertEqual(state(transcript: transcript(), job: .queued, gemma: .ready), .finding)
    }

    func test_state_is_failed_with_the_message() {
        XCTAssertEqual(state(transcript: transcript(), job: .failed("engine stopped")), .failed("engine stopped"))
    }

    func test_state_offers_the_button_and_says_whether_it_needs_the_model() {
        for gemma in [GemmaState.absent, .unknown, .error("x"), .downloading(0.2), .loading] {
            XCTAssertEqual(state(transcript: transcript(), gemma: gemma), .offer(needsModel: true), "\(gemma)")
        }
        XCTAssertEqual(state(transcript: transcript(), gemma: .ready), .offer(needsModel: false))
    }

    func test_state_on_a_small_mac_has_no_button_and_says_why() {
        XCTAssertEqual(
            state(transcript: transcript(), gemma: .tooSmall), .unavailable("Needs a Mac with 16 GB of memory"))
    }

    func test_state_is_ready_or_empty_from_the_file() {
        let found = file([item(owner: "You", task: "Send the deck", turn: 1)])
        guard case .ready(let groups) = state(transcript: transcript(), file: found) else {
            return XCTFail("expected ready")
        }
        XCTAssertEqual(groups.map(\.owner), ["You"])
        XCTAssertEqual(groups[0].items[0].seekSeconds, 65)
        XCTAssertEqual(state(transcript: transcript(), file: file([])), .empty)
        // an existing file shows whatever the model's state is, even on a small Mac
        if case .ready = state(transcript: transcript(), file: found, gemma: .tooSmall) {
        } else {
            XCTFail("the file still shows")
        }
    }

    // MARK: Find action items

    private func wiredLink(_ sent: Box) -> GemmaModelLink {
        let link = GemmaModelLink()
        link.send = { sent.commands.append($0["cmd"] as? String ?? "") }
        store.onDownloadGemma = { link.download() }
        return link
    }

    private final class Box { var commands: [String] = [] }

    func test_find_action_items_opens_the_sheet_and_never_downloads() {
        let sent = Box()
        let link = wiredLink(sent)
        var started: [URL] = []
        store.onFindActions = { started.append($0) }
        link.handle(["type": "gemma", "state": "absent"])
        store.gemmaState = link.state
        let meeting = note()

        store.findActions(meeting)

        XCTAssertEqual(store.gemmaSheet?.reason, .actionItems)
        XCTAssertEqual(started, [], "nothing runs without the model")
        XCTAssertEqual(sent.commands.filter { $0 == "gemma_fetch" }.count, 0, "no download without a click")

        store.downloadGemmaFromSheet()  // the sheet's Download button
        XCTAssertEqual(sent.commands.filter { $0 == "gemma_fetch" }.count, 1)
    }

    func test_find_action_items_with_the_model_ready_starts_the_job_at_once() {
        var started: [URL] = []
        store.onFindActions = { started.append($0) }
        store.gemmaState = .ready
        let meeting = note()
        store.findActions(meeting)
        XCTAssertEqual(started, [meeting.directory])
        XCTAssertNil(store.gemmaSheet)
    }

    func test_find_action_items_does_nothing_on_a_small_mac() {
        var started: [URL] = []
        store.onFindActions = { started.append($0) }
        store.gemmaState = .tooSmall
        store.findActions(note())
        XCTAssertEqual(started, [])
        XCTAssertNil(store.gemmaSheet)
        XCTAssertTrue(store.pendingActionRequests.isEmpty)
    }

    func test_find_action_items_while_the_model_is_loading_waits_without_a_sheet() {
        var started: [URL] = []
        store.onFindActions = { started.append($0) }
        store.gemmaState = .loading
        let meeting = note()
        store.findActions(meeting)
        XCTAssertNil(store.gemmaSheet, "its Download button would be of no use")
        XCTAssertEqual(store.pendingActionRequests, [meeting.id])
        store.gemmaState = .ready
        store.gemmaBecameReady()
        XCTAssertEqual(started, [meeting.directory])
    }

    func test_pending_request_starts_the_job_when_the_model_becomes_ready() {
        var started: [URL] = []
        store.onFindActions = { started.append($0) }
        store.gemmaState = .absent
        let asked = note(id: "asked")
        let other = note(id: "other")
        store.findActions(asked)
        XCTAssertEqual(store.pendingActionRequests, ["asked"])

        // a download in progress changes nothing
        store.gemmaState = .downloading(0.5)
        store.gemmaBecameReady()
        XCTAssertEqual(started, [], "not ready yet")

        store.gemmaState = .ready
        store.gemmaBecameReady()
        XCTAssertEqual(started, [asked.directory], "only the meeting that asked")
        XCTAssertTrue(store.pendingActionRequests.isEmpty)
        XCTAssertNil(other.actions)

        store.gemmaBecameReady()
        XCTAssertEqual(started.count, 1, "once")
    }

    func test_not_now_clears_the_pending_request() {
        var started: [URL] = []
        store.onFindActions = { started.append($0) }
        store.gemmaState = .absent
        store.findActions(note())
        XCTAssertNotNil(store.gemmaSheet)

        store.dismissGemmaSheet()  // the sheet's Not now
        XCTAssertNil(store.gemmaSheet)
        XCTAssertTrue(store.pendingActionRequests.isEmpty)

        store.gemmaState = .ready
        store.gemmaBecameReady()
        XCTAssertEqual(started, [])
    }

    func test_the_model_arriving_closes_the_sheet_but_keeps_the_request() {
        var started: [URL] = []
        store.onFindActions = { started.append($0) }
        store.gemmaState = .absent
        let meeting = note()
        store.findActions(meeting)
        store.gemmaState = .ready
        store.closeGemmaSheetIfDone()
        XCTAssertNil(store.gemmaSheet)
        store.gemmaBecameReady()
        XCTAssertEqual(started, [meeting.directory])
    }

    // MARK: The store's view of a meeting

    func test_the_store_resolves_a_meetings_actions_state_from_its_job_and_the_model() {
        var meeting = note()
        meeting.transcript = transcript()
        store.gemmaState = .absent
        XCTAssertEqual(store.actionsState(for: meeting), .offer(needsModel: true))
        store.actionJobs[meeting.id] = .running(0.1)
        XCTAssertEqual(store.actionsState(for: meeting), .finding)
        store.actionJobs[meeting.id] = .failed("boom")
        XCTAssertEqual(store.actionsState(for: meeting), .failed("boom"))
        store.actionJobs[meeting.id] = nil
        meeting.actions = file([])
        XCTAssertEqual(store.actionsState(for: meeting), .empty)
        XCTAssertEqual(store.actionsFile(for: meeting), file([]))
        // no button while the cleanup runs: the finder follows it by itself
        meeting.actions = nil
        store.meetingCleanup[meeting.id] = .running(0.3, paused: false)
        XCTAssertEqual(store.actionsState(for: meeting), .hidden)
        store.meetingCleanup[meeting.id] = nil
        XCTAssertEqual(store.actionsState(for: meeting), .offer(needsModel: true))
    }

    func test_actions_load_with_the_meeting_and_a_file_of_another_transcript_is_ignored() throws {
        let folder = directory.appendingPathComponent("Meetings/m1", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        var metadata = MeetingMetadata(id: "m1", startedAt: "2026-11-17T12:00:00Z", startedHostNs: 0)
        metadata.micChunks = [MeetingChunk(index: 0, file: "000000.wav", startSample: 0, sampleCount: 100)]
        try JSONEncoder().encode(metadata).write(to: folder.appendingPathComponent("metadata.json"))
        let made = transcript()
        try made.save(to: folder)
        var found = file([item(owner: "You", task: "Send the deck", turn: 1)])
        found.source = MeetingActions.source(transcript: made, cleaned: nil)
        try found.save(to: folder)

        var notes = MeetingNote.loadAll(from: directory.appendingPathComponent("Meetings"))
        XCTAssertEqual(notes.first?.actions, found)

        // a re-transcription made other text: the old file is not shown
        try MeetingTranscript(model: "m", createdAt: "", turns: turns([0, 5, 9, 12])).save(to: folder)
        notes = MeetingNote.loadAll(from: directory.appendingPathComponent("Meetings"))
        XCTAssertNil(notes.first?.actions)
    }

    // MARK: Clean up by language

    func test_cleanup_availability_follows_the_meetings_language() {
        func available(
            _ language: String, adapter: Bool, gemma: GemmaState, job: MeetingCleanupJob? = nil
        ) -> Bool {
            NoteCleanupAvailability.isAvailable(language: language, adapterAvailable: adapter, gemma: gemma, job: job)
        }
        // English: the English adapter decides, whatever Gemma does
        XCTAssertTrue(available("en", adapter: true, gemma: .absent))
        XCTAssertFalse(available("en", adapter: false, gemma: .ready))
        // another language: the cleaner can run it when Gemma is ready, or its job waits
        XCTAssertTrue(available("bn", adapter: false, gemma: .ready))
        XCTAssertFalse(available("bn", adapter: true, gemma: .absent))
        XCTAssertFalse(available("bn", adapter: true, gemma: .tooSmall))
        XCTAssertTrue(available("bn", adapter: false, gemma: .absent, job: .queued))
    }

    func test_the_store_decides_clean_up_per_meeting() {
        store.meetingCleanupAvailable = true
        store.gemmaState = .absent
        XCTAssertTrue(store.cleanupAvailable(for: note(language: "en")))
        XCTAssertTrue(store.cleanupAvailable(for: note(language: nil)))
        XCTAssertFalse(store.cleanupAvailable(for: note(language: "bn")))
        store.gemmaState = .ready
        store.meetingCleanupAvailable = false
        XCTAssertTrue(store.cleanupAvailable(for: note(language: "bn")))
        XCTAssertFalse(store.cleanupAvailable(for: note(language: "en")))
    }

    func test_a_parked_gemma_cleanup_reads_waiting_for_the_language_model() {
        let waiting = NoteCleanupState.cleaning(progress: nil, paused: false)
        XCTAssertTrue(
            NoteCleanupAvailability.waitsForModel(language: "bn", cleanup: waiting, gemma: .absent))
        XCTAssertTrue(
            NoteCleanupAvailability.waitsForModel(language: "bn", cleanup: waiting, gemma: .downloading(0.3)))
        XCTAssertFalse(
            NoteCleanupAvailability.waitsForModel(language: "bn", cleanup: waiting, gemma: .ready),
            "the model is there: it is only queued behind another meeting")
        XCTAssertFalse(
            NoteCleanupAvailability.waitsForModel(language: "en", cleanup: waiting, gemma: .absent),
            "English cleanup does not use the model")
        XCTAssertFalse(
            NoteCleanupAvailability.waitsForModel(
                language: "bn", cleanup: .cleaning(progress: 0.4, paused: false), gemma: .loading))
        XCTAssertFalse(NoteCleanupAvailability.waitsForModel(language: "bn", cleanup: .none, gemma: .absent))
        // the store joins the two
        var meeting = note(language: "bn")
        meeting.transcript = transcript()
        store.gemmaState = .absent
        store.meetingCleanup[meeting.id] = .queued
        XCTAssertTrue(store.cleanupWaitsForModel(meeting))
        XCTAssertTrue(store.cleanupAvailable(for: meeting), "the parked job's Clean up retry is not hidden")
    }
}
