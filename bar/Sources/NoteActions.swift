import Foundation

// What Notes shows of a meeting's action items (spec section 9), with no SwiftUI in it:
// the rows grouped by owner, the copy text, which state the section is in, and the two small
// decisions about the Clean up button that depend on the meeting's language.

/// The action items as Notes lists them.
enum NoteActionRows {
    static let emptyText = "No action items found"

    struct Group: Equatable {
        /// `You`, a name the speakers said, `Call` or `unassigned` (as in actions.json).
        var owner: String
        var items: [Row]

        /// The heading: the owner, with `unassigned` said in words.
        var title: String { owner == "unassigned" ? "Unassigned" : owner }
    }

    struct Row: Equatable {
        var text: String
        /// "Action" or "Follow-up".
        var kindLabel: String
        /// As spoken, or nil.
        var due: String?
        /// Where the item's turn starts, for the player; nil when the turn is not in the transcript.
        var seekSeconds: Double?
        /// "from 12:40", empty when there is no turn to go to.
        var timeLabel: String

        /// What VoiceOver says for the time link: "Play from 12:40"; nil without a turn.
        var seekAccessibilityLabel: String? {
            seekSeconds.map { "Play from \(FeedTime.clock($0))" }
        }
    }

    /// You first, then the named people in the order they first appear, then Call, and
    /// unassigned last. Items keep the file's order inside an owner.
    static func rows(_ file: MeetingActionsFile, turns: [MeetingTranscript.Turn]) -> [Group] {
        var names: [String] = []
        var byOwner: [String: [Row]] = [:]
        for item in file.items {
            let owner = canonicalOwner(item.owner, known: names)
            if byOwner[owner] == nil { names.append(owner) }
            let seek = turns.indices.contains(item.turn) ? turns[item.turn].startSeconds : nil
            byOwner[owner, default: []].append(
                Row(
                    text: item.task, kindLabel: item.kind == .followup ? "Follow-up" : "Action", due: item.due,
                    seekSeconds: seek, timeLabel: seek.map { "from \(FeedTime.clock($0))" } ?? ""))
        }
        let fixed = ["You", "Call", "unassigned"]
        let order = ["You"] + names.filter { !fixed.contains($0) } + ["Call", "unassigned"]
        return order.compactMap { owner in byOwner[owner].map { Group(owner: owner, items: $0) } }
    }

    /// One spelling per owner: the fixed owners in any case (and an empty one, as unassigned),
    /// a named person as first written however later items case it.
    static func canonicalOwner(_ raw: String, known: [String]) -> String {
        let name = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        switch name.lowercased() {
        case "", "unassigned": return "unassigned"
        case "you": return "You"
        case "call": return "Call"
        default:
            return known.first { $0.caseInsensitiveCompare(name) == .orderedSame } ?? name
        }
    }

    /// For Copy: a block per owner (the owner, then one line per item), blank line between.
    static func plainText(_ groups: [Group]) -> String {
        groups.map { group in
            ([group.title] + group.items.map(line)).joined(separator: "\n")
        }
        .joined(separator: "\n\n")
    }

    private static func line(_ row: Row) -> String {
        var text = "- \(row.kindLabel): \(row.text)"
        if let due = row.due, !due.isEmpty { text += " (due: \(due))" }
        if let seconds = row.seekSeconds { text += " [\(FeedTime.clock(seconds))]" }
        return text
    }

    /// The transcript row to scroll to for a time: the last row that starts at or before it.
    static func rowIndex(for seconds: Double, in rows: [NoteTranscriptRows.Row]) -> Int? {
        rows.lastIndex { $0.startSeconds <= seconds + 0.001 }
    }
}

/// The ids of the views `ScrollViewReader.scrollTo` can reach in a meeting's page: transcript
/// rows and action-item rows live in one scroll view and must never share one.
enum NoteScrollID {
    static func turn(_ index: Int) -> String { "turn-\(index)" }
    static func action(group: Int, index: Int) -> String { "action-\(group)-\(index)" }

    /// A transcript row with the id it carries (and that the action links scroll to).
    struct Turn: Identifiable {
        var id: String
        var row: NoteTranscriptRows.Row
    }

    static func turns(_ rows: [NoteTranscriptRows.Row]) -> [Turn] {
        rows.enumerated().map { Turn(id: turn($0.offset), row: $0.element) }
    }
}

/// Which of its states the action-items section is in.
enum NoteActionsState: Equatable {
    /// No transcript to find them in yet.
    case hidden
    /// Queued or running.
    case finding
    /// Queued while the language model is not ready: the Notes waiting line for the model
    /// (`GemmaWaitLine`), not "Finding action items…".
    case waitingForModel(String)
    case failed(String)
    case ready([NoteActionRows.Group])
    /// A file with no items: "No action items found".
    case empty
    /// No file and no job: the "Find action items" button. `needsModel`: the language model is
    /// not installed (or not ready), so the button opens the download sheet.
    case offer(needsModel: Bool)
    /// The button is not offered on this Mac; a quiet note says why.
    case unavailable(String)
    /// The user stopped the job from the progress panel: the button goes on from the windows done.
    case stopped

    /// The meeting's language is not an input: an English meeting needs the model for this as
    /// much as any other, so the one rule is the model's state.
    static func resolve(
        transcript: MeetingTranscript?, file: MeetingActionsFile?, job: MeetingActionsJob?, gemma: GemmaState,
        savedError: String? = nil, gemmaMessage: String = ""
    ) -> NoteActionsState {
        guard let transcript, !transcript.turns.isEmpty else { return .hidden }
        switch job {
        case .queued? where gemma != .ready:
            return .waitingForModel(GemmaWaitLine.text(state: gemma, message: gemmaMessage))
        case .queued?, .running?: return .finding
        case .failed(let message)?: return .failed(message)
        case nil: break
        }
        if let file {
            let groups = NoteActionRows.rows(file, turns: transcript.turns)
            return groups.isEmpty ? .empty : .ready(groups)
        }
        if savedError == MeetingProcessingText.actionsStopped, gemma != .tooSmall { return .stopped }
        switch gemma {
        case .tooSmall: return .unavailable(MeetingLanguagePickerModel.memoryReason)
        case .ready: return .offer(needsModel: false)
        case .unknown, .absent, .downloading, .loading, .error: return .offer(needsModel: true)
        }
    }
}

/// The Clean up button, by the meeting's language: English is cleaned by the adapter, every
/// other language by Gemma.
enum NoteCleanupAvailability {
    /// English: the adapter is installed or can be. Another language: the model is ready, or
    /// the meeting's cleanup is already lined up (it waits for the model).
    static func isAvailable(
        language: String, adapterAvailable: Bool, gemma: GemmaState, job: MeetingCleanupJob?
    ) -> Bool {
        guard language != MeetingLanguages.defaultCode else { return adapterAvailable }
        return gemma == .ready || job != nil
    }

    /// A Gemma meeting's cleanup is queued while the model is not ready: Notes says so instead
    /// of "waiting its turn".
    static func waitsForModel(language: String, cleanup: NoteCleanupState, gemma: GemmaState) -> Bool {
        guard language != MeetingLanguages.defaultCode, gemma != .ready,
            case .cleaning(let progress, _) = cleanup, progress == nil
        else { return false }
        return true
    }
}
