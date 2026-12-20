import Foundation

// Action items and follow-ups (spec section 9), after cleanup, from Gemma through the engine
// (EngineLlmRuntime). The model sees the meeting as numbered turns (the cleaned text when there
// is a cleaned transcript), in windows that fit its 4096-token context with room for the JSON
// answer, and a short note of the items already found. Every item it returns is checked against
// the turn it names (ActionChecker): an item whose quote is not in that turn, or whose owner is a
// name nobody said, is dropped, never repaired. Logs carry meeting ids and counts, never text.

/// One action item or follow-up, as written to actions.json.
struct ActionItem: Codable, Equatable {
    enum Kind: String, Codable { case action, followup }

    var kind: Kind
    /// `You`, `Call`, a name the speakers said, or `unassigned`.
    var owner: String
    var task: String
    /// As spoken, or nil.
    var due: String?
    /// The raw transcript.json turn index (seek times come from the raw turn).
    var turn: Int
    /// Words copied from that turn.
    var quote: String

    enum CodingKeys: String, CodingKey { case kind, owner, task, due, turn, quote }

    func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(kind, forKey: .kind)
        try container.encode(owner, forKey: .owner)
        try container.encode(task, forKey: .task)
        try container.encode(due, forKey: .due)  // null, not left out
        try container.encode(turn, forKey: .turn)
        try container.encode(quote, forKey: .quote)
    }
}

/// Meetings/<id>/actions.json (schema 1).
struct MeetingActionsFile: Codable, Equatable {
    static let fileName = "actions.json"

    var schemaVersion = 1
    var model: String
    /// The meeting's language code (`effectiveLanguage`).
    var language: String
    var createdAt: String
    var items: [ActionItem]
    /// What the model was shown (MeetingActions.source): a new transcript or cleanup makes the
    /// file stale. Absent in files from before it (their age is compared instead).
    var source: CleanupSource? = nil

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case model, language
        case createdAt = "created_at"
        case items, source
    }

    static func load(from directory: URL) -> MeetingActionsFile? {
        guard let data = try? Data(contentsOf: directory.appendingPathComponent(fileName)) else { return nil }
        return try? JSONDecoder().decode(MeetingActionsFile.self, from: data)
    }

    func save(to directory: URL) throws {
        try MeetingTranscriptFiles.write(self, to: directory.appendingPathComponent(Self.fileName))
    }
}

/// Meetings/<id>/actions.partial.json: written when a job starts, results per window as they
/// come, removed once actions.json is written. Without `error` it is resumed at launch.
struct MeetingActionsProgress: Codable, Equatable {
    static let fileName = "actions.partial.json"

    struct Window: Codable, Equatable {
        var window: Int
        var items: [ActionItem]
    }

    var schemaVersion = 1
    /// What the model is shown (cleaned or raw turns); other text starts over.
    var source: CleanupSource?
    var results: [Window] = []
    var error: String?

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case source, results, error
    }

    static func load(from directory: URL) -> MeetingActionsProgress? {
        guard let data = try? Data(contentsOf: directory.appendingPathComponent(fileName)) else { return nil }
        return try? JSONDecoder().decode(MeetingActionsProgress.self, from: data)
    }

    func save(to directory: URL) throws {
        try MeetingTranscriptFiles.write(self, to: directory.appendingPathComponent(Self.fileName))
    }
}

// MARK: - The checks

/// Text compared after normalisation: NFC, case-folded, punctuation and symbols (and invisible
/// format characters such as ZWJ) taken out, whitespace collapsed; in a spaceless script
/// (Chinese, Japanese, Thai) the spaces go too.
enum ActionText {
    static let spacelessLanguages: Set<String> = ["zh", "ja", "th", "yue"]

    private static func spaceless(_ scalar: Unicode.Scalar) -> Bool {
        switch scalar.value {
        case 0x3040...0x30FF, 0x3400...0x4DBF, 0x4E00...0x9FFF, 0xF900...0xFAFF, 0x0E00...0x0E7F, 0x20000...0x2FFFF:
            return true
        default: return false
        }
    }

    static func isSpaceless(_ text: String) -> Bool { text.unicodeScalars.contains(where: spaceless) }

    static func normalise(_ text: String, dropSpaces: Bool = false) -> String {
        let folded = text.precomposedStringWithCanonicalMapping.folding(options: [.caseInsensitive], locale: nil)
        var scalars = String.UnicodeScalarView()
        for scalar in folded.unicodeScalars {
            switch scalar.properties.generalCategory {
            case .connectorPunctuation, .dashPunctuation, .openPunctuation, .closePunctuation,
                .initialPunctuation, .finalPunctuation, .otherPunctuation, .mathSymbol, .currencySymbol,
                .modifierSymbol, .otherSymbol:
                scalars.append(" ")
            case .format, .control:
                if scalar.properties.isWhitespace { scalars.append(" ") }
            default:
                scalars.append(scalar)
            }
        }
        let collapsed = String(scalars).split(whereSeparator: \.isWhitespace).joined(separator: dropSpaces ? "" : " ")
        return collapsed.precomposedStringWithCanonicalMapping
    }
}

enum ActionChecker {
    /// The owners that are not names (exactly these values).
    static let speakers = ["You", "Call", "unassigned"]
    /// Owner values that are not anyone's name: such an owner becomes `unassigned`.
    static let genericOwners: Set<String> = [
        "me", "i", "we", "us", "you", "someone", "somebody", "everyone", "everybody", "team", "the team", "they",
        "them", "he", "she", "all", "both", "nobody", "none", "null", "n/a", "unknown", "speaker", "other",
        "call",
    ]
    /// A quote shorter than this says nothing about a task: at least 3 words in a spaced script,
    /// 4 characters in Chinese, Japanese or Thai.
    static let minQuoteWords = 3
    static let minQuoteCharacters = 4
    /// English function words that do not make a task's words appear in a turn.
    static let stopwords: Set<String> = [
        "the", "and", "for", "with", "that", "this", "from", "into", "onto", "about", "will", "would", "should",
        "could", "can", "are", "was", "were", "has", "have", "had", "his", "her", "its", "our", "their", "your",
        "you", "they", "them", "him", "she", "not", "but", "all", "any", "some", "then", "than", "also", "just",
        "get", "got", "let", "lets", "out", "off", "over", "more", "make", "sure", "who", "what", "when", "how",
        "why", "where", "which", "there", "here", "each", "next", "again", "back", "via", "per", "one",
    ]

    /// Whether most of the letters in `text` are Han, kana or Thai: it is then matched with the
    /// spaces taken out, by characters.
    static func spaceless(_ text: String) -> Bool {
        let letters = text.filter(\.isLetter)
        guard !letters.isEmpty else { return false }
        return letters.filter { ActionText.isSpaceless(String($0)) }.count * 2 > letters.count
    }

    /// `needle` in `haystack` (both normalised): on word boundaries, or anywhere with the
    /// spaces taken out for a spaceless item.
    static func contains(_ haystack: String, _ needle: String, spaceless: Bool) -> Bool {
        guard !needle.isEmpty else { return false }
        if spaceless {
            return haystack.replacingOccurrences(of: " ", with: "").contains(needle.replacingOccurrences(of: " ", with: ""))
        }
        return (" " + haystack + " ").contains(" " + needle + " ")
    }

    /// The quote is long enough to stand for a task.
    static func longEnough(_ quote: String, spaceless: Bool) -> Bool {
        spaceless
            ? quote.replacingOccurrences(of: " ", with: "").count >= minQuoteCharacters
            : quote.split(separator: " ").count >= minQuoteWords
    }

    /// Some content word of the task (not a stopword, 3 or more letters) is in the quote or its
    /// turn (inflected forms count: "report" in "reports"); in a spaceless script some two
    /// characters of the task are.
    static func taskIsSupported(_ task: String, quote: String, turn: String, spaceless: Bool) -> Bool {
        let places = [quote, turn].map { $0.replacingOccurrences(of: " ", with: "") }
        if spaceless {
            let chars = Array(task.replacingOccurrences(of: " ", with: ""))
            guard chars.count >= 2 else { return false }
            return (0..<(chars.count - 1)).contains { at in
                let bigram = String(chars[at...(at + 1)])
                return places.contains { $0.contains(bigram) }
            }
        }
        let words = task.split(separator: " ").map(String.init)
            .filter { $0.unicodeScalars.count >= 3 && !stopwords.contains($0) }
        return words.contains { word in [quote, turn].contains { $0.contains(word) } }
    }

    /// `turnTexts`: raw turn index -> the text the model was shown for it. Keeps the items whose
    /// quote (3 words or more, 4 characters in Chinese, Japanese or Thai) is in the turn they
    /// name, on word boundaries, and whose task has a word in that quote or turn. A due not in
    /// the quote becomes nil; an owner that is not `You`, `Call`, `unassigned` or a name said in
    /// some turn becomes `unassigned`. Same owner and task once.
    static func verify(_ items: [ActionItem], turnTexts: [Int: String]) -> [ActionItem] {
        func norm(_ text: String) -> String { ActionText.normalise(text) }
        let turns = turnTexts.mapValues(norm)
        var kept: [ActionItem] = []
        var seen: [String: Int] = [:]
        for var item in items {
            item.task = item.task.trimmingCharacters(in: .whitespacesAndNewlines)
            item.quote = item.quote.trimmingCharacters(in: .whitespacesAndNewlines)
            let quote = norm(item.quote)
            let task = norm(item.task)
            guard let turn = turns[item.turn] else { continue }
            let spaceless = spaceless(item.quote)
            guard longEnough(quote, spaceless: spaceless), contains(turn, quote, spaceless: spaceless),
                taskIsSupported(task, quote: quote, turn: turn, spaceless: spaceless || self.spaceless(item.task))
            else { continue }
            if let due = item.due.map(norm), contains(quote, due, spaceless: spaceless || self.spaceless(item.due!)) {
                item.due = item.due?.trimmingCharacters(in: .whitespacesAndNewlines)
            } else {
                item.due = nil
            }
            item.owner = owner(item.owner, turns: turns)
            let key = norm(item.owner) + "\u{0}" + task
            if let at = seen[key] {
                if kept[at].due == nil, let due = item.due { kept[at].due = due }
                continue
            }
            seen[key] = kept.count
            kept.append(item)
        }
        return kept
    }

    /// `You`, `Call`, `unassigned` exactly; a name said in some turn (a whole word, or within
    /// one run of text in a spaceless script, two characters at least); else `unassigned`.
    static func owner(_ raw: String, turns: [Int: String]) -> String {
        let owner = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if speakers.contains(owner) { return owner }
        let name = ActionText.normalise(owner)
        guard !name.isEmpty, !genericOwners.contains(name) else { return "unassigned" }
        let said: Bool
        if spaceless(owner) {
            said = name.count >= 2 && !name.contains(" ") && turns.values.contains { $0.contains(name) }
        } else {
            said = turns.values.contains { contains($0, name, spaceless: false) }
        }
        return said ? owner : "unassigned"
    }
}

/// The model's answer: the first top-level JSON array in it (a code fence or text around it is
/// passed over). Nil when there is none that parses: the answer is invalid.
enum ActionAnswer {
    static func parse(_ text: String) -> [ActionItem]? {
        for candidate in arrays(in: text) {
            guard let data = candidate.data(using: .utf8),
                let array = try? JSONSerialization.jsonObject(with: data) as? [Any]
            else { continue }
            let objects = array.compactMap { $0 as? [String: Any] }
            // "[12]" in the text before the answer is not it
            guard array.isEmpty || !objects.isEmpty else { continue }
            return objects.compactMap(item)
        }
        return nil
    }

    /// Balanced `[...]` spans outside strings, in order.
    private static func arrays(in text: String) -> [String] {
        var out: [String] = []
        let chars = Array(text)
        var index = 0
        while index < chars.count {
            guard chars[index] == "[" else {
                index += 1
                continue
            }
            var depth = 0
            var inString = false
            var escaped = false
            var end: Int?
            for at in index..<chars.count {
                let c = chars[at]
                if inString {
                    if escaped { escaped = false } else if c == "\\" { escaped = true } else if c == "\"" { inString = false }
                    continue
                }
                if c == "\"" {
                    inString = true
                } else if c == "[" || c == "{" {
                    depth += 1
                } else if c == "]" || c == "}" {
                    depth -= 1
                    if depth == 0 {
                        end = at
                        break
                    }
                }
            }
            guard let end else { break }
            out.append(String(chars[index...end]))
            index += 1
        }
        return out
    }

    private static func string(_ value: Any?) -> String? {
        if let text = value as? String { return text }
        if let number = value as? NSNumber { return number.stringValue }
        return nil
    }

    private static func item(_ object: [String: Any]) -> ActionItem? {
        let kindName = (string(object["kind"]) ?? "action").lowercased()
            .replacingOccurrences(of: "-", with: "").replacingOccurrences(of: "_", with: "")
            .replacingOccurrences(of: " ", with: "")
        guard let kind = ActionItem.Kind(rawValue: kindName),
            let task = string(object["task"]), let quote = string(object["quote"]),
            let turnText = string(object["turn"]),
            let turn = Int(turnText.trimmingCharacters(in: CharacterSet(charactersIn: "[] ")))
        else { return nil }
        let due = string(object["due"]).flatMap { text -> String? in
            let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
            return trimmed.isEmpty || trimmed.lowercased() == "null" ? nil : trimmed
        }
        return ActionItem(
            kind: kind, owner: string(object["owner"]) ?? "unassigned", task: task, due: due, turn: turn,
            quote: quote)
    }
}

// MARK: - The prompt and the windows

/// One numbered turn (or part of one) as the model sees it.
struct ActionWindowTurn: Equatable {
    /// The raw transcript.json turn index.
    var index: Int
    var speaker: TranscriptSpeaker
    var text: String
    /// 1-based part of a turn too large for a window; nil for a whole turn.
    var part: Int?
    var parts: Int = 1
}

enum MeetingActionsPrompt {
    /// Each window's estimated prompt (system, turns and note) stays under this, so the answer
    /// has the rest of the 4096-token context.
    static let promptBudget = 2000
    /// The rolling note's share of the prompt.
    static let noteBudget = 250

    static let template =
        "You find the action items and follow-ups in one part of a meeting transcript. The meeting was held in {Language}.\n"
        + "Each line is one numbered turn: [N] Speaker: words. The speaker is You (the user) or Call (the other side of the call).\n"
        + "Answer with a JSON array only, and nothing else. Each element:\n"
        + "{\"kind\":\"action\"|\"followup\",\"owner\":\"...\",\"task\":\"...\",\"due\":\"...\" or null,\"turn\":N,\"quote\":\"exact words from that turn\"}\n"
        + "Rules:\n"
        + "- \"action\": a task someone took on. \"followup\": something to revisit or check later.\n"
        + "- Write task and due in {Language}, the meeting's language. Never translate.\n"
        + "- owner: ONLY a name the speakers actually said (\"Priya will send it\": Priya); You or Call when that speaker "
        + "volunteered (\"I'll send it\": the speaker's side); otherwise unassigned. Never guess a name.\n"
        + "- Never invent a task or a due date. due: only as spoken in the quote, else null.\n"
        + "- turn: the number N of the turn the item comes from. quote: the whole clause the item comes from "
        + "(several words, at least three), including any due date, copied exactly from that turn.\n"
        + "- Do not list again an item already found earlier.\n"
        + "- If there is nothing, answer []."

    /// The system prompt for a meeting language code ("auto": the language of the transcript).
    static func system(language code: String) -> String {
        let name: String
        if code == MeetingLanguages.auto {
            name = "the language of the transcript"
        } else {
            name = MeetingLanguages.language(code)?.name ?? code
        }
        return template.replacingOccurrences(of: "{Language}", with: name)
    }

    static let turnsHeader = "Turns:"
    static let noteHeader = "Already found earlier in this meeting (do not list again):"
    static let repair = "Your last answer was not valid JSON. Return only the JSON array."

    static func line(_ turn: ActionWindowTurn) -> String {
        let part = turn.part.map { " (part \($0) of \(turn.parts))" } ?? ""
        return "[\(turn.index)] \(turn.speaker.label)\(part): \(turn.text)"
    }

    /// The items already found, newest kept, within `noteBudget` estimated tokens.
    static func note(_ items: [ActionItem]) -> String {
        var lines: [String] = []
        var used = GemmaTokenBudget.estimate(noteHeader) + 1
        for item in items.reversed() {
            var task = item.task
            if task.count > 120 { task = String(task.prefix(120)) }
            let line = "- \(item.owner): \(task)"
            let cost = GemmaTokenBudget.estimate(line) + 1
            if used + cost > noteBudget { break }
            used += cost
            lines.insert(line, at: 0)
        }
        return lines.isEmpty ? "" : ([noteHeader] + lines).joined(separator: "\n")
    }

    static func user(_ window: [ActionWindowTurn], note: String) -> String {
        var text = ([turnsHeader] + window.map(line)).joined(separator: "\n")
        if !note.isEmpty { text += "\n\n" + note }
        return text
    }

    /// What a window's turns may take: the budget less the system prompt, the note, the headers
    /// and the repair line.
    static func turnBudget(language: String) -> Int {
        promptBudget - GemmaTokenBudget.estimate(system(language: language)) - noteBudget
            - GemmaTokenBudget.estimate(turnsHeader) - GemmaTokenBudget.estimate(repair) - 8
    }

    /// The answer cap: what the context leaves after the prompt.
    static func maxTokens(system: String, user: String) -> Int {
        max(1, GemmaTokenBudget.context - GemmaTokenBudget.promptTokens(system: system, user: user) - GemmaTokenBudget.margin)
    }
}

enum ActionWindows {
    static func windows(turns: [MeetingTranscript.Turn], language: String) -> [[ActionWindowTurn]] {
        windows(
            turns.enumerated().map { ActionWindowTurn(index: $0.offset, speaker: $0.element.speaker, text: $0.element.text) },
            language: language)
    }

    /// Windows of whole turns in order, each under the turn budget in estimated tokens; a turn
    /// larger than a window is split into numbered parts that keep its index.
    static func windows(_ turns: [ActionWindowTurn], language: String) -> [[ActionWindowTurn]] {
        let budget = MeetingActionsPrompt.turnBudget(language: language)
        func cost(_ turn: ActionWindowTurn) -> Int { GemmaTokenBudget.estimate(MeetingActionsPrompt.line(turn)) + 1 }
        var units: [ActionWindowTurn] = []
        for turn in turns {
            if cost(turn) <= budget {
                units.append(turn)
                continue
            }
            units += split(turn, budget: budget, language: language, cost: cost)
        }
        var out: [[ActionWindowTurn]] = []
        var current: [ActionWindowTurn] = []
        var used = 0
        for unit in units {
            let c = cost(unit)
            if !current.isEmpty && used + c > budget {
                out.append(current)
                current = []
                used = 0
            }
            current.append(unit)
            used += c
        }
        if !current.isEmpty { out.append(current) }
        return out
    }

    /// A turn's text in sentence-sized pieces (the cleanup's splitter), joined again up to the
    /// budget.
    private static func split(
        _ turn: ActionWindowTurn, budget: Int, language: String, cost: (ActionWindowTurn) -> Int
    ) -> [ActionWindowTurn] {
        let pieceBudget = MeetingCleanupChunker.budget(language: language, text: turn.text)
        let separator = pieceBudget.characters ? "" : " "
        var texts: [String] = []
        var current = ""
        for piece in MeetingCleanupChunker.pieces(turn.text, pieceBudget) {
            let joined = current.isEmpty ? piece : current + separator + piece
            var probe = turn
            probe.text = joined
            probe.part = 999
            probe.parts = 999
            if !current.isEmpty && cost(probe) > budget {
                texts.append(current)
                current = piece
            } else {
                current = joined
            }
        }
        if !current.isEmpty { texts.append(current) }
        return texts.enumerated().map {
            ActionWindowTurn(index: turn.index, speaker: turn.speaker, text: $0.element, part: $0.offset + 1, parts: texts.count)
        }
    }
}

// MARK: - The queue

enum MeetingActionsJob: Equatable {
    case queued
    /// Fraction of windows done.
    case running(Double)
    case failed(String)
}

/// Finds a meeting's action items, one meeting at a time, after its cleanup (MeetingPipeline).
/// Gemma's memory and the dictation holds are the engine's; this waits only for the engine and
/// the model. An English meeting runs only if the model is installed when it is asked (never a
/// download); a meeting in another language waits, queued, until it is.
@MainActor
final class MeetingActions {
    var onJobsChanged: (([String: MeetingActionsJob]) -> Void)?
    /// actions.json is written.
    var onFinished: ((String) -> Void)?
    /// A job stopped without actions.json (an engine error, an answer that is not JSON).
    var onFailed: ((String) -> Void)?
    var outputDirectory: (URL) -> URL = { $0 }

    private(set) var jobs: [String: MeetingActionsJob] = [:] {
        didSet { if jobs != oldValue { onJobsChanged?(jobs) } }
    }
    private let runtime: MeetingCleanupRuntime
    private let gemmaReady: () -> Bool
    /// The model's files are installed (`ready`, or `loading`: its server is starting): what
    /// decides whether an English meeting's automatic job is queued or skipped.
    private let gemmaInstalled: () -> Bool
    private var waiting: [URL] = []
    private var parked: [URL] = []
    private var currentID: String?
    private var currentDirectory: URL?
    private var task: Task<Void, Never>?
    private var engineReady = false
    private var gateWaiters: [CheckedContinuation<Void, Never>] = []

    init(
        runtime: MeetingCleanupRuntime, gemmaReady: @escaping () -> Bool, gemmaInstalled: (() -> Bool)? = nil
    ) {
        self.runtime = runtime
        self.gemmaReady = gemmaReady
        self.gemmaInstalled = gemmaInstalled ?? gemmaReady
    }

    var isIdle: Bool { currentID == nil && waiting.isEmpty && parked.isEmpty }
    private var runnable: Bool { !isPaused && engineReady && gemmaReady() }

    /// The user paused the processing (the progress panel): no window starts, and a window that
    /// comes back "released" is asked again at Resume, counting as no failure.
    var isPaused = false {
        didSet {
            guard isPaused != oldValue else { return }
            applyGate()
            if !isPaused { startNext() }
        }
    }
    /// Requests in flight, and whether Pause's `gemma_release` came while one was.
    private var asking = 0
    private var releasePending = false

    /// Pause sent `gemma_release`: a window in flight will come back "released".
    func releaseSent() {
        if asking > 0 { releasePending = true }
    }

    /// Stop: the meeting's action-item job is cancelled for now. Its progress file keeps the
    /// windows done and gets the user-stopped marker, so `resumePending` leaves it; the Notes
    /// button runs it again from there.
    func stop(meetingID id: String) {
        if currentID == id {
            releasePending = false
            task?.cancel()
            task = nil
            if let directory = currentDirectory { markStopped(directory) }
            NSLog("phonon meeting actions: \(id) stopped by the user")
            currentID = nil
            currentDirectory = nil
            jobs[id] = nil
            releaseWaiters()  // the cancelled task leaves its gate
            startNext()
            return
        }
        let lined = (waiting + parked).first { $0.lastPathComponent == id }
        waiting.removeAll { $0.lastPathComponent == id }
        parked.removeAll { $0.lastPathComponent == id }
        guard let directory = lined else { return }
        markStopped(directory)
        jobs[id] = nil
    }

    private func markStopped(_ directory: URL) {
        let output = outputDirectory(directory)
        var progress = MeetingActionsProgress.load(from: output) ?? MeetingActionsProgress()
        progress.error = MeetingProcessingText.actionsStopped
        try? progress.save(to: output)
    }

    /// Find the action items of the meeting in `directory` (after its cleanup, a resume, or a
    /// Notes button). Nothing when it has them already or has no turns. An English meeting is
    /// skipped while the model is not installed (`loading` counts as installed: the job waits
    /// for `ready`), unless a quit interrupted its job.
    func enqueue(directory: URL) {
        let id = directory.lastPathComponent
        guard currentID != id, !waiting.contains(where: { $0.lastPathComponent == id }) else { return }
        let output = outputDirectory(directory)
        guard let transcript = MeetingTranscript.load(from: output), !transcript.turns.isEmpty,
            !Self.isCurrent(output: output, transcript: transcript)
        else { return }
        let existing = MeetingActionsProgress.load(from: output)
        let language = MeetingCleaner.language(of: directory)
        if language == MeetingLanguages.defaultCode && !gemmaInstalled()
            && !(existing != nil && existing?.error == nil)
        {
            NSLog("phonon meeting actions: \(id) skipped (language model not installed)")
            return
        }
        parked.removeAll { $0.lastPathComponent == id }
        var progress = existing ?? MeetingActionsProgress()
        progress.error = nil
        try? progress.save(to: output)  // a quit from here on resumes at the next launch
        waiting.append(directory)
        jobs[id] = .queued
        startNext()
    }

    /// Meetings whose job a quit interrupted (a partial file without an error).
    func resumePending(in root: URL, fileManager: FileManager = .default) {
        let folders =
            (try? fileManager.contentsOfDirectory(
                at: root, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles])) ?? []
        for folder in folders.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
            guard let progress = MeetingActionsProgress.load(from: outputDirectory(folder)), progress.error == nil
            else { continue }
            enqueue(directory: folder)
        }
    }

    func setEngineReady(_ ready: Bool) {
        engineReady = ready
        applyGate()
    }

    /// The model's state changed: waiting meetings go once it is ready.
    func gemmaStateChanged() {
        if !parked.isEmpty, gemmaReady() {
            waiting = parked + waiting
            parked = []
        }
        applyGate()
        startNext()
    }

    /// The app is quitting: the partial file resumes the job at the next launch.
    func shutdown() {
        task?.cancel()
        task = nil
        waiting.removeAll()
        parked.removeAll()
        currentID = nil
        releaseWaiters()
    }

    private func applyGate() {
        if runnable { releaseWaiters() }
    }

    private func releaseWaiters() {
        let waiters = gateWaiters
        gateWaiters.removeAll()
        for waiter in waiters { waiter.resume() }
    }

    private func gate() async {
        while !runnable && !Task.isCancelled {
            await withCheckedContinuation { gateWaiters.append($0) }
        }
    }

    private func startNext() {
        // paused: a meeting handed on meanwhile waits, queued, until Resume
        guard currentID == nil, !isPaused else { return }
        while !waiting.isEmpty {
            let directory = waiting.removeFirst()
            guard gemmaReady() else {
                parked.append(directory)
                continue
            }
            currentID = directory.lastPathComponent
            currentDirectory = directory
            task = Task { [weak self] in await self?.run(directory) }
            return
        }
    }

    private func done(_ id: String, job: MeetingActionsJob?) {
        jobs[id] = job
        currentID = nil
        currentDirectory = nil
        task = nil
        startNext()
    }

    private func fail(_ id: String, output: URL, progress: MeetingActionsProgress, message: String) {
        var progress = progress
        progress.error = message
        try? progress.save(to: output)
        NSLog("phonon meeting actions: \(id) stopped after \(progress.results.count) windows")
        done(id, job: .failed(message))
        onFailed?(id)
    }

    /// The identity of what the model is shown for the meeting in `output` (its transcript, and
    /// its cleaned text when that is of this transcript).
    nonisolated static func source(transcript: MeetingTranscript, cleaned: CleanedTranscript?) -> CleanupSource {
        CleanupSource(
            MeetingTranscript(
                model: "", createdAt: "",
                turns: shownTurns(transcript, cleaned: cleaned).map {
                    .init(startSeconds: Double($0.index), endSeconds: 0, speaker: $0.speaker, text: "\($0.index)\t\($0.text)")
                }))
    }

    nonisolated static func source(output: URL) -> CleanupSource? {
        guard let transcript = MeetingTranscript.load(from: output) else { return nil }
        return source(transcript: transcript, cleaned: CleanedTranscript.load(from: output))
    }

    /// actions.json is there and made from what the meeting has now. A file from before
    /// `source` counts when the transcript is not newer than it.
    nonisolated static func isCurrent(output: URL, transcript: MeetingTranscript) -> Bool {
        guard let file = MeetingActionsFile.load(from: output) else { return false }
        if let made = file.source {
            return made == source(transcript: transcript, cleaned: CleanedTranscript.load(from: output))
        }
        func modified(_ name: String) -> Date? {
            (try? FileManager.default.attributesOfItem(atPath: output.appendingPathComponent(name).path))?[
                .modificationDate] as? Date
        }
        guard let actions = modified(MeetingActionsFile.fileName), let words = modified(MeetingTranscript.fileName)
        else { return false }
        return words <= actions
    }

    /// What the model is shown per raw turn: the cleaned text when the cleaned transcript is of
    /// this transcript (a dropped turn is not shown), else the raw text.
    nonisolated static func shownTurns(_ transcript: MeetingTranscript, cleaned: CleanedTranscript?) -> [ActionWindowTurn] {
        let cleaned = cleaned.flatMap { $0.matches(transcript) ? $0 : nil }
        return transcript.turns.enumerated().compactMap { index, turn in
            let text = cleaned.map { $0.turns[index].text } ?? turn.text
            guard let text, !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return nil }
            return ActionWindowTurn(index: index, speaker: turn.speaker, text: text)
        }
    }

    private enum Answer {
        case items([ActionItem])
        case invalid
        case failed(String)
    }

    /// One window's answer: parsed, with one repair retry for an answer that is not JSON. An
    /// engine that stops mid-request is no failure: the window waits and is asked again. Nil
    /// when cancelled.
    private func answer(system: String, user: String) async -> Answer? {
        var prompt = user
        var repaired = false
        while true {
            await gate()
            if Task.isCancelled { return nil }
            do {
                asking += 1
                defer { asking -= 1 }
                let text = try await runtime.complete(
                    system: system, user: prompt, maxTokens: MeetingActionsPrompt.maxTokens(system: system, user: prompt))
                if Task.isCancelled { return nil }
                if let items = ActionAnswer.parse(text) { return .items(items) }
                if repaired { return .invalid }
                repaired = true
                prompt = user + "\n\n" + MeetingActionsPrompt.repair
            } catch EngineLlmError.engineStopped {
                if Task.isCancelled { return nil }
            } catch EngineLlmError.notReady {
                if Task.isCancelled { return nil }
            } catch EngineLlmError.engine(let message) where message == MeetingProcessingText.released && releasePending {
                // the user's Pause unloaded the model under this window: asked again at Resume
                releasePending = false
                if Task.isCancelled { return nil }
            } catch EngineLlmError.engine(let message) {
                return Task.isCancelled ? nil : .failed(message)
            } catch {
                return Task.isCancelled ? nil : .failed(error.localizedDescription)
            }
        }
    }

    private func run(_ directory: URL) async {
        // stopped before this task began: its progress file already holds the marker
        if Task.isCancelled { return }
        let id = directory.lastPathComponent
        let output = outputDirectory(directory)
        let started = Date()
        let language = MeetingCleaner.language(of: directory)
        guard let transcript = MeetingTranscript.load(from: output) else {
            done(id, job: .failed("This meeting's transcript could not be read."))
            onFailed?(id)
            return
        }
        let shown = Self.shownTurns(transcript, cleaned: CleanedTranscript.load(from: output))
        let turnTexts = Dictionary(shown.map { ($0.index, $0.text) }, uniquingKeysWith: { first, _ in first })
        let source = Self.source(transcript: transcript, cleaned: CleanedTranscript.load(from: output))
        var progress = MeetingActionsProgress.load(from: output) ?? MeetingActionsProgress()
        if progress.source != source { progress = MeetingActionsProgress(source: source) }
        progress.error = nil
        let windows = ActionWindows.windows(shown, language: language)
        let total = Double(max(1, windows.count))
        jobs[id] = .running(Double(progress.results.count) / total)
        do {
            try progress.save(to: output)
        } catch {
            done(id, job: .failed("Could not save action-item progress: \(error.localizedDescription)"))
            onFailed?(id)
            return
        }
        NSLog("phonon meeting actions: \(id) started (\(windows.count) windows, \(progress.results.count) done)")

        let system = MeetingActionsPrompt.system(language: language)
        let finished = Set(progress.results.map(\.window))
        for (number, window) in windows.enumerated() where !finished.contains(number) {
            let found = progress.results.sorted { $0.window < $1.window }.flatMap(\.items)
            let user = MeetingActionsPrompt.user(window, note: MeetingActionsPrompt.note(found))
            guard let answer = await answer(system: system, user: user) else { return }
            switch answer {
            case .failed(let message):
                return fail(id, output: output, progress: progress, message: message)
            case .invalid:
                NSLog("phonon meeting actions: \(id) window \(number) answer not JSON after a repair")
                return fail(
                    id, output: output, progress: progress,
                    message: "The language model's answer was not a list of action items.")
            case .items(let items):
                let indices = Set(window.map(\.index))
                let checked = ActionChecker.verify(items.filter { indices.contains($0.turn) }, turnTexts: turnTexts)
                progress.results.append(.init(window: number, items: checked))
                do {
                    try progress.save(to: output)
                } catch {
                    return fail(id, output: output, progress: progress, message: error.localizedDescription)
                }
                jobs[id] = .running(Double(progress.results.count) / total)
            }
        }

        // A new transcript (a re-transcription) or cleanup came while the model worked: this
        // result is of the old text. Dropped, and the meeting goes again on what it has now.
        if Self.source(output: output) != source {
            NSLog("phonon meeting actions: \(id) transcript changed during the job; again")
            try? FileManager.default.removeItem(at: output.appendingPathComponent(MeetingActionsProgress.fileName))
            done(id, job: nil)
            enqueue(directory: directory)
            return
        }
        let all = progress.results.sorted { $0.window < $1.window }.flatMap(\.items)
        let file = MeetingActionsFile(
            model: runtime.label, language: language, createdAt: ISO8601DateFormatter().string(from: Date()),
            items: ActionChecker.verify(all, turnTexts: turnTexts), source: source)
        do {
            try file.save(to: output)
            try? FileManager.default.removeItem(at: output.appendingPathComponent(MeetingActionsProgress.fileName))
        } catch {
            return fail(id, output: output, progress: progress, message: error.localizedDescription)
        }
        NSLog(
            "phonon meeting actions: \(id) done: \(windows.count) windows, \(file.items.count) items, "
                + String(format: "%.1f s", Date().timeIntervalSince(started)))
        done(id, job: nil)
        onFinished?(id)
    }
}
