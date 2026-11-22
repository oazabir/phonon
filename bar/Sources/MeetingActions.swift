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

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case model, language
        case createdAt = "created_at"
        case items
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
    /// The owners that are not names.
    static let speakers = ["You", "Call", "unassigned"]

    /// `turnTexts`: raw turn index -> the text the model was shown for it. Keeps the items whose
    /// quote is in the turn they name, with a due that is in the quote (else nil) and an owner
    /// that is `You`, `Call`, `unassigned` or a name said in some turn; same owner and task once.
    static func verify(_ items: [ActionItem], turnTexts: [Int: String]) -> [ActionItem] {
        let spaceless = turnTexts.values.contains(where: ActionText.isSpaceless)
        func norm(_ text: String) -> String { ActionText.normalise(text, dropSpaces: spaceless) }
        let turns = turnTexts.mapValues(norm)
        var kept: [ActionItem] = []
        var seen: [String: Int] = [:]
        for var item in items {
            item.task = item.task.trimmingCharacters(in: .whitespacesAndNewlines)
            item.quote = item.quote.trimmingCharacters(in: .whitespacesAndNewlines)
            let quote = norm(item.quote)
            guard !quote.isEmpty, !norm(item.task).isEmpty, let turn = turns[item.turn], turn.contains(quote)
            else { continue }
            if let due = item.due.map(norm), !due.isEmpty, quote.contains(due) {
                item.due = item.due?.trimmingCharacters(in: .whitespacesAndNewlines)
            } else {
                item.due = nil
            }
            let owner = item.owner.trimmingCharacters(in: .whitespacesAndNewlines)
            if let speaker = speakers.first(where: { $0.caseInsensitiveCompare(owner) == .orderedSame }) {
                item.owner = speaker
            } else if owner.isEmpty {
                item.owner = "unassigned"
            } else {
                let name = norm(owner)
                guard !name.isEmpty, turns.values.contains(where: { $0.contains(name) }) else { continue }
                item.owner = owner
            }
            let key = norm(item.owner) + "\u{0}" + norm(item.task)
            if let at = seen[key] {
                if kept[at].due == nil, let due = item.due { kept[at].due = due }
                continue
            }
            seen[key] = kept.count
            kept.append(item)
        }
        return kept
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
        + "- turn: the number N of the turn the item comes from. quote: words copied exactly from that turn.\n"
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
    private var waiting: [URL] = []
    private var parked: [URL] = []
    private var currentID: String?
    private var task: Task<Void, Never>?
    private var engineReady = false
    private var gateWaiters: [CheckedContinuation<Void, Never>] = []

    init(runtime: MeetingCleanupRuntime, gemmaReady: @escaping () -> Bool) {
        self.runtime = runtime
        self.gemmaReady = gemmaReady
    }

    var isIdle: Bool { currentID == nil && waiting.isEmpty && parked.isEmpty }
    private var runnable: Bool { engineReady && gemmaReady() }

    /// Find the action items of the meeting in `directory` (after its cleanup, a resume, or a
    /// Notes button). Nothing when it has them already or has no turns. An English meeting is
    /// skipped while the model is not installed, unless a quit interrupted its job.
    func enqueue(directory: URL) {
        let id = directory.lastPathComponent
        guard currentID != id, !waiting.contains(where: { $0.lastPathComponent == id }) else { return }
        let output = outputDirectory(directory)
        guard let transcript = MeetingTranscript.load(from: output), !transcript.turns.isEmpty,
            MeetingActionsFile.load(from: output) == nil
        else { return }
        let existing = MeetingActionsProgress.load(from: output)
        let language = MeetingCleaner.language(of: directory)
        if language == MeetingLanguages.defaultCode && !gemmaReady() && !(existing != nil && existing?.error == nil) {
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
        guard currentID == nil else { return }
        while !waiting.isEmpty {
            let directory = waiting.removeFirst()
            guard gemmaReady() else {
                parked.append(directory)
                continue
            }
            currentID = directory.lastPathComponent
            task = Task { [weak self] in await self?.run(directory) }
            return
        }
    }

    private func done(_ id: String, job: MeetingActionsJob?) {
        jobs[id] = job
        currentID = nil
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

    /// What the model is shown per raw turn: the cleaned text when the cleaned transcript is of
    /// this transcript (a dropped turn is not shown), else the raw text.
    static func shownTurns(_ transcript: MeetingTranscript, cleaned: CleanedTranscript?) -> [ActionWindowTurn] {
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
            } catch EngineLlmError.engine(let message) {
                return Task.isCancelled ? nil : .failed(message)
            } catch {
                return Task.isCancelled ? nil : .failed(error.localizedDescription)
            }
        }
    }

    private func run(_ directory: URL) async {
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
        let source = CleanupSource(
            MeetingTranscript(
                model: "", createdAt: "",
                turns: shown.map { .init(startSeconds: Double($0.index), endSeconds: 0, speaker: $0.speaker, text: $0.text) }))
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

        let all = progress.results.sorted { $0.window < $1.window }.flatMap(\.items)
        let file = MeetingActionsFile(
            model: runtime.label, language: language, createdAt: ISO8601DateFormatter().string(from: Date()),
            items: ActionChecker.verify(all, turnTexts: turnTexts))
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
